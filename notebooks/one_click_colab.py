"""Run this entire file once in Google Colab (Runtime > Run all).

It installs packages, trains all models, exports artifacts, launches FastAPI,
and prints a temporary Cloudflare public URL. The URL stops when Colab stops.
"""
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets==3.2.0", "opencv-contrib-python-headless==4.10.0.84", "fastapi==0.115.6", "uvicorn==0.34.0", "python-multipart==0.0.20", "joblib==1.4.2", "nltk==3.9.1"])

import io, json, os, pickle, random, re, shutil, sqlite3, time, threading, urllib.request
from pathlib import Path
import cv2, joblib, numpy as np, pandas as pd, tensorflow as tf, uvicorn
import nltk
from datasets import load_dataset
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sklearn.datasets import fetch_lfw_people
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)
ROOT = Path("/content/smart-retail-ai"); ARTIFACTS = ROOT / "artifacts"; ARTIFACTS.mkdir(parents=True, exist_ok=True)
API_KEY = "smart-retail-demo-key-change-me"
LABELS = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
nltk.download("stopwords", quiet=True); nltk.download("wordnet", quiet=True); nltk.download("omw-1.4", quiet=True)
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
STOPWORDS = set(stopwords.words("english")) - {"no", "nor", "not", "never"}
LEMMATIZER = WordNetLemmatizer()

def clean_text(value):
    value = "" if pd.isna(value) else str(value).lower()
    tokens = re.sub(r"[^a-z0-9\s]", " ", value).split()
    return " ".join(LEMMATIZER.lemmatize(token) for token in tokens if token not in STOPWORDS)

def cv_preprocess(image):
    """Reusable OpenCV grayscale, resize, blur and Canny-edge pipeline."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (224, 224))
    blurred = cv2.GaussianBlur(resized, (5, 5), 0)
    return {"gray": gray, "resized": resized, "blurred": blurred, "edges": cv2.Canny(blurred, 80, 160)}

# Product data and CNN
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
x_train = x_train.astype("float32")[..., None] / 255.0; x_test = x_test.astype("float32")[..., None] / 255.0
product_model = tf.keras.Sequential([
    tf.keras.layers.Input((28, 28, 1)), tf.keras.layers.RandomRotation(.05), tf.keras.layers.RandomTranslation(.05, .05),
    tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"), tf.keras.layers.BatchNormalization(), tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"), tf.keras.layers.BatchNormalization(), tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"), tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(.3), tf.keras.layers.Dense(10, activation="softmax")])
product_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
product_model.fit(x_train, y_train, validation_split=.1, epochs=12, batch_size=256,
                  callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)], verbose=1)
print("Product test accuracy:", round(float(product_model.evaluate(x_test, y_test, verbose=0)[1]), 4))
product_model.save(ARTIFACTS / "product_classifier.keras")

# Retail-review data, cleaning, TF-IDF sentiment model
reviews = load_dataset("goosmanlei/amazon_reviews_multi", "en", split="train[:30000]").to_pandas()
reviews["text"] = (reviews["review_title"].fillna("") + " " + reviews["review_body"].fillna("")).map(clean_text)
reviews = reviews.dropna(subset=["stars"]); reviews = reviews[reviews["text"].ne("")].drop_duplicates("text")
reviews["sentiment"] = pd.cut(reviews["stars"], [0, 2, 3, 5], labels=["negative", "neutral", "positive"]).astype(str)
reviews = pd.concat([g.sample(min(len(g), 8000), random_state=SEED) for _, g in reviews.groupby("sentiment")], ignore_index=True)
reviews[["text", "stars", "sentiment"]].to_csv(ROOT / "clean_reviews.csv", index=False)
tx, vx, ty, vy = train_test_split(reviews.text, reviews.sentiment, test_size=.2, random_state=SEED, stratify=reviews.sentiment)
vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=.95, max_features=60000, sublinear_tf=True)
sentiment_model = LogisticRegression(max_iter=1500, class_weight="balanced", C=2.0, n_jobs=-1).fit(vectorizer.fit_transform(tx), ty)
pred = sentiment_model.predict(vectorizer.transform(vx))
print("Sentiment accuracy:", round(accuracy_score(vy, pred), 4), "macro-F1:", round(f1_score(vy, pred, average="macro"), 4))
joblib.dump(vectorizer, ARTIFACTS / "vectorizer.joblib"); joblib.dump(sentiment_model, ARTIFACTS / "sentiment_model.joblib")

# Original FAQ chatbot
intents = {"intents": [
 {"tag":"greeting", "patterns":["hello","hi","good morning","hey there","hello store"], "responses":["Hello! How can I help with your shopping today?"]},
 {"tag":"order_status", "patterns":["where is my order","track my package","order tracking","when will my order arrive","check delivery status"], "responses":["Please share your order number with a support agent to check its current status."]},
 {"tag":"returns", "patterns":["how do I return an item","return policy","can I get a refund","return my purchase","exchange an item"], "responses":["Items can be returned within 30 days in unused condition. Please keep your order number and proof of purchase."]},
 {"tag":"shipping", "patterns":["shipping cost","delivery charges","how long is shipping","do you ship internationally","shipping options"], "responses":["Standard shipping and delivery times are shown at checkout. Availability varies by delivery address."]},
 {"tag":"store_hours", "patterns":["what time do you open","store hours","when do you close","are you open today","opening hours"], "responses":["Store hours can vary by location. Please check the store page or contact your local branch."]},
 {"tag":"payment", "patterns":["what payment methods","can I pay by card","do you accept upi","payment options","cash on delivery"], "responses":["We accept the payment methods displayed at checkout. Availability can depend on your location."]}]}
chat_x, chat_y = [], []
for item in intents["intents"]: chat_x += [clean_text(p) for p in item["patterns"]]; chat_y += [item["tag"]] * len(item["patterns"])
chatbot_vectorizer = TfidfVectorizer(ngram_range=(1, 2)); chatbot_model = LogisticRegression(max_iter=1000, C=5).fit(chatbot_vectorizer.fit_transform(chat_x), chat_y)
joblib.dump(chatbot_vectorizer, ARTIFACTS / "chatbot_vectorizer.joblib"); joblib.dump(chatbot_model, ARTIFACTS / "chatbot_model.joblib")
(ARTIFACTS / "intents.json").write_text(json.dumps(intents, indent=2), encoding="utf-8")

# Consent-only educational LFW/LBPH demo
haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
haar_cascade = cv2.CascadeClassifier(haar_path)
if haar_cascade.empty():
    raise RuntimeError("OpenCV Haar cascade could not be loaded")
lfw = fetch_lfw_people(min_faces_per_person=25, resize=1.0, color=False)
face_images = [cv2.resize((image * 255).clip(0, 255).astype("uint8") if image.max() <= 1 else image.astype("uint8"), (94, 125)) for image in lfw.images]
face_model = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
face_model.train(face_images, lfw.target.astype("int32")); face_model.write(str(ARTIFACTS / "face_lbph.yml"))
with open(ARTIFACTS / "face_names.pkl", "wb") as f: pickle.dump({int(i): str(n) for i, n in enumerate(lfw.target_names)}, f)

app = FastAPI(title="AI Smart Retail Platform", version="1.0.0")
class TextRequest(BaseModel): text: str = Field(min_length=1, max_length=3000)
def auth(x_api_key: str):
    if x_api_key != API_KEY: raise HTTPException(401, "Invalid API key")
def event(kind, label, confidence):
    db = ROOT / "retail.db"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE IF NOT EXISTS events(kind TEXT,label TEXT,confidence REAL,created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
        con.execute("INSERT INTO events(kind,label,confidence) VALUES (?,?,?)", (kind,label,float(confidence)))
async def decode(file):
    image = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
    if image is None: raise HTTPException(422, "Upload a valid image")
    return image
@app.get("/health")
def health(): return {"status":"ok"}
@app.post("/classify-product")
async def classify_product(file: UploadFile = File(...), x_api_key: str = Header(...)):
    auth(x_api_key); image = await decode(file); x = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),(28,28)).astype("float32")[None,...,None]/255
    p = product_model.predict(x,verbose=0)[0]; i = int(p.argmax()); event("product", LABELS[i], p[i]); return {"category":LABELS[i],"confidence":round(float(p[i]),4)}
@app.post("/analyze-sentiment")
def analyze_sentiment(request: TextRequest, x_api_key: str = Header(...)):
    auth(x_api_key); p = sentiment_model.predict_proba(vectorizer.transform([clean_text(request.text)]))[0]; i=int(p.argmax()); label=str(sentiment_model.classes_[i]); event("sentiment",label,p[i]); return {"label":label,"confidence":round(float(p[i]),4)}
@app.post("/chatbot")
def chatbot(request: TextRequest, x_api_key: str = Header(...)):
    auth(x_api_key); p=chatbot_model.predict_proba(chatbot_vectorizer.transform([clean_text(request.text)]))[0]; i=int(p.argmax()); c=float(p[i])
    if c < .35: return {"intent":"fallback","response":"I can help with order status, returns, shipping, store hours, and payment questions.","confidence":round(c,4)}
    tag=str(chatbot_model.classes_[i]); response=next(x["responses"][0] for x in intents["intents"] if x["tag"]==tag); return {"intent":tag,"response":response,"confidence":round(c,4)}
@app.post("/recognize-face")
async def recognize_face(file: UploadFile = File(...), x_api_key: str = Header(...)):
    auth(x_api_key); image=await decode(file); gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    faces=haar_cascade.detectMultiScale(cv2.GaussianBlur(gray,(5,5),0), scaleFactor=1.1, minNeighbors=5, minSize=(40,40))
    if len(faces) == 0: raise HTTPException(422, "No face detected in the uploaded image")
    x,y,w,h=max(faces, key=lambda box: box[2]*box[3]); identity,distance=face_model.predict(cv2.resize(gray[y:y+h,x:x+w],(94,125))); known=distance<70; name=str(lfw.target_names[identity]) if known else "unknown"; event("face",name,1-min(distance,100)/100); return {"customer_id":name,"status":"returning_customer" if known else "unknown_customer","distance":round(float(distance),2),"face_box":[int(x),int(y),int(w),int(h)]}
@app.get("/dashboard/stats")
def stats(x_api_key: str = Header(...)):
    auth(x_api_key); db=ROOT/"retail.db"
    if not db.exists(): return {"events":[]}
    with sqlite3.connect(db) as con: rows=con.execute("SELECT kind,label,COUNT(*) FROM events GROUP BY kind,label").fetchall()
    return {"events":[{"kind":a,"label":b,"count":c} for a,b,c in rows]}

assert product_model.predict(x_test[:1], verbose=0).shape == (1, 10)
assert sentiment_model.predict(vectorizer.transform(["product excellent delivery fast"]))[0] in {"negative", "neutral", "positive"}
assert chatbot_model.predict(chatbot_vectorizer.transform(["track package"]))[0] == "order_status"
shutil.copy2(__file__, ROOT / "one_click_colab.py")
(ROOT / "requirements.txt").write_text("datasets==3.2.0\nopencv-contrib-python-headless==4.10.0.84\nfastapi==0.115.6\nuvicorn==0.34.0\npython-multipart==0.0.20\njoblib==1.4.2\nnltk==3.9.1\ntensorflow\nscikit-learn\npandas\nnumpy\n", encoding="utf-8")
(ROOT / "REPORT.md").write_text("""# AI-Powered Smart Retail & Customer Intelligence Platform

## Delivered modules
* OpenCV preprocessing: grayscale, resize, Gaussian blur, Canny edge detection and Haar face detection.
* Product classification: Fashion-MNIST compact CNN with augmentation and early stopping.
* Face recognition demo: LFW + OpenCV LBPH. It is strictly a consent-only academic demonstration.
* Text processing: lowercasing, punctuation removal, tokenization, stopword removal and lemmatization.
* Sentiment analysis: TF-IDF bigrams + class-balanced Logistic Regression, evaluated using accuracy and macro F1.
* Hybrid FAQ chatbot: original intents, TF-IDF/Logistic Regression and a low-confidence fallback.
* Unified FastAPI endpoints: `/recognize-face`, `/classify-product`, `/analyze-sentiment`, `/chatbot`, `/dashboard/stats`, and automatic Swagger docs at `/docs`.

## Data sources
Fashion-MNIST is loaded from TensorFlow. Amazon Reviews Multi English is sampled to 30,000 reviews; star scores 1-2 map to negative, 3 to neutral, and 4-5 to positive. LFW is used only as an educational demo dataset.

## Privacy and deployment
Never deploy the face model for shoppers without documented opt-in consent, retention/deletion rules, security controls, fairness evaluation and a non-biometric option. The Cloudflare link created by Colab is temporary; it ends when the runtime stops. Use the generated model artifacts with the repository Docker/FastAPI files for a permanent deployment.
""", encoding="utf-8")
(ARTIFACTS / "model_manifest.json").write_text(json.dumps({"project": "AI Smart Retail Platform", "version": "1.0.0", "seed": SEED, "product_model": "CNN / Fashion-MNIST", "sentiment_model": "TF-IDF bigrams + Logistic Regression", "face_model": "OpenCV LBPH / LFW consent-only demo", "chatbot_model": "TF-IDF + Logistic Regression", "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2), encoding="utf-8")
shutil.make_archive("/content/smart_retail_submission", "zip", ROOT)
threading.Thread(target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning"), daemon=True).start(); time.sleep(3)
urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", "/content/cloudflared")
os.chmod("/content/cloudflared", 0o755)
tunnel_log = open("/content/cloudflared.log", "w", encoding="utf-8")
tunnel = subprocess.Popen(["/content/cloudflared", "tunnel", "--url", "http://127.0.0.1:8000"], stdout=tunnel_log, stderr=subprocess.STDOUT, text=True)
url = None
for _ in range(20):
    time.sleep(2)
    log_text = Path("/content/cloudflared.log").read_text(encoding="utf-8", errors="ignore")
    match = re.search(r"https://[-\w.]+trycloudflare\.com", log_text)
    if match: url = match.group(0); break
print("\nPUBLIC API URL:", url or "Tunnel is starting; inspect above logs.")
print("Swagger docs:", (url + "/docs") if url else "http://127.0.0.1:8000/docs")
print("API KEY:", API_KEY)
print("Submission ZIP: /content/smart_retail_submission.zip")
try:
    from google.colab import files
    files.download("/content/smart_retail_submission.zip")
except ImportError:
    pass

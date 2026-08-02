# AI-Powered Smart Retail & Customer Intelligence Platform

## Project description

This capstone is an end-to-end retail AI platform that classifies product images, identifies a returning identity in a consent-only face-recognition demonstration, analyses retail-review sentiment, and answers common customer-service questions. A single FastAPI service exposes all models through secured REST endpoints and records aggregate usage in SQL. It demonstrates data preparation, classical ML, deep learning, computer vision, NLP, MLOps, model serialization, API design, testing, and deployment preparation in one industry-style system.

## Technology coverage

| Programme tool/topic | Where it is used |
|---|---|
| Python, NumPy, Pandas, Jupyter/Colab | Entire training workflow |
| Matplotlib/Seaborn, EDA | Sectioned notebook training/evaluation cells |
| TensorFlow | CNN product classifier |
| OpenCV | grayscale, resize, blur, Canny, Haar detection, LBPH recognition |
| Hugging Face Datasets | Amazon Reviews Multi download |
| NLP | tokenization, punctuation removal, stopwords, lemmatization, TF-IDF |
| Logistic Regression / evaluation | sentiment and chatbot classifiers; accuracy and macro F1 |
| FastAPI, Pydantic, Swagger | production API and `/docs` |
| SQL | SQLite event log powering `/dashboard/stats` |
| Joblib / Keras / Pickle | model serialization |
| Docker, Render, AWS/Cloud Run | ready-to-deploy configuration and commands |
| Postman | importable request collection |
| Git/GitHub | version control and CI-ready repository structure |
| N8N | importable negative-feedback automation workflow |
| LangChain, OpenAI API, Ollama, Qdrant | optional RAG extension requirements; not needed for core demo |

## Colab code in the requested order

The complete runnable implementation is [one_click_colab.py](notebooks/one_click_colab.py). Upload it to Colab and run `!python /content/one_click_colab.py` for the entire pipeline. For a cell-by-cell presentation, use [smart_retail_colab.ipynb](notebooks/smart_retail_colab.ipynb) and present the sections below in order.

### 1. Install and import

```python
!pip -q install datasets==3.2.0 opencv-contrib-python-headless==4.10.0.84 nltk==3.9.1 fastapi==0.115.6 uvicorn==0.34.0 python-multipart==0.0.20 joblib==1.4.2
import cv2, joblib, nltk, numpy as np, pandas as pd, tensorflow as tf
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
nltk.download('stopwords', quiet=True); nltk.download('wordnet', quiet=True)
```

### 2. Download data

```python
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
reviews = load_dataset('goosmanlei/amazon_reviews_multi', 'en', split='train[:30000]').to_pandas()
from sklearn.datasets import fetch_lfw_people
lfw = fetch_lfw_people(min_faces_per_person=25, resize=1.0, color=False)
```

### 3. Clean and represent text

```python
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
stop_words = set(stopwords.words('english')) - {'no', 'nor', 'not', 'never'}
lemmatizer = WordNetLemmatizer()
def clean_text(text):
    tokens = re.sub(r'[^a-z0-9\\s]', ' ', str(text).lower()).split()
    return ' '.join(lemmatizer.lemmatize(t) for t in tokens if t not in stop_words)
reviews['text'] = (reviews.review_title.fillna('') + ' ' + reviews.review_body.fillna('')).map(clean_text)
reviews = reviews[reviews.text.ne('')].drop_duplicates('text')
reviews['sentiment'] = pd.cut(reviews.stars, [0, 2, 3, 5], labels=['negative', 'neutral', 'positive']).astype(str)
```

### 4. Train models, evaluate, serialize, and start the API

Do not replace the full implementation with shortened fragments: run [one_click_colab.py](notebooks/one_click_colab.py). It performs CNN training with augmentation and early stopping, TF-IDF bigram + class-balanced Logistic Regression, OpenCV LBPH training, chatbot training with fallback logic, metric reporting, smoke tests, serialization, and API startup. It generates `smart_retail_submission.zip` automatically.

## Deployment-ready code (do not run until you choose a cloud)

After running Colab, extract its `artifacts/` output into the repository's `artifacts/` folder. The API can be checked locally with:

```bash
pip install -r requirements.txt
set SMART_RETAIL_API_KEY=replace-with-a-long-random-secret
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000/docs`; this is the Swagger documentation. Import [Smart_Retail_API.postman_collection.json](postman/Smart_Retail_API.postman_collection.json) into Postman to test it.

Docker build/run:

```bash
docker build -t smart-retail-ai .
docker run -p 8000:8000 -e SMART_RETAIL_API_KEY=replace-with-a-long-random-secret smart-retail-ai
```

Render: push this repository to GitHub, create a Render Blueprint from [render.yaml](render.yaml), then set `SMART_RETAIL_API_KEY` in the Render dashboard. The image is already configured to use Render's `PORT` value.

AWS Cloud Run:

```bash
gcloud builds submit --tag gcr.io/PROJECT_ID/smart-retail-ai
gcloud run deploy smart-retail-ai --image gcr.io/PROJECT_ID/smart-retail-ai --platform managed --region asia-south1 --set-env-vars SMART_RETAIL_API_KEY=replace-with-a-long-random-secret
```

## Optional industry integrations

Install [requirements-rag.txt](requirements-rag.txt) only when you have a Qdrant endpoint and either an `OPENAI_API_KEY` or a local Ollama server. Index approved FAQ/product-policy documents in Qdrant and use LangChain to retrieve context before generating an answer. Do not use an LLM for the core project chatbot evaluation; the trained TF-IDF chatbot is deterministic, local, and easy to demonstrate.

Import [n8n_sentiment_webhook.json](integrations/n8n_sentiment_webhook.json) into N8N, configure `SMART_RETAIL_URL` and `SMART_RETAIL_API_KEY`, and it will call the sentiment endpoint then flag negative feedback for an operations workflow.

## Advanced stretch-goal upgrade

After completing the core Colab workflow, run [advanced_distilbert_colab.py](notebooks/advanced_distilbert_colab.py) in the same Colab runtime. It fine-tunes a three-class DistilBERT model and writes `artifacts/distilbert_sentiment/`; FastAPI detects this folder automatically and uses it for `/analyze-sentiment`, otherwise it safely uses the baseline TF-IDF model.

The upgraded API also includes `/ws/recognize-face` for binary JPEG/PNG camera frames, `/monitoring/summary` for confidence/drift and A/B outcomes, and `/chatbot/feedback` for user ratings. Start the dashboard with `streamlit run dashboard.py` after the API has logged events. The chatbot returns an `experiment_variant` (`A` or `B`); submit a 1–5 rating with `/chatbot/feedback` to compare the variants.

## Submission checklist

- Run the Colab file from start to finish and download `smart_retail_submission.zip`.
- Include the model metrics printed by Colab in the report/presentation.
- Show `/docs`, Postman calls, and `/dashboard/stats` in the demo.
- Include the consent, privacy, bias, retention, and non-biometric-alternative discussion for the face module.
- Commit source code, not personal face images or secrets, to GitHub.

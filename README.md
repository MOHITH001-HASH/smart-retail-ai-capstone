# AI-Powered Smart Retail & Customer Intelligence Platform

An end-to-end AI/ML capstone combining product image classification, a consent-only face-recognition demonstration, customer-review sentiment analysis, FAQ automation, monitoring, and deployment-ready APIs.

![System architecture](deliverables/architecture.png)

## Capabilities

| Module | Dataset / Input | Algorithm | Output |
|---|---|---|---|
| Product classification | Fashion-MNIST | TensorFlow CNN | Product category and confidence |
| Face demo | LFW / consented image | Haar cascade + OpenCV LBPH | Returning or unknown status |
| Sentiment analysis | Amazon Reviews Multi English | TF-IDF + Logistic Regression; optional DistilBERT | Negative, neutral, or positive |
| FAQ chatbot | Original retail intents | TF-IDF + Logistic Regression | Intent, response, confidence, A/B variant |
| Monitoring | API events and ratings | SQLite + Streamlit | Confidence and A/B dashboard |

## Colab workflow

1. Use the ordered Colab cells in [CAPSTONE_GUIDE.md](CAPSTONE_GUIDE.md).
2. Choose **Runtime -> Change runtime type -> T4 GPU**.
3. Run the core cells, then the optional DistilBERT upgrade cells.
4. Download the generated model-artifact ZIP and copy its contents into `artifacts/`.
5. Save the `.ipynb` notebook for submission.

## Local API

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:SMART_RETAIL_API_KEY = "replace-with-a-long-random-secret"
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000/docs` for Swagger documentation. All endpoints except `/health` need the `x-api-key` request header.

## Deployment preparation

```bash
docker build -t smart-retail-ai .
docker run -p 8000:8000 -e SMART_RETAIL_API_KEY=replace-with-a-long-random-secret smart-retail-ai
```

The repository includes `render.yaml` for Render, Cloud Run commands in the guide, a Postman collection, N8N workflow, Dockerfile, GitHub Actions CI, and Streamlit dashboard.

## Ethics and privacy

The face module is a classroom-only, consent-based demonstration. Do not use LFW or this model to identify customers in a real retail deployment. Real use requires explicit opt-in consent, a non-biometric alternative, retention/deletion controls, access restrictions, encryption, logging, bias evaluation, and legal review.

## Submission files

- [Professional report](deliverables/AI_Smart_Retail_Platform_Project_Report.docx)
- [Architecture diagram](deliverables/architecture.png)
- [Project guide](CAPSTONE_GUIDE.md)
- Colab notebook / cells and trained-artifacts ZIP

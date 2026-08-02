from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "deliverables"
OUT.mkdir(exist_ok=True)
DOCX = OUT / "AI_Smart_Retail_Platform_Project_Report.docx"
ARCH = OUT / "architecture.png"

BLUE = "2E74B5"
DARK = "1F4D78"
INK = "0B2545"
LIGHT = "F4F6F9"
GRAY = "555555"


def make_architecture():
    image = Image.new("RGB", (2200, 1160), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 35)
    small = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 28)
    boxes = [
        (90, 180, 530, 360, "Clients\nColab | Postman | Dashboard"),
        (820, 180, 1380, 360, "FastAPI Gateway\nAPI key + Swagger /docs"),
        (1580, 180, 2110, 360, "Storage\nSQLite + model artifacts"),
        (210, 690, 650, 900, "Computer Vision\nCNN + Haar + LBPH"),
        (880, 690, 1320, 900, "NLP\nTF-IDF / DistilBERT"),
        (1550, 690, 1990, 900, "Support AI\nFAQ chatbot + A/B test"),
    ]
    for x1, y1, x2, y2, label in boxes:
        draw.rounded_rectangle((x1, y1, x2, y2), radius=18, fill="#F4F6F9", outline="#2E74B5", width=5)
        lines = label.split("\n")
        total = sum(draw.textbbox((0, 0), line, font=font if i == 0 else small)[3] for i, line in enumerate(lines)) + 12
        y = (y1 + y2 - total) / 2
        for i, line in enumerate(lines):
            use_font = font if i == 0 else small
            bbox = draw.textbbox((0, 0), line, font=use_font)
            draw.text(((x1 + x2 - (bbox[2] - bbox[0])) / 2, y), line, fill="#0B2545", font=use_font)
            y += bbox[3] - bbox[1] + 12
    for start, end in [((620,270),(820,270)), ((1380,270),(1580,270)), ((1100,360),(430,690)), ((1100,360),(1100,690)), ((1100,360),(1770,690))]:
        draw.line((start, end), fill="#2E74B5", width=6)
        draw.ellipse((end[0]-12, end[1]-12, end[0]+12, end[1]+12), fill="#2E74B5")
    draw.text((530, 1040), "Figure 1. High-level architecture of the AI Smart Retail Platform", fill="#555555", font=small)
    image.save(ARCH)


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for side, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_widths(table, widths):
    table.autofit = False
    for row in table.rows:
        for cell, width in zip(row.cells, widths):
            cell.width = Inches(width)
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def set_font(run, size=11, color="000000", bold=False, italic=False):
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color)
    run.bold = bold
    run.italic = italic


def add_page_number(paragraph):
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar"); fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText"); instr_text.set(qn("xml:space"), "preserve"); instr_text.text = "PAGE"
    fld_char2 = OxmlElement("w:fldChar"); fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1); run._r.append(instr_text); run._r.append(fld_char2)


def add_toc(paragraph):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar"); begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText"); instruction.set(qn("xml:space"), "preserve"); instruction.text = 'TOC \\o "1-3" \\h \\z \\u'
    separate = OxmlElement("w:fldChar"); separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t"); text.text = "Update this table of contents in Word: right-click and select Update Field."
    separate.append(text)
    end = OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instruction, separate, end])


def add_para(doc, text="", bold_lead=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.333
    if bold_lead and text.startswith(bold_lead):
        set_font(p.add_run(bold_lead), bold=True)
        set_font(p.add_run(text[len(bold_lead):]))
    else:
        set_font(p.add_run(text))
    return p


def add_bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.208
        set_font(p.add_run(item))


def add_table(doc, headers, rows, widths):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    set_table_widths(table, widths)
    for cell, header in zip(table.rows[0].cells, headers):
        set_cell_shading(cell, "F4F6F9")
        p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(p.add_run(header), size=10, color=INK, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            p = cell.paragraphs[0]
            set_font(p.add_run(str(value)), size=9.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return table


def heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.keep_with_next = True
    p.add_run(text)
    return p


def build_report():
    make_architecture()
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(.492)
    section.footer_distance = Inches(.492)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"; normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal.font.size = Pt(11)
    for name, size, color, before, after in [("Heading 1", 16, BLUE, 18, 10), ("Heading 2", 13, BLUE, 12, 6), ("Heading 3", 12, DARK, 8, 4)]:
        style = doc.styles[name]
        style.font.name = "Calibri"; style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style.font.size = Pt(size); style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before); style.paragraph_format.space_after = Pt(after)

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_font(header.add_run("AI Smart Retail Platform | Major Project Report"), size=9, color=GRAY)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(footer.add_run("Academic Submission | Page "), size=9, color=GRAY)
    add_page_number(footer)

    # Cover
    for _ in range(7): doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("MAJOR PROJECT REPORT"), size=13, color=BLUE, bold=True)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("AI-Powered Smart Retail &\nCustomer Intelligence Platform"), size=27, color=INK, bold=True)
    p.paragraph_format.space_after = Pt(14)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("An End-to-End Computer Vision, NLP, MLOps, and API Deployment Solution"), size=13, color=GRAY, italic=True)
    doc.add_paragraph()
    meta = doc.add_table(rows=4, cols=2); meta.style = "Table Grid"; set_table_widths(meta, [1.8, 4.7])
    for row, label, value in zip(meta.rows, ["Prepared by", "Institution", "Programme", "Submission date"], ["[Student Name]", "[Institution / College Name]", "Artificial Intelligence & Machine Learning Internship", "[Insert Date]"]):
        set_cell_shading(row.cells[0], "F4F6F9")
        set_font(row.cells[0].paragraphs[0].add_run(label), bold=True, color=INK)
        set_font(row.cells[1].paragraphs[0].add_run(value))
    doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("This report documents the design, implementation, evaluation, and deployment readiness of the capstone solution."), size=10.5, color=GRAY)
    doc.add_page_break()

    heading(doc, "Table of Contents", 1)
    p = doc.add_paragraph(); add_toc(p)
    doc.add_page_break()

    heading(doc, "Abstract", 1)
    add_para(doc, "This project presents an AI-Powered Smart Retail and Customer Intelligence Platform that integrates product image classification, consent-only face-recognition demonstration, customer-review sentiment analysis, and FAQ automation within a single FastAPI application. The solution applies TensorFlow, OpenCV, scikit-learn, Hugging Face datasets, SQLite, Docker, Postman, N8N, and deployment-ready cloud configuration. The platform is designed as an industry-style capstone: models are serialized, endpoints are secured by an API key, requests are logged for monitoring, and documentation is exposed through Swagger. The report also documents advanced extensions including DistilBERT sentiment analysis, WebSocket recognition, A/B chatbot testing, and a Streamlit dashboard.")

    heading(doc, "1. Introduction", 1)
    add_para(doc, "Retail and e-commerce organisations receive high volumes of product images, customer reviews, support requests, and store interactions. Handling these data streams manually is slow, difficult to scale, and inconsistent. The proposed platform addresses this problem by combining computer vision and natural language processing into one deployable service that supports decision-making and customer service.")
    heading(doc, "1.1 Problem Statement", 2)
    add_para(doc, "The business challenge is to automate selected retail intelligence tasks without building disconnected prototype models. The system must classify products, analyse customer feedback, answer frequently asked questions, record operational events, and expose all capabilities through a professional API. The face-recognition component is limited to a consent-only academic demonstration and must not be used for real customer identification without legal, ethical, privacy, security, and fairness controls.")
    heading(doc, "1.2 Objectives", 2)
    add_bullets(doc, ["Build a TensorFlow product-category classifier for fashion retail images.", "Implement OpenCV preprocessing, Haar face detection, and an LBPH academic face-recognition demonstration.", "Clean retail-review text and classify it as negative, neutral, or positive.", "Develop a hybrid FAQ chatbot using rule content and ML-based intent classification.", "Deploy all modules through FastAPI with Pydantic validation, Swagger documentation, API-key security, and SQLite analytics.", "Demonstrate MLOps practices through model versioning, Docker, GitHub Actions, Postman, N8N, monitoring, and deployment-ready cloud configuration."])

    heading(doc, "2. System Architecture", 1)
    add_para(doc, "The architecture follows a modular service design. Clients such as Colab demonstrations, Postman, a browser dashboard, or an N8N workflow call a FastAPI gateway. The gateway routes each request to the appropriate computer-vision, sentiment, or chatbot model and writes operational results to SQLite. Trained artifacts are loaded once at API startup, reducing repeated model-loading overhead.")
    doc.add_picture(str(ARCH), width=Inches(6.45))
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; set_font(p.add_run("Figure 1. System architecture"), size=9, color=GRAY, italic=True)
    add_table(doc, ["Layer", "Responsibilities", "Technology"], [["Client", "Colab demo, Postman testing, dashboard, workflow automation", "Jupyter, Postman, Streamlit, N8N"], ["API gateway", "Validation, security, routing, Swagger documentation", "FastAPI, Pydantic, Uvicorn"], ["AI services", "Image, face, sentiment, intent classification", "TensorFlow, OpenCV, scikit-learn, Transformers"], ["Storage", "Models, event logs, monitoring, chatbot ratings", "Keras, Joblib, Pickle, JSON, SQLite"]], [1.2, 3.4, 1.9])

    heading(doc, "3. Datasets and Data Preparation", 1)
    add_table(doc, ["Module", "Dataset", "Purpose", "Preparation"], [["Product classification", "Fashion-MNIST", "Ten-category fashion image classification", "Normalize pixels to 0-1 and reshape to 28 x 28 x 1"], ["Sentiment analysis", "Amazon Reviews Multi (English)", "Retail review classification", "Combine title and review body; map 1-2/3/4-5 stars to negative/neutral/positive"], ["Face demonstration", "Labeled Faces in the Wild (LFW)", "Academic LBPH recognition practice", "Resize grayscale face images to 94 x 125"], ["Chatbot", "Original intents JSON", "Retail support intent classification", "Clean patterns and pair them with tags and responses"]], [1.25, 1.8, 1.7, 1.75])
    heading(doc, "3.1 Text Cleaning Pipeline", 2)
    add_bullets(doc, ["Convert text to lowercase for consistency.", "Remove punctuation and non-alphanumeric characters.", "Tokenize text into individual terms.", "Remove stopwords while retaining negation words such as not, no, nor, and never.", "Lemmatize words to reduce variants to a common base form.", "Drop empty and duplicate reviews before model training."])
    heading(doc, "3.2 Exploratory Analysis", 2)
    add_para(doc, "The notebook visualises sentiment class distribution and Fashion-MNIST sample images. These plots should be inserted into the final report after the Colab run. Replace this sentence with screenshots of the actual distribution chart and sample-image grid from the notebook.")

    heading(doc, "4. Model Design and Training", 1)
    heading(doc, "4.1 Product Classification", 2)
    add_para(doc, "A compact convolutional neural network is used because Fashion-MNIST consists of low-resolution 28 x 28 grayscale images. The architecture uses data augmentation, convolutional layers, batch normalisation, max pooling, global average pooling, dropout, and a ten-class softmax output. Early stopping and learning-rate reduction control overfitting. For real high-resolution retail photos, MobileNetV2 transfer learning is recommended as a future production enhancement.")
    heading(doc, "4.2 Face Recognition Demonstration", 2)
    add_para(doc, "OpenCV applies grayscale conversion, resizing, Gaussian blur, Canny edge detection, and Haar-cascade face detection. The LBPH recogniser compares a detected face against stored encodings and applies a distance threshold. The endpoint returns returning_customer only when a match is sufficiently close; otherwise it returns unknown_customer. This reduces overconfident matches but does not make the feature suitable for real-world customer surveillance.")
    heading(doc, "4.3 Sentiment Analysis", 2)
    add_para(doc, "The baseline uses TF-IDF unigram and bigram features with class-balanced Logistic Regression. It is fast, explainable, and appropriate for API deployment. The advanced upgrade fine-tunes DistilBERT for three-class classification. The report should compare baseline and DistilBERT accuracy and macro F1 using the exact metrics produced in Colab.")
    heading(doc, "4.4 Chatbot", 2)
    add_para(doc, "The chatbot is hybrid by design. An original retail FAQ intent dataset supplies business-safe responses for greetings, order tracking, returns, shipping, store hours, and payment. TF-IDF plus Logistic Regression predicts intent. If confidence is below 0.35, the system returns a clarification response rather than fabricating an answer. A/B variants append a helpful closing prompt for one group; ratings are logged to compare outcomes.")

    heading(doc, "5. Implementation and Code Organisation", 1)
    add_table(doc, ["File / Component", "Professional responsibility"], [["notebooks/one_click_colab.py", "Core Colab installation, training, export, temporary demo API"], ["notebooks/advanced_distilbert_colab.py", "Optional advanced transformer training"], ["app/main.py", "FastAPI application, models, endpoints, monitoring, WebSocket"], ["app/cv_utils.py", "Reusable OpenCV preprocessing utilities"], ["dashboard.py", "Streamlit monitoring and A/B dashboard"], ["Dockerfile and render.yaml", "Container and cloud deployment readiness"], ["tests/test_api_contract.py", "Endpoint contract validation"], ["postman/ and integrations/", "API test collection and N8N workflow"]], [2.15, 4.35])
    heading(doc, "5.1 Core API Endpoints", 2)
    add_table(doc, ["Method", "Endpoint", "Output"], [["POST", "/classify-product", "Predicted category and confidence"], ["POST", "/recognize-face", "Demo identity status, distance, and face box"], ["POST", "/analyze-sentiment", "Negative, neutral, or positive sentiment and confidence"], ["POST", "/chatbot", "Intent, safe response, confidence, and A/B variant"], ["POST", "/chatbot/feedback", "Persist A/B rating"], ["GET", "/dashboard/stats", "Aggregate event counts"], ["GET", "/monitoring/summary", "Confidence and A/B monitoring summary"], ["WebSocket", "/ws/recognize-face", "Real-time image-frame recognition response"]], [0.8, 2.1, 3.6])
    heading(doc, "5.2 Security and Validation", 2)
    add_para(doc, "FastAPI uses Pydantic request models to validate text length, chatbot experiment variant, and feedback rating. Endpoints require the x-api-key header. In a production environment, the API key must be stored only in a secret manager or environment variable; it must never be embedded in a public notebook, report, Docker image, or Git repository.")

    heading(doc, "6. Evaluation and Results", 1)
    add_para(doc, "Insert the actual values from the completed Colab notebook below. Do not fabricate metrics. The exact values are part of the evidence that the solution was trained and tested.")
    add_table(doc, ["Model", "Metric", "Actual value to insert", "Evidence"], [["CNN product classifier", "Test accuracy", "[Insert Colab accuracy]", "Training plot and evaluation output"], ["TF-IDF sentiment baseline", "Accuracy and macro F1", "[Insert values]", "Classification report and confusion matrix"], ["DistilBERT sentiment upgrade", "Accuracy and macro F1", "[Insert values]", "Trainer evaluation output"], ["Chatbot", "Intent examples", "[Insert tested examples]", "Swagger or Postman screenshots"], ["Face demo", "Recognition threshold", "Distance < 70", "Consent-only demonstration output"]], [1.65, 1.25, 1.75, 1.85])

    heading(doc, "7. Deployment and MLOps", 1)
    add_para(doc, "The trained models are saved as a Keras .keras classifier, Joblib .joblib classifiers and vectorizers, Pickle face-name mappings, OpenCV .yml model file, and JSON metadata. A model manifest identifies the project version and model types. The production API loads artifacts at startup. Docker packages the application, render.yaml supports Render deployment, and Cloud Run commands are included for AWS-style managed deployment preparation.")
    add_bullets(doc, ["Git and GitHub are used for source control; .gitignore prevents secrets, databases, and large model files from being committed.", "GitHub Actions runs compilation and API-contract tests on push or pull request.", "Postman collection provides repeatable endpoint validation.", "N8N workflow forwards feedback to sentiment analysis and can trigger escalation for negative reviews.", "Streamlit visualises event counts, confidence, low-confidence predictions, and chatbot A/B ratings.", "The monitoring endpoint supports basic confidence-drift review; production monitoring should add alerts, retention rules, and model-performance audits."])

    heading(doc, "8. Ethics, Privacy, and Responsible AI", 1)
    add_para(doc, "Facial recognition presents substantial privacy, consent, bias, and governance risks. This project treats LFW and LBPH strictly as a learning demonstration. A real retail system must obtain explicit informed opt-in consent, provide a non-biometric alternative, define data-retention and deletion rules, encrypt data, restrict access, maintain audit logs, assess demographic performance, and comply with applicable law. The system must never use a face result to deny service, set pricing, infer sensitive attributes, or make consequential automated decisions.")
    add_para(doc, "Review-star labels are proxy sentiment labels rather than direct human annotation. Model output should be presented as decision support, monitored for error, and checked against representative business data before operational use. Low-confidence responses should be routed to a human agent or safe fallback flow.")

    heading(doc, "9. Limitations and Future Enhancements", 1)
    add_bullets(doc, ["Replace Fashion-MNIST with a consented, real retail product-image dataset and MobileNetV2 transfer learning.", "Evaluate DistilBERT against a domain-specific manually labelled retail validation set.", "Add user authentication, role-based access control, rate limiting, encryption, and a managed database.", "Use Qdrant with LangChain plus an approved policy corpus for retrieval-augmented answers.", "Optionally integrate OpenAI API or Ollama behind documented privacy and safety controls.", "Add MLflow or a model registry, production drift alerts, CI/CD deployment gates, and scheduled model retraining."])

    heading(doc, "10. Conclusion", 1)
    add_para(doc, "The AI-Powered Smart Retail and Customer Intelligence Platform demonstrates an integrated approach to applied machine learning. It combines computer vision, NLP, deep learning, model serialization, API engineering, monitoring, and deployment readiness in a coherent system rather than isolated experiments. The solution satisfies the capstone objective of solving a realistic business problem while documenting responsible AI constraints and a practical path to production improvement.")

    heading(doc, "References", 1)
    refs = ["TensorFlow. Fashion-MNIST dataset documentation. https://www.tensorflow.org/api_docs/python/tf/keras/datasets/fashion_mnist", "Hugging Face. Amazon Reviews Multi dataset. https://huggingface.co/datasets/goosmanlei/amazon_reviews_multi", "scikit-learn. fetch_lfw_people documentation. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_lfw_people.html", "FastAPI. Official documentation. https://fastapi.tiangolo.com/", "OpenCV. Official documentation. https://docs.opencv.org/", "Hugging Face Transformers. Official documentation. https://huggingface.co/docs/transformers/"]
    for ref in refs:
        p = doc.add_paragraph(style="List Number"); p.paragraph_format.space_after = Pt(4); set_font(p.add_run(ref), size=10)

    heading(doc, "Appendix A: Demonstration Checklist", 1)
    add_bullets(doc, ["Show Colab GPU configuration and model training outputs.", "Show product classification response in Swagger or Postman.", "Show sentiment, chatbot, and dashboard-statistics responses.", "Show API-key header in Swagger Authorize flow.", "Show Dockerfile, render.yaml, GitHub Actions, Postman collection, and N8N workflow.", "Show Streamlit dashboard after generating API events.", "Explain consent-only limitation of the face-recognition demonstration."])
    heading(doc, "Appendix B: Required Screenshots", 1)
    add_bullets(doc, ["Fashion-MNIST sample image grid and CNN accuracy plot.", "Sentiment class-distribution graph and confusion matrix.", "DistilBERT evaluation output.", "Swagger /docs endpoint list and successful request examples.", "Postman collection run and Streamlit dashboard.", "Temporary Colab public URL or local Docker API response."])

    doc.save(DOCX)
    print("Report created successfully")


if __name__ == "__main__":
    build_report()

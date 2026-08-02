"""Run after the core Colab cells. Requires `reviews` and `ARTIFACTS` in memory.
Trains an optional three-class DistilBERT sentiment model and saves it for FastAPI.
"""
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers==4.48.0", "accelerate==1.2.1", "evaluate==0.4.3"])

from datasets import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments
import evaluate
import numpy as np

label_to_id = {"negative": 0, "neutral": 1, "positive": 2}
id_to_label = {value: key for key, value in label_to_id.items()}

# A stratified 12k subset is deliberate: it trains within a Colab GPU session.
bert_data = reviews.groupby("sentiment", group_keys=False).apply(lambda frame: frame.sample(min(len(frame), 4000), random_state=SEED)).reset_index(drop=True)
train_df, eval_df = train_test_split(bert_data[["text", "sentiment"]], test_size=0.2, random_state=SEED, stratify=bert_data["sentiment"])
train_ds = Dataset.from_pandas(train_df.assign(label=train_df.sentiment.map(label_to_id))[["text", "label"]], preserve_index=False)
eval_ds = Dataset.from_pandas(eval_df.assign(label=eval_df.sentiment.map(label_to_id))[["text", "label"]], preserve_index=False)

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=160)
train_ds = train_ds.map(tokenize, batched=True)
eval_ds = eval_ds.map(tokenize, batched=True)

model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=3, id2label=id_to_label, label2id=label_to_id)
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")
def compute_metrics(prediction):
    logits, labels = prediction
    predictions = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_metric.compute(predictions=predictions, references=labels)["accuracy"], "macro_f1": f1_metric.compute(predictions=predictions, references=labels, average="macro")["f1"]}

args = TrainingArguments(output_dir="/content/distilbert_checkpoints", learning_rate=2e-5, per_device_train_batch_size=16, per_device_eval_batch_size=32, num_train_epochs=2, weight_decay=0.01, eval_strategy="epoch", save_strategy="no", report_to="none", fp16=tf.config.list_physical_devices("GPU") != [])
trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds, processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer=tokenizer), compute_metrics=compute_metrics)
trainer.train()
metrics = trainer.evaluate()
print(metrics)

output_dir = ARTIFACTS / "distilbert_sentiment"
trainer.save_model(str(output_dir))
tokenizer.save_pretrained(str(output_dir))
print(f"Saved optional DistilBERT model to {output_dir}")

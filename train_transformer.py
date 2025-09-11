# train_transformer.py
import pandas as pd, numpy as np, evaluate
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, TrainingArguments, Trainer
from sklearn.model_selection import train_test_split

model_name = "ai4bharat/IndicBERTv2-SS"
df = pd.read_csv("mca21_synthetic_comments_large.csv")

labels = sorted(df["Sentiment_Label"].unique())
label2id = {l:i for i,l in enumerate(labels)}
id2label = {i:l for l,i in label2id.items()}
df["label"] = df["Sentiment_Label"].map(label2id)

tr_df, te_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
ds = DatasetDict({
    "train": Dataset.from_pandas(tr_df[["Comment_Text","label"]].rename(columns={"Comment_Text":"text"}), preserve_index=False),
    "test":  Dataset.from_pandas(te_df[["Comment_Text","label"]].rename(columns={"Comment_Text":"text"}), preserve_index=False),
})

tok = AutoTokenizer.from_pretrained("bert_based_uncased")
ds = ds.map(lambda b: tok(b["text"], truncation=True), batched=True)
collator = DataCollatorWithPadding(tokenizer=tok)

m = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(labels), id2label=id2label, label2id=label2id)

metric = evaluate.load("f1")
def compute_metrics(eval_pred):
    logits, y_true = eval_pred
    y_pred = np.argmax(logits, axis=-1)
    return {
        "f1_micro": metric.compute(predictions=y_pred, references=y_true, average="micro")["f1"],
        "f1_macro": metric.compute(predictions=y_pred, references=y_true, average="macro")["f1"],
    }

args = TrainingArguments(
    output_dir="out_indicbert_sentiment",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=3e-5,
    num_train_epochs=5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="eval_f1_macro"
)

trainer = Trainer(
    model=m, args=args,
    train_dataset=ds["train"], eval_dataset=ds["test"],
    tokenizer=tok, data_collator=collator, compute_metrics=compute_metrics
)
trainer.train(); trainer.evaluate()
trainer.save_model("model_indicbert_sentiment"); tok.save_pretrained("model_indicbert_sentiment")

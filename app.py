
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from summarize_keywords import summarize_and_keywords
from wordcloud_gen import make_wordcloud
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

st.set_page_config(page_title="MCA21 e-Consultation Analytics", layout="wide")
st.title("MCA21 e-Consultation: Synthetic Sentiment & Insights")

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

df = load_data("mca21_synthetic_comments_large.csv")
left, right = st.columns([2,3])

with left:# ...existing code...
st.subheader("Word cloud")
comment_texts = [t for t in subset["Comment_Text"].tolist() if isinstance(t, str) and t.strip()]
if comment_texts:
    make_wordcloud(comment_texts, out_path="wc.png")
    try:
        st.image("wc.png")
    except Exception:
        st.warning("Word cloud image could not be loaded.")
else:
    st.info("No comments available for this draft to generate a word cloud.")
# ...existing code...
    st.subheader("Sentiment distribution")
    fig, ax = plt.subplots()
    sns.countplot(x="Sentiment_Label", data=df, ax=ax)
    st.pyplot(fig)

    st.subheader("Filter")
    draft = st.selectbox("Draft_ID", sorted(df["Draft_ID"].unique()))
    subset = df[df["Draft_ID"]==draft]
    st.write(f"{len(subset)} comments for {draft}")

    st.subheader("Word cloud")
    if subset["Comment_Text"].tolist():
        make_wordcloud(subset["Comment_Text"].tolist(), out_path="wc.png")
        st.image("wc.png")
    else:
        st.info("No comments available for this draft to generate a word cloud.")

with right:
    st.subheader("Explore a comment")
    row = st.selectbox("Select Comment_ID", subset["Comment_ID"].tolist())
    sample = subset[subset["Comment_ID"] == row].iloc[0]
    st.write(f"Text: {sample['Comment_Text']}")
    st.write(f"Label: {sample['Sentiment_Label']}")

    st.subheader("Extractive summary & keyphrases")
    summary, phrases = summarize_and_keywords(sample["Comment_Text"])
    st.write("Summary:", " ".join(summary))
    st.write("Keyphrases:", ", ".join(phrases))

    st.subheader("Model inference (Transformer)")
    # Optional: point to your fine-tuned directory
    model_dir = st.text_input("Model path (fine-tuned)", "model_indicbert_sentiment")
    if st.button("Run prediction"):
        tok = AutoTokenizer.from_pretrained(model_dir)
        mdl = AutoModelForSequenceClassification.from_pretrained(model_dir)
        inputs = tok(sample["Comment_Text"], return_tensors="pt", truncation=True)
        with torch.no_grad():
            logits = mdl(**inputs).logits
        pred_id = int(torch.argmax(logits, dim=-1))
        labels = mdl.config.id2label
        st.success(f"Predicted: {labels[pred_id]}")

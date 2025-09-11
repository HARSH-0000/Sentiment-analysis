# summarize_keywords.py
import spacy, pytextrank
nlp = spacy.load("en_core_web_sm")
nlp.add_pipe("textrank")

def summarize_and_keywords(text, top_k=6, sent_k=2):
    doc = nlp(text)
    keyphrases = [p.text for p in doc._.phrases[:top_k]]
    summary_sents = [s.text for s in doc._.textrank.summary(limit_sentences=sent_k)]
    return summary_sents, keyphrases

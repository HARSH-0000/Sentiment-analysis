# generate_mca21.py
import random, csv
random.seed(42)

draft_ids = [f"DRAFT2025-{i}" for i in range(1,6)]

positive = [
    "This amendment will improve compliance and ease the process for small businesses.",
    "The draft provides clear guidance and will reduce regulatory burden.",
    "Clarity on filings will help startups operate more efficiently."
]
negative = [
    "These changes are unnecessary and will increase compliance costs.",
    "I oppose the new penalty provisions as they are too harsh.",
    "The proposal lacks clarity and adds administrative overhead."
]
neutral = [
    "The draft is clear but section 3 requires further clarification.",
    "Implementation timelines need to be specified in more detail.",
    "Please define thresholds for penalties in Annexure A."
]
suggestive = [
    "Consider a phased rollout with pilot testing before full implementation.",
    "Please align the filing deadline with GST timelines to reduce duplication.",
    "Introduce a grievance redressal portal for MSMEs to report issues."
]

paragraph_addons = [
    "Stakeholders may benefit from clearer FAQs, implementation playbooks, and sandbox trials for early adopters.",
    "Coordination with other regulators could minimize duplication and ensure consistency in compliance calendars.",
    "A phased transition and targeted outreach for MSMEs can help mitigate operational disruption."
]

def synthesize(n=200, include_suggestive=False, paragraphs=False):
    sentiments = ["Positive", "Negative", "Neutral"]
    if include_suggestive:
        sentiments.append("Suggestive")
    rows = []
    for cid in range(1, n+1):
        s = random.choice(sentiments)
        if s == "Positive": base = random.choice(positive)
        elif s == "Negative": base = random.choice(negative)
        elif s == "Neutral": base = random.choice(neutral)
        else: base = random.choice(suggestive)
        if paragraphs:
            base = base + " " + random.choice(paragraph_addons)
        rows.append({
            "Comment_ID": cid,
            "Draft_ID": random.choice(draft_ids),
            "Comment_Text": base,
            "Sentiment_Label": s
        })
    return rows

def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Comment_ID","Draft_ID","Comment_Text","Sentiment_Label"])
        w.writeheader()
        w.writerows(rows)

# 10-row sample
write_csv("mca21_synthetic_comments.csv", synthesize(n=10, include_suggestive=False, paragraphs=False))
# 200-row main
write_csv("mca21_synthetic_comments_large.csv", synthesize(n=200, include_suggestive=False, paragraphs=False))
# Optional: 200-row with paragraph-style comments
write_csv("mca21_synthetic_comments_large_paragraphs.csv", synthesize(n=200, include_suggestive=True, paragraphs=True))

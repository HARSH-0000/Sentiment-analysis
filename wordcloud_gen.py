# wordcloud_gen.py
from wordcloud import WordCloud
import matplotlib.pyplot as plt

def make_wordcloud(texts, out_path="wordcloud.png"):
    wc = WordCloud(width=1000, height=500, background_color="white").generate(" ".join(texts))
    plt.figure(figsize=(10,5)); plt.imshow(wc, interpolation="bilinear"); plt.axis("off")
    plt.tight_layout(); plt.savefig(out_path); plt.close()

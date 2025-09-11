import requests
from bs4 import BeautifulSoup
import pandas as pd

# URL of the page (replace with actual page link)
url = "https://share.google/SoPYtZEL6pzczsWP5"

# Send GET request
response = requests.get(url)
soup = BeautifulSoup(response.text, "html.parser")

# Extract all comments
comments = []
for comment in soup.find_all("div", class_="comment_body"):
    paragraph = comment.get_text(strip=True)
    comments.append(paragraph)

# Store in CSV
df = pd.DataFrame(comments, columns=["Comment"])
df.to_csv("comments.csv", index=False, encoding="utf-8")

print("Scraping complete. Saved to comments.csv")

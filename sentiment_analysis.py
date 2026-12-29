from newsapi import NewsApiClient
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import os

NEWS_API_KEY = "de3085cb9fd14931951da92ba61a7792"

newsapi = NewsApiClient(api_key=NEWS_API_KEY)
analyzer = SentimentIntensityAnalyzer()

def get_sentiment(stock_name):
    articles = newsapi.get_everything(
        q=stock_name,
        language="en",
        sort_by="publishedAt",
        page_size=10
    )

    scores = []

    for article in articles["articles"]:
        text = (article.get("title") or "") + " " + (article.get("description") or "")
        score = analyzer.polarity_scores(text)["compound"]
        scores.append(score)

    if len(scores) == 0:
        return 0.0

    return round(sum(scores) / len(scores), 3)

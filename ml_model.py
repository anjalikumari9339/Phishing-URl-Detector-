
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

data = {
    "url": [
        "https://google.com",
        "https://bank-secure-login.com",
        "http://verify-account-update.net",
        "https://github.com",
        "http://login-free-gift.ru",
        "https://microsoft.com",
        "http://secure-bank-verify.com",
        "https://wikipedia.org"
    ],
    "label": [0, 1, 1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

vectorizer = CountVectorizer(
    analyzer="char",
    ngram_range=(2, 5)
)

X = vectorizer.fit_transform(df["url"])

model = LogisticRegression(max_iter=1000)
model.fit(X, df["label"])


def predict_url(url):

    if not url or not url.strip():
        return "Invalid URL"

    vec = vectorizer.transform([url.strip()])
    prediction = model.predict(vec)[0]

    if prediction == 1:
        return "Phishing"
    else:
        return "Safe"

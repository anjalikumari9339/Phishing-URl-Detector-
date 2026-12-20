import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

data = {
    "url": [
        "https://google.com",
        "https://bank-secure-login.com",
        "http://verify-account-update.net",
        "https://github.com",
        "http://login-free-gift.ru"
    ],
    "label": [0, 1, 1, 0, 1]
}

df = pd.DataFrame(data)

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["url"])

model = LogisticRegression()
model.fit(X, df["label"])

def predict_url(url):
    vec = vectorizer.transform([url])
    prediction = model.predict(vec)[0]
    return "Phishing" if prediction == 1 else "Safe"

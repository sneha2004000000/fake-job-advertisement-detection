from flask import Flask, render_template, request
import pickle
import re
import nltk
import numpy as np
from nltk.corpus import stopwords

# Download stopwords (first run only)
# nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

app = Flask(__name__)

# Load trained model & vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Rule-based red flags
RED_FLAGS = [
    "urgent", "easy money", "no experience",
    "work from home", "registration fee",
    "limited slots", "earn fast"
]

# ------------------ TEXT CLEANING ------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)

# ------------------ EXPLAINABLE AI ------------------
def influential_words(text, top_n=5):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned]).toarray()[0]
    feature_names = vectorizer.get_feature_names_out()
    coefs = model.coef_[0]

    scores = vec * coefs
    top_indices = scores.argsort()[-top_n:]
    return [feature_names[i] for i in top_indices if scores[i] != 0]

# ------------------ RECRUITER CREDIBILITY ------------------
def recruiter_credibility(text):

    score = 50

    # suspicious email domains
    if "@gmail.com" in text or "@yahoo.com" in text:
        score -= 20

    # suspicious keywords
    suspicious_words = ["registration fee", "earn fast", "urgent"]

    for word in suspicious_words:
        if word in text.lower():
            score -= 10

    # company website presence
    if "www." in text or ".com" in text:
        score += 10

    return max(0, min(score, 100))


# ------------------ ROUTES ------------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    job_text = request.form["job_text"]

    # Text preprocessing
    cleaned = clean_text(job_text)

    # Convert text to vector
    vector = vectorizer.transform([cleaned])

    # ML prediction
    fake_prob = model.predict_proba(vector)[0][1]

    # Trust score
    trust_score = int((1 - fake_prob) * 100)

    # Risk level
    if trust_score < 40:
        risk = "High Risk"
    elif trust_score < 70:
        risk = "Medium Risk"
    else:
        risk = "Low Risk"

    # Confidence warning
    if 0.4 <= fake_prob <= 0.6:
        confidence = "⚠️ Low confidence – manual verification recommended"
    else:
        confidence = "✅ High confidence prediction"

    # Rule-based suspicious indicators
    found_flags = [w for w in RED_FLAGS if w in job_text.lower()]

    # Explainable AI
    top_words = influential_words(job_text)

    # Recruiter credibility score
    credibility_score = recruiter_credibility(job_text)

    if credibility_score < 40:
        credibility_level = "Low Credibility"
    elif credibility_score < 70:
        credibility_level = "Medium Credibility"
    else:
        credibility_level = "High Credibility"

    return render_template(
        "result.html",
        trust_score=trust_score,
        risk=risk,
        confidence=confidence,
        flags=found_flags,
        top_words=top_words,
        credibility_score=credibility_score,
        credibility_level=credibility_level
    )


if __name__ == "__main__":
    app.run(debug=True)
    print("hello world" )
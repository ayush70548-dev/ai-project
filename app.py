import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

data = {
    "text": [
        "I love this product",
        "This is the worst experience",
        "Amazing service and quality",
        "I hate this",
        "Very good and satisfying",
        "Terrible and bad",
        "Excellent work",
        "Not worth it",
        "Super happy with results",
        "Waste of money"
    ],
    "label": [
        "positive",
        "negative",
        "positive",
        "negative",
        "positive",
        "negative",
        "positive",
        "negative",
        "positive",
        "negative"
    ]
}

df = pd.DataFrame(data)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["text"])

model = MultinomialNB()
model.fit(X, df["label"])

st.title("AI Sentiment Analysis System")

user_input = st.text_area("Enter text:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter text")
    else:
        vec = vectorizer.transform([user_input])
        result = model.predict(vec)
        st.success(f"Prediction: {result[0]}")
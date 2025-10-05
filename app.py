# app.py
import streamlit as st
import pickle
import re
from sklearn.feature_extraction.text import TfidfVectorizer

# Load model and vectorizer
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# Streamlit UI
st.title("📧 Spam/Ham Email Classifier")
st.write("Enter a message below to check if it's **Spam** or **Ham**!")

input_msg = st.text_area("Enter your message here:")

if st.button("Predict"):
    if input_msg.strip() == "":
        st.warning("Please enter a message.")
    else:
        cleaned = clean_text(input_msg)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]

        if prediction == 1:
            st.error("🚨 This message is **SPAM**!")
        else:
            st.success("✅ This message is **HAM (Not Spam)**.")

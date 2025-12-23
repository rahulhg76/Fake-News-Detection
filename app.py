import streamlit as st
import pickle

st.set_page_config(page_title="Fake News Detection", layout="centered")

st.title("📰 Fake News Detection System")

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

news = st.text_area("Enter News Text")

if st.button("Check"):
    if news.strip() == "":
        st.warning("Please enter some text")
    else:
        data = vectorizer.transform([news])
        prediction = model.predict(data)[0]
        probability = model.predict_proba(data)[0]

        confidence = round(max(probability) * 100, 2)

        if prediction == 1:
            st.error(f"❌ This news is FAKE\n\nConfidence: {confidence}%")
        else:
            st.success(f"✅ This news is REAL\n\nConfidence: {confidence}%")

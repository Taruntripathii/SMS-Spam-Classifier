import streamlit as st
import pickle
import string
from nltk.corpus import stopwords
import nltk
from nltk.stem.porter import PorterStemmer

ps = PorterStemmer()


def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)


tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

# --- Page config ---
st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="centered")

# --- Header ---
st.title("📩 SMS Spam Detector")
st.markdown(
    "Built by **Tarun** | CSE-AI, 2nd Year — GITS, Udaipur"
)
st.markdown("---")

# --- Input ---
st.subheader("Paste your SMS below:")
input_sms = st.text_area("", placeholder="e.g. Congratulations! You've won a free prize. Call now to claim.", height=150)

# --- Predict ---
if st.button("🔍 Check Message"):
    if input_sms.strip() == "":
        st.warning("Please enter a message first.")
    else:
        transformed_sms = transform_text(input_sms)
        vector_input = tfidf.transform([transformed_sms])
        result = model.predict(vector_input)[0]

        st.markdown("---")
        if result == 1:
            st.error("🚨 **SPAM** — This looks like a spam message.")
        else:
            st.success("✅ **NOT SPAM** — This message looks legitimate.")

# --- Footer ---
st.markdown("---")
st.caption("Model: Naive Bayes + TF-IDF | Dataset: UCI SMS Spam Collection")

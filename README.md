# 📩 SMS Spam Detector

A machine learning web app that classifies SMS messages as **spam** or **not spam**.

Built as part of my AI/ML learning journey — Tarun, CSE-AI 2nd Year, GITS Udaipur.

---

## 🔍 What it does

Paste any SMS or email-style message and the model predicts whether it's spam or legitimate in real time.

---

## 🛠️ How it works

1. **Text Preprocessing** — lowercasing, tokenization, stopword removal, stemming (PorterStemmer)
2. **Vectorization** — TF-IDF with top 3000 features
3. **Classification** — Naive Bayes model trained on the UCI SMS Spam Collection dataset (5,572 messages)

---

## 📦 Tech Stack

- Python, NLTK, scikit-learn, Streamlit
- Dataset: [UCI SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)

---

## 🚀 Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 📁 Project Structure

```
├── app.py                  # Streamlit frontend
├── sms-spam-detection.ipynb  # Model training notebook
├── model.pkl               # Trained Naive Bayes model
├── vectorizer.pkl          # Fitted TF-IDF vectorizer
├── spam.csv                # Dataset
├── requirements.txt
└── setup.sh                # Heroku deployment config
```

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# Public SMS Spam Collection dataset: one "label<TAB>message" per line
URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"


@st.cache_resource  # train once, not on every click
def train():
    # 1. Get the data
    df = pd.read_csv(URL, sep="\t", names=["label", "message"])

    # 2. Keep 20% hidden for testing
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["label"], test_size=0.2, random_state=42,
        stratify=df["label"])

    # 3 and 4. Count the words, then learn which ones signal spam
    model = make_pipeline(CountVectorizer(), MultinomialNB())
    model.fit(X_train, y_train)

    # 5. Test on messages the model has never seen
    guesses = model.predict(X_test)
    scores = {
        "Accuracy": accuracy_score(y_test, guesses),
        "Precision": precision_score(y_test, guesses, pos_label="spam"),
        "Recall": recall_score(y_test, guesses, pos_label="spam"),
    }
    return model, scores


model, scores = train()

st.title("Spam Message Detector")
text = st.text_area("Paste a message")

if st.button("Check message"):
    if not text.strip():
        st.warning("Type or paste a message first.")
    else:
        chance = model.predict_proba([text])[0][list(model.classes_).index("spam")]
        if chance >= 0.5:
            st.error(f"Likely spam (model score: {chance:.0%})")
        else:
            st.success(f"Likely not spam (spam score: {chance:.0%})")

st.subheader("How well it did on unseen messages")
for column, (name, value) in zip(st.columns(3), scores.items()):
    column.metric(name, f"{value:.1%}")

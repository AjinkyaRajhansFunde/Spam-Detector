import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, train_test_split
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

    # 3. Two models to compare, each with settings to try
    candidates = {
        "Naive Bayes": (MultinomialNB(), "multinomialnb__alpha", [0.1, 0.5, 1.0]),
        "Logistic Regression": (LogisticRegression(max_iter=1000),
                                "logisticregression__C", [1, 10, 100]),
    }

    # 4. Tune each one using only the training data (5-fold cross-validation)
    results, searches = [], {}
    for name, (algorithm, setting, values) in candidates.items():
        search = GridSearchCV(
            make_pipeline(CountVectorizer(), algorithm), {setting: values},
            scoring=make_scorer(f1_score, pos_label="spam"), cv=5)
        search.fit(X_train, y_train)
        searches[name] = search

        # 5. Report results on messages the model has never seen
        guesses = search.predict(X_test)
        results.append({
            "Model": name,
            "Cross-validation F1": search.best_score_,
            "Accuracy": accuracy_score(y_test, guesses),
            "Precision": precision_score(y_test, guesses, pos_label="spam"),
            "Recall": recall_score(y_test, guesses, pos_label="spam"),
        })

    # Pick the winner by cross-validation, not by the test results
    best = max(searches, key=lambda n: searches[n].best_score_)
    return searches[best].best_estimator_, best, pd.DataFrame(results)


st.set_page_config(page_title="Spam Message Detector", page_icon="📩")
model, best_name, results = train()

st.title("📩 Spam Message Detector")
st.write("Paste an SMS to check whether it looks like spam.")

check_tab, model_tab = st.tabs(["Check a message", "How the model performs"])

EXAMPLES = {
    "Try a spam example": "WINNER! You have won a free prize. Call now to claim",
    "Try a normal example": "Are we still meeting at college tomorrow?",
}

with check_tab:
    for column, (label, example) in zip(st.columns(2), EXAMPLES.items()):
        if column.button(label, use_container_width=True):
            st.session_state["message"] = example

    text = st.text_area("Message", key="message", height=140)

    if st.button("Check message", type="primary", use_container_width=True):
        if not text.strip():
            st.warning("Type or paste a message first.")
        else:
            chance = model.predict_proba([text])[0][list(model.classes_).index("spam")]
            if chance >= 0.5:
                st.error("**Likely spam.** Don't click links or share details.")
            else:
                st.success("**Likely not spam.** Still check who sent it.")
            st.progress(float(chance), text=f"Spam score: {chance:.0%}")

with model_tab:
    st.write(f"The app uses **{best_name}**, chosen by cross-validation.")
    shown = results.copy()
    for name in shown.columns[1:]:
        shown[name] = shown[name].map("{:.1%}".format)
    st.dataframe(shown, hide_index=True, use_container_width=True)
    st.caption("Tested on messages the models did not train on. "
               "Trained on older English SMS, so newer scams may slip through.")

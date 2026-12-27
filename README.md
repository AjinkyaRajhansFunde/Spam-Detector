# Spam Message Detector

A web app that predicts whether an SMS message is spam.

**Built with:** Python, pandas, scikit-learn (CountVectorizer + Naive Bayes), Streamlit

**Data:** SMS Spam Collection (English SMS messages)

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Limitations
Trained on older English SMS, so it may miss newer scams or other languages.

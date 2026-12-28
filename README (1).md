# Spam Message Detector

A web app that predicts whether an SMS message is spam.

**Built with:** Python, pandas, scikit-learn (CountVectorizer, Naive Bayes, Logistic Regression), Streamlit

**Data:** SMS Spam Collection (English SMS messages)

## Results

| Model | Cross-validation F1 | Accuracy | Precision | Recall |
|---|---|---|---|---|
| Naive Bayes | 94.7% | 98.9% | 98.6% | 93.3% |
| Logistic Regression | 94.3% | 98.5% | 100.0% | 88.6% |

Settings were tuned with 5-fold cross-validation on the training data. The app uses the model with the best cross-validation F1.

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Limitations
Trained on older English SMS, so it may miss newer scams or other languages.

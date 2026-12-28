# 📩 Spam Message Detector

## 📌 Project Overview

Spam Message Detector is a machine-learning web application that classifies SMS messages as **Spam** or **Not Spam (Ham)** using Natural Language Processing (NLP).

The application uses **Multinomial Naive Bayes** with **CountVectorizer** to turn message text into numerical word-count features. Users can enter an SMS message in the Streamlit interface and receive a prediction with the model's spam probability score.

🔗 **Live Application:** https://yourname-spam-detector.streamlit.app/

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- CountVectorizer
- Multinomial Naive Bayes
- Streamlit

## ⚙️ How It Works

1. **Data loading:** The app loads the SMS Spam Collection dataset from a public TSV file.
2. **Train-test split:** The messages are split into 80% training data and 20% testing data. Stratification preserves the class distribution.
3. **Text vectorization:** CountVectorizer converts message text into word-count feature vectors.
4. **Model training:** A Scikit-learn pipeline trains a Multinomial Naive Bayes classifier.
5. **Model evaluation:** The app evaluates predictions on the held-out test set.
6. **Message prediction:** A user enters a message and the app predicts whether it is likely spam or not spam.

## 📊 Model Evaluation

The application displays the following metrics calculated on the held-out test set:

- **Accuracy:** Overall proportion of correct predictions.
- **Spam precision:** Of messages predicted as spam, the proportion that are actually spam.
- **Spam recall:** Of actual spam messages, the proportion detected by the model.

The train-test split uses `test_size=0.2`, `random_state=42`, and `stratify` to preserve label proportions. The actual metric values are calculated by the app at runtime and are therefore not hard-coded in this README.

## ✨ Application Features

- Classifies SMS messages as Spam or Ham.
- Accepts user-entered text through a Streamlit interface.
- Displays a spam probability score for each prediction.
- Shows accuracy, spam precision, and spam recall.
- Warns users when they submit an empty message.
- Caches model training with Streamlit's `st.cache_resource`.

## 📂 Project Structure

```text
Spam-Message-Detector/
├── app.py              # Streamlit interface, model training, and evaluation
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Move into the project directory

```bash
cd Spam-Message-Detector
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser.

## ⚠️ Limitations

- The model is trained on an English SMS dataset, so performance may be weaker on other languages.
- The dataset contains older SMS messages and may not represent newer spam or scam patterns.
- The project is designed for SMS-style messages; results may differ for emails or other kinds of text.
- The displayed spam score is the model's probability estimate, not a guarantee that a message is malicious or safe.

## 🔮 Future Improvements

- Add F1-score and a confusion matrix to provide a more complete evaluation.
- Compare Multinomial Naive Bayes with Logistic Regression and other suitable classifiers.
- Experiment with TF-IDF as an alternative text representation.
- Evaluate the model on newer and more diverse message datasets.
- Add automated tests for edge cases and unusual message formats.

## 🎯 Skills Demonstrated

- Python programming
- Data handling with Pandas
- Machine Learning classification
- Natural Language Processing fundamentals
- Text feature extraction with CountVectorizer
- Multinomial Naive Bayes
- Train-test splitting and model evaluation
- Streamlit application development

## 👨‍💻 Author

**[Your Name]**  
CSE (Artificial Intelligence and Machine Learning) Student

- GitHub: [Your GitHub Profile](YOUR_GITHUB_PROFILE_URL)

---

⭐ If you find this project interesting, explore the repository and try the live application!

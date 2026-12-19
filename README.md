# Twitter Sentiment Analysis

A machine learning web app that predicts whether a tweet/text is **positive** or **negative**, with a confidence percentage. Built with Python, TF-IDF, Logistic Regression, NLTK, and Streamlit.

## How it works

1. **Text cleaning** — lowercasing, removing punctuation and numbers, NLTK tokenization, and Porter stemming (`app.py` → `clean_text`).
2. **Feature extraction** — cleaned text is converted to numbers with a trained **TF-IDF vectorizer** (`TF_IDF_vectorizer.pkl`).
3. **Prediction** — a trained **Logistic Regression** model (`Log_model.pkl`) predicts the sentiment class and probability.
4. **UI** — a Streamlit app shows the result with a happy/sad indicator and confidence score.

## Tech stack

- Python
- scikit-learn (TF-IDF + Logistic Regression)
- NLTK (tokenization, Porter Stemmer)
- Pandas, NumPy
- Streamlit

## Project structure

```
app.py                      # Streamlit app
EDA_TF_IDF_analysis.ipynb   # EDA + TF-IDF model training notebook
EDA_WE_analysis.ipynb       # Word-embedding analysis notebook
Log_model.pkl               # Trained Logistic Regression model
TF_IDF_vectorizer.pkl       # Trained TF-IDF vectorizer
requirements.txt
icons/                      # UI images
```

## Run locally

```bash
git clone https://github.com/CodeSangam9/twitter-sentiment-analysis.git
cd twitter-sentiment-analysis
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
streamlit run app.py
```

Then type any text and click **Predict**.

## Dataset

The training dataset (`twitter_sentiment_data.csv`, ~173 MB) is not included in this repo because of GitHub's file-size limits. Place it in the project root to retrain the model using `EDA_TF_IDF_analysis.ipynb`.

## Known limitation

TF-IDF treats words independently, so it cannot understand context or negation well — for example, "not good" and "not bad" can be misread because the model focuses on "good"/"bad". A future improvement is to use word embeddings or a transformer-based model for context-aware sentiment.

## Author

**Sangmeshwar Bhure** — Associate Software Engineer (Generative AI)
[GitHub](https://github.com/CodeSangam9) · [LinkedIn](https://www.linkedin.com/in/sangmeshwar-bhure-36a698280)

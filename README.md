# InsightFlow AI – Social Media Intelligence Platform

An AI-powered Social Media Sentiment Analysis platform that uses Natural Language Processing (NLP) and Machine Learning to analyze text data and generate meaningful insights.

## Project Overview

InsightFlow AI analyzes social media text and classifies opinions into three sentiment categories:

- Positive
- Negative
- Neutral

The platform provides an interactive dashboard for sentiment analysis, bulk text processing, model performance evaluation, and analytical insights.

## Key Features

- **Single Text Analysis:** Predict sentiment for individual text inputs.
- **Bulk Sentiment Analysis:** Analyze multiple text records.
- **Model Performance:** Evaluate and compare machine learning models.
- **Error Analysis:** Understand model prediction errors.
- **Advanced Analytics:** Explore sentiment patterns through visualizations.
- **Prediction Insights:** Generate insights from prediction results.
- **Custom Dataset Analysis:** Upload and analyze custom datasets.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- NLP
- TF-IDF Vectorization
- Plotly
- Joblib

## Machine Learning Models

The project compares:

- Logistic Regression
- Naive Bayes
- Linear Support Vector Machine (SVM)

**Best Performing Model:** Linear SVM

**Accuracy:** 78.72%

## Dataset

English Twitter 3-Class Sentiment Dataset.

Sentiment labels:
- 0 – Negative
- 1 – Neutral
- 2 – Positive

## Live Application

[Open InsightFlow AI Dashboard](https://insightflow-ai-hk8kxjukaks4wixozgbsbg.streamlit.app/)

## Project Structure

```text
InsightFlow-AI/
│
├── app.py
├── sentiment_analysis.py
├── sentiment_model.pkl
├── tfidf_vectorizer.pkl
├── model_comparison.csv
├── requirements.txt
│
└── data/
    ├── train.csv
    ├── test.csv
    └── val.csv
```

## How to Run Locally

1. Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/InsightFlow-AI.git
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the application:

```bash
streamlit run app.py
```

## Project Objective

To transform social media text into actionable insights using machine learning and interactive data visualization.

---

**Developed as an AI & Data Science project.**

## Dashboard Preview

![InsightFlow AI Dashboard](screenshots/home.png)

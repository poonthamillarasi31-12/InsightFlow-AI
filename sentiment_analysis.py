
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("InsightFlow AI project started!")

# 1. LOAD DATASET
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")
val_df = pd.read_csv("data/val.csv")

print("\nTraining Dataset Shape:", train_df.shape)
print("\nMissing Values:")
print(train_df.isnull().sum())

print("\nDuplicate Records:", train_df.duplicated().sum())

print("\nSentiment Distribution:")
print(train_df["label"].value_counts())

# 2. DATA CLEANING
train_df = train_df.drop_duplicates()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

train_df["clean_text"] = train_df["text"].apply(clean_text)
test_df["clean_text"] = test_df["text"].apply(clean_text)

print("\nText cleaning completed!")

# 3. TF-IDF
tfidf = TfidfVectorizer(max_features=10000)

X_train = tfidf.fit_transform(train_df["clean_text"])
X_test = tfidf.transform(test_df["clean_text"])

y_train = train_df["label"]
y_test = test_df["label"]

print("\nTF-IDF conversion completed!")
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# 4. TRAIN MODELS
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(max_iter=2000)
}

results = []
trained_models = {}

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    trained_models[name] = model

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions) * 100,
        "Precision": precision_score(
            y_test, predictions,
            average="weighted", zero_division=0
        ) * 100,
        "Recall": recall_score(
            y_test, predictions,
            average="weighted", zero_division=0
        ) * 100,
        "F1 Score": f1_score(
            y_test, predictions,
            average="weighted", zero_division=0
        ) * 100
    })

# 5. MODEL COMPARISON
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.round(2).to_string(index=False))

# Save comparison results for Streamlit
results_df.to_csv("model_comparison.csv", index=False)

print("\nModel comparison saved successfully!")

# 6. BEST MODEL
best_model_name = results_df.loc[
    results_df["F1 Score"].idxmax(), "Model"
]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)

# 7. CONFUSION MATRIX
best_predictions = best_model.predict(X_test)

cm = confusion_matrix(y_test, best_predictions)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Neutral", "Positive"],
    yticklabels=["Negative", "Neutral", "Positive"]
)

plt.title("Confusion Matrix - " + best_model_name)
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.show()

# 8. CLASSIFICATION REPORT
print("\nClassification Report:")

print(
    classification_report(
        y_test,
        best_predictions,
        target_names=["Negative", "Neutral", "Positive"]
    )
)

# 9. CUSTOM PREDICTIONS
labels = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

def predict_sentiment(text):

    cleaned = clean_text(text)
    vector = tfidf.transform([cleaned])
    prediction = best_model.predict(vector)[0]

    return labels[int(prediction)]

comments = [
    "This product is amazing",
    "Very bad experience",
    "The product is okay"
]

print("\nCUSTOM PREDICTIONS:")

for comment in comments:
    print(comment, ":", predict_sentiment(comment))

# 10. SAVE MODEL
joblib.dump(best_model, "sentiment_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("\nModel saved successfully!")
print("TF-IDF vectorizer saved successfully!")
print("\nINSIGHTFLOW AI PROJECT COMPLETED!")

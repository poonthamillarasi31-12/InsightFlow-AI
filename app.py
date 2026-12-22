
import streamlit as st
import joblib
import re
import numpy as np
import pandas as pd
import plotly.express as px

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.feature_extraction.text import CountVectorizer

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="InsightFlow AI",
    page_icon="📊",
    layout="wide"
)

# ==================================================
# 2. LOAD MODEL
# ==================================================

@st.cache_resource
def load_model():
    model = joblib.load("sentiment_model.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")
    return model, tfidf


model, tfidf = load_model()

labels = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

category_order = ["Negative", "Neutral", "Positive"]

# ==================================================
# 3. TEXT CLEANING
# ==================================================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ==================================================
# 4. PREDICTION FUNCTION
# ==================================================

def predict_text(text):

    cleaned = clean_text(text)
    vector = tfidf.transform([cleaned])

    prediction = int(model.predict(vector)[0])

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(vector)[0]

    else:
        scores = np.asarray(
            model.decision_function(vector)
        ).reshape(-1)

        exp_scores = np.exp(scores - np.max(scores))
        probabilities = exp_scores / np.sum(exp_scores)

    confidence = float(np.max(probabilities) * 100)

    return labels[prediction], confidence


def predict_dataframe(df):

    result = df.copy()

    result["clean_text"] = (
        result["text"].apply(clean_text)
    )

    vectors = tfidf.transform(result["clean_text"])

    predictions = model.predict(vectors)

    result["Category"] = [
        labels[int(value)] for value in predictions
    ]

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(vectors)

        result["Confidence"] = (
            np.max(probabilities, axis=1) * 100
        )

    else:

        scores = np.asarray(
            model.decision_function(vectors)
        )

        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])

        exp_scores = np.exp(
            scores - np.max(scores, axis=1, keepdims=True)
        )

        probabilities = (
            exp_scores /
            np.sum(exp_scores, axis=1, keepdims=True)
        )

        result["Confidence"] = (
            np.max(probabilities, axis=1) * 100
        )

    return result


# ==================================================
# 5. WORD FREQUENCY
# ==================================================

def get_common_words(texts, top_n=15):

    cleaned_texts = [
        clean_text(text)
        for text in texts
        if str(text).strip()
    ]

    stop_words = [
        "the", "is", "am", "are", "was", "were",
        "a", "an", "and", "or", "but", "to", "of",
        "in", "on", "for", "with", "this", "that",
        "it", "its", "i", "you", "he", "she", "they",
        "we", "my", "your", "our", "their", "me",
        "be", "been", "being", "have", "has", "had",
        "do", "does", "did", "so", "very", "just",
        "not", "at", "by", "from", "as", "if",
        "will", "would", "can", "could", "all",
        "one", "up", "out", "about", "than"
    ]

    if not cleaned_texts:
        return pd.DataFrame(
            columns=["Word", "Frequency"]
        )

    try:

        vectorizer = CountVectorizer(
            stop_words=stop_words,
            max_features=top_n
        )

        matrix = vectorizer.fit_transform(cleaned_texts)

        frequencies = np.asarray(
            matrix.sum(axis=0)
        ).flatten()

        result = pd.DataFrame({
            "Word": vectorizer.get_feature_names_out(),
            "Frequency": frequencies
        })

        return result.sort_values(
            "Frequency",
            ascending=False
        )

    except ValueError:

        return pd.DataFrame(
            columns=["Word", "Frequency"]
        )


# ==================================================
# 6. INSIGHT GENERATOR
# ==================================================

def generate_insights(df):

    total = len(df)

    counts = df["Category"].value_counts()

    positive = int(counts.get("Positive", 0))
    negative = int(counts.get("Negative", 0))
    neutral = int(counts.get("Neutral", 0))

    positive_pct = positive / total * 100
    negative_pct = negative / total * 100
    neutral_pct = neutral / total * 100

    insights = []

    if positive_pct > 50:
        insights.append(
            "Positive sentiment dominates the dataset. "
            "Overall feedback appears favourable."
        )

    elif negative_pct > 50:
        insights.append(
            "Negative sentiment dominates the dataset. "
            "Review the common complaints and feedback."
        )

    elif neutral_pct > 50:
        insights.append(
            "Neutral sentiment dominates the dataset. "
            "Many comments appear informational or undecided."
        )

    else:
        insights.append(
            "Sentiment is distributed across multiple categories."
        )

    if negative > positive:
        insights.append(
            "Negative comments exceed positive comments. "
            "Investigate frequently mentioned concerns."
        )

    elif positive > negative:
        insights.append(
            "Positive comments exceed negative comments. "
            "Identify the themes behind favourable feedback."
        )

    else:
        insights.append(
            "Positive and negative comment counts are equal."
        )

    return insights


# ==================================================
# 7. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("📊 InsightFlow AI")

st.sidebar.caption(
    "Social Media Intelligence Platform"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Single Analysis",
        "Bulk Analysis",
        "Model Performance",
        "Error Analysis",
        "Advanced Analytics",
        "Prediction Insights",
        "Custom Dataset Analysis"
    ]
)

# ==================================================
# 8. HOME
# ==================================================

if page == "Home":

    st.title("📊 InsightFlow AI")

    st.subheader(
        "Social Media Intelligence Platform"
    )

    st.write(
        "Analyze social media comments using "
        "Natural Language Processing and Machine Learning."
    )

    st.divider()

    st.subheader("About the Project")

    st.write(
        "InsightFlow AI classifies text into "
        "Negative, Neutral and Positive sentiment categories."
    )

    col1, col2, col3 = st.columns(3)

    col1.info("Machine Learning")
    col2.info("Natural Language Processing")
    col3.info("Interactive Analytics")

    st.divider()

    st.subheader("Key Features")

    st.write("""
    - Single text analysis
    - Bulk CSV analysis
    - Model comparison
    - Error analysis
    - Advanced analytics
    - Sentiment insights
    - Keyword analysis
    - Confidence analysis
    - Custom dataset analysis
    - Downloadable reports
    - Business recommendations
    """)

    st.subheader("Technology Stack")

    st.write(
        "Python | Pandas | NumPy | Scikit-learn | "
        "TF-IDF | Streamlit | Plotly"
    )

    st.success("InsightFlow AI is ready!")

# ==================================================
# 9. SINGLE ANALYSIS
# ==================================================

elif page == "Single Analysis":

    st.title("Single Text Analysis")

    user_text = st.text_area(
        "Enter your comment",
        height=150,
        placeholder="Example: This product is amazing!"
    )

    if st.button("Analyze Now"):

        if user_text.strip():

            prediction, confidence = predict_text(user_text)

            st.divider()

            st.subheader("Prediction Result")

            if prediction == "Positive":
                st.success("Category: Positive")

            elif prediction == "Negative":
                st.error("Category: Negative")

            else:
                st.info("Category: Neutral")

            st.metric(
                "Confidence Indicator",
                f"{confidence:.2f}%"
            )

            st.caption(
                "For Linear SVM, this is an approximate "
                "score-based indicator, not a calibrated probability."
            )

        else:
            st.warning("Please enter some text.")

# ==================================================
# 10. BULK ANALYSIS
# ==================================================

elif page == "Bulk Analysis":

    st.title("Bulk Text Analysis")

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"],
        key="bulk_upload"
    )

    if uploaded_file:

        try:

            df = pd.read_csv(uploaded_file)

            st.dataframe(
                df.head(),
                use_container_width=True
            )

            if "text" not in df.columns:

                st.error(
                    "CSV must contain a text column."
                )

            elif st.button("Analyze All Comments"):

                result_df = predict_dataframe(df)

                st.session_state["bulk_result"] = result_df

            if "bulk_result" in st.session_state:

                result_df = st.session_state["bulk_result"]

                st.success("Analysis completed!")

                counts = (
                    result_df["Category"]
                    .value_counts()
                )

                total = len(result_df)

                col1, col2, col3, col4 = st.columns(4)

                col1.metric("Total", total)
                col2.metric(
                    "Positive",
                    int(counts.get("Positive", 0))
                )
                col3.metric(
                    "Negative",
                    int(counts.get("Negative", 0))
                )
                col4.metric(
                    "Neutral",
                    int(counts.get("Neutral", 0))
                )

                st.subheader("Results")

                st.dataframe(
                    result_df.drop(
                        columns=["clean_text"],
                        errors="ignore"
                    ),
                    use_container_width=True
                )

                counts_df = (
                    result_df["Category"]
                    .value_counts()
                    .rename_axis("Category")
                    .reset_index(name="Count")
                )

                st.plotly_chart(
                    px.bar(
                        counts_df,
                        x="Category",
                        y="Count",
                        color="Category",
                        text="Count",
                        title="Sentiment Distribution"
                    ),
                    use_container_width=True
                )

                st.plotly_chart(
                    px.pie(
                        counts_df,
                        names="Category",
                        values="Count",
                        hole=0.4,
                        title="Sentiment Percentage"
                    ),
                    use_container_width=True
                )

                csv = (
                    result_df.drop(
                        columns=["clean_text"],
                        errors="ignore"
                    )
                    .to_csv(index=False)
                    .encode("utf-8")
                )

                st.download_button(
                    "Download Analysis Results",
                    csv,
                    "insightflow_results.csv",
                    "text/csv"
                )

        except Exception as error:
            st.error(f"Unable to process CSV: {error}")

# ==================================================
# 11. MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.title("Model Performance Dashboard")

    try:

        results_df = pd.read_csv(
            "model_comparison.csv"
        )

        st.dataframe(
            results_df.round(2),
            use_container_width=True
        )

        best_model = results_df.loc[
            results_df["F1 Score"].idxmax(),
            "Model"
        ]

        st.success(
            f"Best model by weighted F1-score: {best_model}"
        )

        metric = st.selectbox(
            "Select Metric",
            [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score"
            ]
        )

        fig = px.bar(
            results_df,
            x="Model",
            y=metric,
            color="Model",
            text=metric,
            title=f"{metric} Comparison",
            range_y=[0, 100]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        melted = results_df.melt(
            id_vars="Model",
            value_vars=[
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score"
            ],
            var_name="Metric",
            value_name="Score"
        )

        st.plotly_chart(
            px.bar(
                melted,
                x="Model",
                y="Score",
                color="Metric",
                barmode="group",
                title="Complete Model Comparison"
            ),
            use_container_width=True
        )

    except FileNotFoundError:

        st.error(
            "model_comparison.csv not found."
        )

# ==================================================
# 12. ERROR ANALYSIS
# ==================================================

elif page == "Error Analysis":

    st.title("Error Analysis")

    try:

        df = pd.read_csv("data/test.csv")

        if not {"text", "label"}.issubset(df.columns):

            st.error(
                "Test data must contain text and label."
            )

        else:

            df["label"] = pd.to_numeric(
                df["label"],
                errors="coerce"
            )

            df = df.dropna(
                subset=["text", "label"]
            )

            df["label"] = df["label"].astype(int)

            df = df[
                df["label"].isin(labels.keys())
            ].copy()

            actual = df["label"].to_numpy()

            vectors = tfidf.transform(
                df["text"].apply(clean_text)
            )

            predicted = model.predict(vectors)

            df["Actual Category"] = [
                labels[int(x)] for x in actual
            ]

            df["Predicted Category"] = [
                labels[int(x)] for x in predicted
            ]

            df["Status"] = np.where(
                actual == predicted,
                "Correct",
                "Incorrect"
            )

            accuracy = accuracy_score(
                actual,
                predicted
            ) * 100

            incorrect = df[
                df["Status"] == "Incorrect"
            ]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Accuracy",
                f"{accuracy:.2f}%"
            )

            col2.metric(
                "Correct",
                int((df["Status"] == "Correct").sum())
            )

            col3.metric(
                "Incorrect",
                len(incorrect)
            )

            st.subheader("Misclassified Comments")

            st.dataframe(
                incorrect[
                    [
                        "text",
                        "Actual Category",
                        "Predicted Category"
                    ]
                ],
                use_container_width=True
            )

            st.download_button(
                "Download Errors",
                incorrect.to_csv(index=False).encode("utf-8"),
                "insightflow_errors.csv",
                "text/csv"
            )

            matrix = confusion_matrix(
                df["Actual Category"],
                df["Predicted Category"],
                labels=category_order
            )

            matrix_df = pd.DataFrame(
                matrix,
                index=category_order,
                columns=category_order
            )

            st.subheader("Confusion Matrix")

            st.plotly_chart(
                px.imshow(
                    matrix_df,
                    text_auto=True,
                    aspect="auto",
                    title="Confusion Matrix"
                ),
                use_container_width=True
            )

            st.subheader("Classification Report")

            report = classification_report(
                actual,
                predicted,
                labels=[0, 1, 2],
                target_names=category_order,
                output_dict=True,
                zero_division=0
            )

            st.dataframe(
                pd.DataFrame(report).transpose().round(3),
                use_container_width=True
            )

    except FileNotFoundError:

        st.error("data/test.csv not found.")

# ==================================================
# 13. ADVANCED ANALYTICS
# ==================================================

elif page == "Advanced Analytics":

    st.title("Advanced Analytics Dashboard")

    try:

        df = pd.read_csv("data/test.csv")

        df = df[["text", "label"]].copy()

        df["label"] = pd.to_numeric(
            df["label"],
            errors="coerce"
        )

        df = df.dropna(
            subset=["text", "label"]
        )

        df["label"] = df["label"].astype(int)

        df = df[
            df["label"].isin(labels.keys())
        ].copy()

        df["Category"] = df["label"].map(labels)

        if df.empty:

            st.warning("No valid data available.")

        else:

            st.subheader("Sentiment Overview")

            counts = (
                df["Category"]
                .value_counts()
                .reindex(category_order, fill_value=0)
            )

            col1, col2, col3 = st.columns(3)

            col1.metric("Positive", int(counts["Positive"]))
            col2.metric("Negative", int(counts["Negative"]))
            col3.metric("Neutral", int(counts["Neutral"]))

            sentiment_df = counts.rename_axis(
                "Category"
            ).reset_index(name="Count")

            st.plotly_chart(
                px.pie(
                    sentiment_df,
                    names="Category",
                    values="Count",
                    hole=0.45
                ),
                use_container_width=True
            )

            st.subheader("Sentiment Percentages")

            sentiment_df["Percentage"] = (
                sentiment_df["Count"] / len(df) * 100
            )

            st.dataframe(
                sentiment_df.round(2),
                use_container_width=True
            )

            st.divider()

            st.subheader("Keyword Analysis")

            selected = st.selectbox(
                "Choose Category",
                ["All"] + category_order
            )

            if selected == "All":
                texts = df["text"].tolist()
            else:
                texts = df.loc[
                    df["Category"] == selected,
                    "text"
                ].tolist()

            words = get_common_words(texts)

            if not words.empty:

                st.plotly_chart(
                    px.bar(
                        words,
                        x="Word",
                        y="Frequency",
                        text="Frequency",
                        title=f"Top Keywords: {selected}"
                    ),
                    use_container_width=True
                )

                st.dataframe(
                    words,
                    use_container_width=True
                )

            st.divider()

            st.subheader("Sentiment-wise Keyword Comparison")

            comparison = []

            for category in category_order:

                category_texts = df.loc[
                    df["Category"] == category,
                    "text"
                ].tolist()

                category_words = get_common_words(
                    category_texts,
                    10
                )

                if not category_words.empty:

                    category_words["Category"] = category

                    comparison.append(category_words)

            if comparison:

                comparison_df = pd.concat(
                    comparison,
                    ignore_index=True
                )

                st.plotly_chart(
                    px.bar(
                        comparison_df,
                        x="Word",
                        y="Frequency",
                        color="Category",
                        barmode="group"
                    ),
                    use_container_width=True
                )

            st.info(
                "Analytics are based on actual labels in data/test.csv."
            )

    except FileNotFoundError:

        st.error("Test dataset not found.")

# ==================================================
# 14. PREDICTION INSIGHTS
# ==================================================

elif page == "Prediction Insights":

    st.title("Prediction Insights")

    st.write(
        "Explore insights from model predictions "
        "using an uploaded dataset."
    )

    uploaded = st.file_uploader(
        "Upload CSV with text column",
        type=["csv"],
        key="insights_upload"
    )

    if uploaded:

        try:

            df = pd.read_csv(uploaded)

            if "text" not in df.columns:

                st.error("A text column is required.")

            else:

                result = predict_dataframe(df)

                counts = (
                    result["Category"]
                    .value_counts()
                    .reindex(category_order, fill_value=0)
                )

                st.subheader("Prediction Summary")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Positive",
                    int(counts["Positive"])
                )

                col2.metric(
                    "Negative",
                    int(counts["Negative"])
                )

                col3.metric(
                    "Neutral",
                    int(counts["Neutral"])
                )

                st.subheader("Generated Insights")

                for insight in generate_insights(result):
                    st.info(insight)

                st.subheader("Confidence Analysis")

                st.metric(
                    "Average Confidence Indicator",
                    f"{result['Confidence'].mean():.2f}%"
                )

                st.plotly_chart(
                    px.histogram(
                        result,
                        x="Confidence",
                        nbins=20,
                        title="Prediction Confidence Distribution"
                    ),
                    use_container_width=True
                )

                st.subheader("Feedback Keywords")

                for category in category_order:

                    st.write(f"**{category}**")

                    category_texts = result.loc[
                        result["Category"] == category,
                        "text"
                    ].tolist()

                    words = get_common_words(
                        category_texts,
                        10
                    )

                    if not words.empty:
                        st.write(
                            ", ".join(words["Word"].tolist())
                        )
                    else:
                        st.write("No keywords found.")

                st.subheader("Business Recommendations")

                if counts["Negative"] > counts["Positive"]:

                    st.warning(
                        "Review negative feedback and investigate "
                        "frequently mentioned issues."
                    )

                elif counts["Positive"] > counts["Negative"]:

                    st.success(
                        "Identify positive feedback themes "
                        "and maintain those strengths."
                    )

                else:

                    st.info(
                        "Monitor customer feedback to understand "
                        "changing sentiment."
                    )

                st.dataframe(
                    result.drop(
                        columns=["clean_text"],
                        errors="ignore"
                    ),
                    use_container_width=True
                )

                st.download_button(
                    "Download Prediction Report",
                    result.drop(
                        columns=["clean_text"],
                        errors="ignore"
                    ).to_csv(index=False).encode("utf-8"),
                    "insightflow_prediction_report.csv",
                    "text/csv"
                )

                # Optional date-based trend analysis

                date_columns = [
                    col for col in result.columns
                    if "date" in col.lower()
                    or "time" in col.lower()
                ]

                if date_columns:

                    date_column = st.selectbox(
                        "Select Date Column",
                        date_columns
                    )

                    trend_df = result.copy()

                    trend_df[date_column] = pd.to_datetime(
                        trend_df[date_column],
                        errors="coerce"
                    )

                    trend_df = trend_df.dropna(
                        subset=[date_column]
                    )

                    if not trend_df.empty:

                        trend = (
                            trend_df.groupby(
                                [
                                    trend_df[date_column].dt.date,
                                    "Category"
                                ]
                            )
                            .size()
                            .reset_index(name="Count")
                        )

                        trend.columns = [
                            "Date",
                            "Category",
                            "Count"
                        ]

                        st.subheader("Sentiment Trend Analysis")

                        st.plotly_chart(
                            px.line(
                                trend,
                                x="Date",
                                y="Count",
                                color="Category",
                                markers=True
                            ),
                            use_container_width=True
                        )

                    else:

                        st.info(
                            "No valid dates found in the selected column."
                        )

                else:

                    st.info(
                        "Date-based trend analysis becomes available "
                        "when your uploaded CSV contains a date or time column."
                    )

        except Exception as error:

            st.error(f"Analysis error: {error}")

# ==================================================
# 15. CUSTOM DATASET ANALYSIS
# ==================================================

elif page == "Custom Dataset Analysis":

    st.title("Custom Dataset Analysis")

    st.write(
        "Upload your own social media or customer feedback CSV."
    )

    uploaded = st.file_uploader(
        "Upload your dataset",
        type=["csv"],
        key="custom_upload"
    )

    if uploaded:

        try:

            df = pd.read_csv(uploaded)

            st.subheader("Dataset Preview")

            st.dataframe(
                df.head(),
                use_container_width=True
            )

            st.write("Rows:", len(df))
            st.write("Columns:", len(df.columns))

            text_column = st.selectbox(
                "Choose the text column",
                df.columns.tolist()
            )

            if st.button("Analyze Custom Dataset"):

                custom_df = df.rename(
                    columns={
                        text_column: "text"
                    }
                )

                result = predict_dataframe(custom_df)

                st.session_state["custom_result"] = result

            if "custom_result" in st.session_state:

                result = st.session_state["custom_result"]

                st.success("Custom dataset analysis completed!")

                counts = (
                    result["Category"]
                    .value_counts()
                    .reindex(category_order, fill_value=0)
                )

                col1, col2, col3 = st.columns(3)

                col1.metric("Negative", int(counts["Negative"]))
                col2.metric("Neutral", int(counts["Neutral"]))
                col3.metric("Positive", int(counts["Positive"]))

                st.plotly_chart(
                    px.bar(
                        counts.reset_index(),
                        x="Category",
                        y="count",
                        color="Category",
                        title="Custom Dataset Sentiment Distribution"
                    ),
                    use_container_width=True
                )

                st.subheader("Custom Dataset Results")

                st.dataframe(
                    result.drop(
                        columns=["clean_text"],
                        errors="ignore"
                    ),
                    use_container_width=True
                )

                st.download_button(
                    "Download Custom Analysis",
                    result.drop(
                        columns=["clean_text"],
                        errors="ignore"
                    ).to_csv(index=False).encode("utf-8"),
                    "custom_dataset_analysis.csv",
                    "text/csv"
                )

        except Exception as error:

            st.error(f"Unable to analyze dataset: {error}")

# ==================================================
# END OF APPLICATION
# ==================================================

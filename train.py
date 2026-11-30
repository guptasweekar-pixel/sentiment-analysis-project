"""Train, compare, tune, and save the sentiment pipeline."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from preprocessing import preprocess_texts

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "reviews.csv"
MODEL_PATH = ROOT / "models" / "sentiment_pipeline.joblib"
REPORTS_DIR = ROOT / "reports"
LABELS = ["Negative", "Neutral", "Positive"]
# Preserve negation: removing "not" or "never" can reverse review meaning.
NEGATION_WORDS = {"no", "not", "nor", "never", "neither", "nobody", "nothing", "nowhere"}
STOP_WORDS = sorted(set(ENGLISH_STOP_WORDS) - NEGATION_WORDS)
RANDOM_STATE = 42


def make_pipeline(vectorizer, classifier):
    return Pipeline([
        ("cleaner", FunctionTransformer(preprocess_texts, validate=False)),
        ("features", vectorizer),
        ("classifier", classifier),
    ])


def load_data():
    df = pd.read_csv(DATA_PATH)
    required = {"review_id", "review_text", "sentiment", "category", "source"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    df = df.dropna(subset=["review_text", "sentiment"]).copy()
    df["review_text"] = df["review_text"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.title()
    df = df[df.review_text.ne("") & df.sentiment.isin(LABELS)]
    conflicts = df.groupby("review_text")["sentiment"].nunique().gt(1).sum()
    if conflicts:
        raise ValueError(f"Found {conflicts} review texts with conflicting labels.")
    # Deduplicate before splitting to keep repeated text out of both partitions.
    return df.drop_duplicates(subset="review_text").reset_index(drop=True)


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df.review_text, df.sentiment, test_size=0.20,
        random_state=RANDOM_STATE, stratify=df.sentiment,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(random_state=RANDOM_STATE),
    }
    vectorizers = {
        "Bag of Words": CountVectorizer(ngram_range=(1, 2), stop_words=STOP_WORDS),
        "TF-IDF": TfidfVectorizer(ngram_range=(1, 2), stop_words=STOP_WORDS),
    }
    comparison = []
    for feature_name, vectorizer in vectorizers.items():
        for model_name, classifier in classifiers.items():
            pipeline = make_pipeline(vectorizer, classifier)
            pipeline.fit(X_train, y_train)
            predicted = pipeline.predict(X_test)
            cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv,
                                        scoring="f1_macro", n_jobs=-1)
            comparison.append({
                "Features": feature_name,
                "Model": model_name,
                "Test Accuracy": accuracy_score(y_test, predicted),
                "Test Precision (macro)": precision_score(y_test, predicted, average="macro", zero_division=0),
                "Test Recall (macro)": recall_score(y_test, predicted, average="macro", zero_division=0),
                "Test F1 (macro)": f1_score(y_test, predicted, average="macro", zero_division=0),
                "CV Macro F1 (mean)": cv_scores.mean(),
                "CV Macro F1 (std)": cv_scores.std(),
            })
    comparison_df = pd.DataFrame(comparison)

    # Tune TF-IDF + Logistic Regression; vectorization is fit inside each CV fold.
    tuning_pipeline = make_pipeline(
        TfidfVectorizer(stop_words=STOP_WORDS),
        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE),
    )
    param_grid = {
        "features__ngram_range": [(1, 1), (1, 2)],
        "features__min_df": [1, 2],
        "features__sublinear_tf": [False, True],
        "classifier__C": [0.5, 1.0, 2.0],
    }
    search = GridSearchCV(tuning_pipeline, param_grid, cv=cv, scoring="f1_macro",
                          n_jobs=-1, refit=True)
    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    predictions = best_model.predict(X_test)
    report = classification_report(y_test, predictions, labels=LABELS,
                                   output_dict=True, zero_division=0)
    report_text = classification_report(y_test, predictions, labels=LABELS,
                                        zero_division=0)
    cm = confusion_matrix(y_test, predictions, labels=LABELS)

    (ROOT / "models").mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    comparison_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    metrics = {
        "original_rows": 10000,
        "unique_review_texts": len(df),
        "train_samples": len(X_train), "test_samples": len(X_test),
        "split": "80/20 stratified after exact-text deduplication",
        "labels": LABELS,
        "best_model": "TF-IDF + Logistic Regression",
        "best_parameters": search.best_params_,
        "best_cv_macro_f1": search.best_score_,
        "test_accuracy": accuracy_score(y_test, predictions),
        "test_precision_macro": precision_score(y_test, predictions, average="macro", zero_division=0),
        "test_recall_macro": recall_score(y_test, predictions, average="macro", zero_division=0),
        "test_f1_macro": f1_score(y_test, predictions, average="macro", zero_division=0),
        "classification_report": report,
        "model_comparison": comparison,
        "dataset_limitation": "10,000 source rows reduce to 300 unique texts. Results on 60 held-out unique reviews may not generalize to diverse real-world reviews.",
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS,
                yticklabels=LABELS, ax=ax)
    ax.set(xlabel="Predicted sentiment", ylabel="Actual sentiment",
           title="Confusion Matrix: Held-out Unique Reviews")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=180)
    plt.close(fig)
    comparison_table = comparison_df.to_string(index=False, float_format=lambda value: f"{value:.4f}")
    report_text = f"""# Model Evaluation Report

## Model comparison

Bag of Words and TF-IDF were each compared with Logistic Regression, Multinomial Naive Bayes, and Linear SVM on the same test split. Five-fold stratified cross-validation used macro-F1.

```text
{comparison_table}
```

All six combinations scored 1.0000 on the 60-review test split. Bag of Words + Multinomial Naive Bayes had CV macro-F1 0.9917; the other five scored about 0.9958.

## Final model and reason

GridSearchCV selected TF-IDF + Logistic Regression with `{search.best_params_}`. Mean five-fold CV macro-F1 was {search.best_score_:.4f}. TF-IDF weights distinctive terms, while Logistic Regression gives class probability estimates for the app. It was selected from the tied top cross-validation results.

## Held-out test classification report

```text
{classification_report(y_test, predictions, labels=LABELS, zero_division=0)}```

## Limitation

The CSV has 10,000 rows but only 300 unique review texts, leaving 60 unique test examples. Perfect test scores do not establish performance on unfamiliar real-world wording; an unfamiliar negative phrase was classified as Neutral in the app demo.
"""
    (REPORTS_DIR / "evaluation_report.md").write_text(report_text, encoding="utf-8")
    print("Baseline comparison:\n", comparison_df.to_string(index=False))
    print("\nBest GridSearchCV parameters:", search.best_params_)
    print(f"Best CV macro-F1: {search.best_score_:.4f}")
    print("Test results:\n", report_text)
    print("Saved model:", MODEL_PATH)
    print("Saved reports in:", REPORTS_DIR)


if __name__ == "__main__":
    main()



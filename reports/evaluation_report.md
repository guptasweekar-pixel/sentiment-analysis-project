# Model Evaluation Report

## Model comparison

Bag of Words and TF-IDF were each compared with Logistic Regression, Multinomial Naive Bayes, and Linear SVM on the same test split. Five-fold stratified CV used macro-F1.

```text
    Features                   Model  Test Accuracy  Test Precision (macro)  Test Recall (macro)  Test F1 (macro)  CV Macro F1 (mean)  CV Macro F1 (std)
Bag of Words     Logistic Regression         1.0000                  1.0000               1.0000           1.0000              0.9958             0.0083
Bag of Words              Linear SVM         1.0000                  1.0000               1.0000           1.0000              0.9958             0.0083
      TF-IDF Multinomial Naive Bayes         1.0000                  1.0000               1.0000           1.0000              0.9958             0.0083
      TF-IDF     Logistic Regression         1.0000                  1.0000               1.0000           1.0000              0.9958             0.0083
      TF-IDF              Linear SVM         1.0000                  1.0000               1.0000           1.0000              0.9958             0.0083
Bag of Words Multinomial Naive Bayes         1.0000                  1.0000               1.0000           1.0000              0.9917             0.0167
```

## Final model

GridSearchCV selected TF-IDF + Logistic Regression. Best parameters: `{'classifier__C': 1.0, 'features__min_df': 1, 'features__ngram_range': (1, 2), 'features__sublinear_tf': False}`. Mean CV macro-F1: 0.9958. TF-IDF weights distinctive terms, and Logistic Regression provides class probability estimates for the app.

## Held-out test classification report

```text
              precision    recall  f1-score   support

    Negative       1.00      1.00      1.00        20
     Neutral       1.00      1.00      1.00        20
    Positive       1.00      1.00      1.00        20

    accuracy                           1.00        60
   macro avg       1.00      1.00      1.00        60
weighted avg       1.00      1.00      1.00        60
```

## Limitation

The 10,000-row CSV has only 300 unique reviews, leaving 60 unique test examples. Perfect test scores do not establish performance on unfamiliar real-world wording; an unfamiliar negative phrase was classified as Neutral in the app demo.

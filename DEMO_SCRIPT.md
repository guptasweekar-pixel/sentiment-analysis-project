# Short Project Demo Script

Target length: about two minutes.

1. **Problem and labels:** “This app reads a customer review and predicts Positive, Negative, or Neutral sentiment.”
2. **Dataset:** Show the notebook data check. “The CSV has 10,000 rows, but only 300 unique review texts. I removed identical texts before splitting to avoid duplicate overlap between train and test.”
3. **Preprocessing:** Show the cleaned example. “I lowercase and clean the text. The vectorizer tokenizes words and removes common stop words, but keeps `not` because it changes sentiment.”
4. **Features and models:** Show `model_comparison.csv`. “I compared Bag of Words and TF-IDF with Logistic Regression, Naive Bayes, and Linear SVM.”
5. **Validation and evaluation:** Show GridSearchCV, the classification report, and confusion matrix. “I used a stratified 80/20 split and five-fold cross-validation. GridSearchCV selected TF-IDF with Logistic Regression.”
6. **Live app:** Show both analysis modes: single review and side-by-side comparison. Use the sample dropdown, live word count, probability chart/table, and Clear button. Explain that probabilities are model estimates, not guarantees.
7. **Limitation:** “The test scores are perfect on 60 unique reviews, but the dataset is small and repetitive. A negative review with unfamiliar wording was misclassified as Neutral, so the score does not establish real-world accuracy.”

The app comparison screenshot is saved at `Screenshots/streamlit_app.png` and included in the README.

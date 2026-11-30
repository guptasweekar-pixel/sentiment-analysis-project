# AI-Powered Customer Review Sentiment Analysis

This project classifies a customer review as Positive, Negative, or Neutral using classical NLP and machine learning.

## Project files

- `data/reviews.csv`: original 10,000-row project dataset. The file is unchanged.
- `sentiment_analysis_updated.ipynb`: notebook with data checks, EDA, preprocessing, model comparison, evaluation, tuning, and model saving.
- `preprocessing.py`: text cleaning shared by training, notebook, and app.
- `train.py`: repeatable model comparison, cross-validation, tuning, evaluation, and serialization.
- `models/sentiment_pipeline.joblib`: saved end-to-end pipeline loaded by the app.
- `app.py`: Streamlit review analyzer.
- `reports/`: model comparison, metrics, written evaluation, and confusion matrix.
- `START_HERE.md`: beginner setup and run guide.
- `DEMO_SCRIPT.md`: short presentation walkthrough.

## Run on Windows

Open Anaconda Prompt in this project folder:

```bat
cd /d "F:\Sentiment Analysis Project"
python -m pip install -r requirements.txt
jupyter notebook
```

Open `sentiment_analysis_updated.ipynb` and choose **Kernel > Restart & Run All**. When it finishes, start a second Anaconda Prompt and run:

```bat
cd /d "F:\Sentiment Analysis Project"
streamlit run app.py
```

Choose single-review or side-by-side comparison mode. Load a sample, type or edit reviews, see the live word count, compare class probabilities, and clear inputs. The sidebar and **How does this app work?** section explain the pipeline and its limits. The app loads the saved pipeline; it does not retrain when it starts. `python train.py` is an optional command-line way to repeat the notebook's training workflow.

## Method

The project checks missing values, labels, categories, and repeated review text. It cleans text by lowercasing, removing URLs and punctuation, and expanding common contractions. The vectorizers tokenize words and remove common English stop words while retaining negation terms such as `not`, `no`, and `never`. Bag of Words and TF-IDF are compared with Logistic Regression, Multinomial Naive Bayes, and Linear SVM. Five-fold stratified cross-validation and GridSearchCV select the final TF-IDF + Logistic Regression pipeline using macro-F1.

## Results

There are 10,000 CSV rows but only 300 unique review texts. Exact duplicates are collapsed before the stratified split, leaving 240 training and 60 test reviews. The selected parameters are `C=1.0`, unigram/bigram TF-IDF, `min_df=1`, and `sublinear_tf=False`. Mean CV macro-F1 is **0.9958**. Accuracy, macro precision, macro recall, and macro-F1 are each **1.0000** on the 60-review test split. See `reports/model_comparison.csv` and `reports/evaluation_report.md` for the full comparison and classification report.

These scores are unusually high for such a small dataset and do not guarantee good predictions on new wording. The app correctly handled some examples but classified an unfamiliar negative phrase as Neutral. This limitation is discussed in the evaluation report.

## Screenshots

### Streamlit app: compare two reviews

![ReviewSense comparing positive and negative reviews](Screenshots/streamlit_app.png)

### Held-out test confusion matrix

![Confusion matrix](reports/confusion_matrix.png)

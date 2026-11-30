# Start Here: Beginner Guide (Hinglish)

Yeh file batati hai ki Jupyter notebook kaise chalani hai aur Streamlit app kaise kholni hai. Project folder: `F:\Sentiment Analysis Project`.

## A. Pehli baar setup

1. File Explorer mein `F:\Sentiment Analysis Project` kholo. Andar `data`, `models`, `notebooks`, `reports` folders aur `sentiment_analysis_updated.ipynb` file honi chahiye.
2. `data` folder ke andar `reviews.csv` hona chahiye. Yeh project ka original dataset hai.
3. Anaconda Prompt kholo. Yeh Start menu mein Anaconda ke andar milta hai.
4. Project folder par jao:

   ```bat
   cd /d "F:\Sentiment Analysis Project"
   ```

5. Zaroori packages install karo. Yeh command pehli baar hi chalani hoti hai ya jab koi package missing bataye:

   ```bat
   python -m pip install -r requirements.txt
   ```

## B. Notebook mein project run karo

1. Usi Anaconda Prompt mein chalao:

   ```bat
   jupyter notebook
   ```

2. Browser mein Jupyter khulega. `sentiment_analysis_updated.ipynb` par click karo.
3. Notebook ke menu mein **Kernel > Restart & Run All** chuno. JupyterLab mein **Kernel > Restart Kernel and Run All Cells** chuno.
4. Cells ek ke baad ek chalenge. GridSearchCV ko kuch waqt lag sakta hai. Beech mein browser band ya kernel stop mat karo.
5. Neeche tak pahunchne par results table, classification report, confusion matrix aur saved model/report files dikhne chahiye.

### Notebook kya karti hai?

- `reviews.csv` load karke columns, missing data, labels aur categories check karti hai.
- EDA charts se sentiment aur category counts dikhati hai.
- 10,000 rows mein se repeated review text ko split se pehle collapse karti hai. Is dataset mein sirf 300 unique reviews hain, isliye train/test examples 240/60 hote hain.
- Text ko lowercase karti hai, URL/punctuation hataati hai, common contractions expand karti hai. Vectorizer words ko tokenize karta aur common stop words remove karta hai. `not`, `no`, `never` jaise negation words rakhe jaate hain.
- Bag of Words aur TF-IDF ko Logistic Regression, Naive Bayes, aur Linear SVM ke saath compare karti hai.
- 5-fold cross-validation aur GridSearchCV se TF-IDF + Logistic Regression tune karti hai.
- Accuracy, macro precision, macro recall, macro F1, classification report aur confusion matrix dikhati hai.
- Poora preprocessing + model pipeline `models/sentiment_pipeline.joblib` mein save karti hai.

## C. Streamlit app chalao

Notebook ke complete hone ke baad ek **naya Anaconda Prompt** kholo. Jupyter wala prompt khula rehne do. Naye prompt mein:

```bat
cd /d "F:\Sentiment Analysis Project"
streamlit run app.py
```

Browser mein app khulegi (aam taur par `http://localhost:8501`). Mode selector se ek review analyze karo ya do reviews compare karo. Sample dropdown se example load karo, live word count dekho, teenon classes ki probability chart/table dekho, aur **Clear** se inputs reset karo. App band karne ke liye terminal mein `Ctrl + C` dabao.

Agar `streamlit` command nahi milti, prompt mein yeh chalao:

```bat
python -m pip install streamlit
```

## D. Training script ka optional use

`train.py` wahi model comparison, tuning aur saving notebook ke bina command se chala sakti hai:

```bat
cd /d "F:\Sentiment Analysis Project"
python train.py
```

Notebook project ka explanation/demonstration hai. `train.py` repeatable training script hai. Dono use karna zaroori nahi; app chalane se pehle notebook **ya** `train.py` se saved model bana lo.

## E. Important files

- `sentiment_analysis_updated.ipynb`: presentation mein dikhane aur cells samajhne ke liye main notebook.
- `preprocessing.py`: shared text cleaning rules; notebook, training script aur app sab yahi use karte hain.
- `train.py`: repeatable model training, comparison aur tuning.
- `models/sentiment_pipeline.joblib`: app ka trained model. Isse manually edit mat karo.
- `app.py`: web app.
- `reports/metrics.json`: exact numeric results.
- `reports/model_comparison.csv`: 6 feature/model combinations ka table.
- `reports/confusion_matrix.png`: correct/incorrect class predictions ka chart.
- `reports/evaluation_report.md`: written evaluation summary.

## F. Presentation mein simple explanation

1. **Problem:** Review ke text se Positive, Negative, ya Neutral sentiment predict karna.
2. **Data:** CSV mein 10,000 rows hain, magar 300 hi alag review texts. Same review ko train aur test dono mein rakhne se score misleading hota, isliye duplicates pehle collapse kiye.
3. **Preprocessing:** Text lowercase/clean hota hai. Tokenization words mein todta hai. Common stop words hat-te hain, lekin `not/no/never` bachate hain kyunki woh meaning palat sakte hain.
4. **Features:** Bag of Words words ke counts banata hai. TF-IDF common words ka weight kam karke distinctive words ko importance deta hai. Dono ka experiment kiya.
5. **Models:** Logistic Regression, Multinomial Naive Bayes, Linear SVM compare kiye.
6. **Evaluation:** Accuracy overall sahi predictions; precision predicted class kitni baar sahi; recall asal class ke kitne examples pakde; F1 precision/recall ka balance. Confusion matrix class-wise sahi/galat predictions dikhata hai.
7. **Validation/tuning:** Cross-validation multiple training/validation folds par score check karti hai. GridSearchCV alag settings try karke macro-F1 ke basis par choose karta hai.
8. **App:** Saved pipeline raw review ko wahi cleaning, TF-IDF aur classifier se process karti hai; app start hote waqt retrain nahi karti.

## G. Result ko sahi tarah samjho

Is run mein unique-text test set par scores 1.00 aaye aur CV macro-F1 lagbhag 0.996 raha. Yeh 60 test reviews ka result hai. Dataset bahut repetitive aur chhota hai, isliye is score ko real customers par guaranteed accuracy mat bolo. Ek pehle unseen negative example bhi galat classify hua tha. Yeh limitation presentation mein honestly batana.

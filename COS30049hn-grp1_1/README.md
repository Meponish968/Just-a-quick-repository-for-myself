# COS30049hn-grp1_1: Spam Email Detection

This is our group project for COS30049 at Swinburne. We are building a machine learning model that checks if an email is spam or not spam (ham). This is the Assignment 2 part of the project, which is the data processing and the classification models.

## Team

- Lee Jong Won
- Vu Minh Hoang
- Le Phuoc Thanh Sang
- Dang Le Hai Anh

## What is in this repository

- `backend/app/` has the data processing scripts (`preprocessor.py` and `tfidf_and_spliting.py`)
- `backend/ai/` has the model training scripts (`model_training.py` trains and compares the two models)
- `backend/data/` is where the dataset files are kept
- `backend/models/` is where the trained model is saved
- `frontend/` is for the website part, which is not done yet

The csv files, the `tfidf_output` folder and the `.joblib` files are in `.gitignore`, so they are not on GitHub. They get created when you run the scripts below.

## What it does

1. `preprocessor.py` reads the raw emails, cleans the text, counts the links and checks for suspicious words. It saves the result as `processed_emails.csv`. If `raw_emails.csv` is missing, it downloads it from Google Drive.
2. `tfidf_and_spliting.py` splits the data into 80% training and 20% testing, then turns the text into TF-IDF numbers. The results are saved in `backend/data/tfidf_output/`.
3. `model_training.py` trains Logistic Regression and K-Nearest Neighbors, tests both of them, and saves the one with the better F1-score to `backend/models/spam_classifier.joblib`.

## Pipeline order

```
backend/data/raw_emails.csv
--> backend/app/preprocessor.py
--> backend/data/processed_emails.csv
--> backend/app/tfidf_and_spliting.py
--> backend/data/tfidf_output/
--> backend/ai/model_training.py
```

## Setup

```
conda create -n cos30049 python=3.11 -y
conda activate cos30049
pip install pandas scipy scikit-learn joblib
```

## How to run

Run these from the main project folder.

```
python backend/app/preprocessor.py
cd backend/app
python tfidf_and_spliting.py
cd ../..
python backend/ai/model_training.py
```

If you do not want the preprocessor to download the data, you can download the files yourself and put them in `backend/data/`:

- raw_emails.csv: https://drive.google.com/file/d/1hQSpcvylxQixr7KNW3eAuAig_9GjVpT2/view?usp=sharing
- processed_emails.csv: https://drive.google.com/file/d/1mlxQEymyWNQiIwZpHOfLE-w1WOadEGhV/view?usp=sharing

## Predicting a new email

Run this from the `backend/app` folder after the steps above.

```python
import joblib
from preprocessor import clean_text_basic

vectorizer = joblib.load("../data/tfidf_output/tfidf_vectorizer.joblib")
model = joblib.load("../models/spam_classifier.joblib")

email = "Subject: free prize, click here now to verify your bank account"
features = vectorizer.transform([clean_text_basic(email)])
print("Spam" if model.predict(features)[0] == 1 else "Ham")
```

## Results

Tested on 1,146 emails (872 ham and 274 spam).

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Logistic Regression | 0.9834 | 0.9443 | 0.9891 | 0.9661 |
| K-Nearest Neighbors (k=5) | 0.9843 | 0.9571 | 0.9781 | 0.9675 |

The numbers can change a little between runs.

## More details

Each folder has its own ReadMe file with more information about the scripts inside it.

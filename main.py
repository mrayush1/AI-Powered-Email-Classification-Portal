# ============================================================
# AI EMAIL CLASSIFICATION PROJECT
# Author: Ayush Dixit
# Bundle 1 - Load Dataset
# ============================================================

# ==========================
# IMPORT LIBRARIES
# ==========================

import pandas as pd
import numpy as np

import re
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import accuracy_score

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

import joblib

# Download required NLTK resources (only first time)
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

# ==========================
# LOAD DATASET
# ==========================

df = pd.read_csv("data/Email_clean_data.csv")

# ==========================
# DATASET INFORMATION
# ==========================

print("=" * 60)
print("DATASET SHAPE")
print("=" * 60)
print(df.shape)

print("\n")

print("=" * 60)
print("COLUMN NAMES")
print("=" * 60)
print(df.columns)

print("\n")

print("=" * 60)
print("MISSING VALUES")
print("=" * 60)
print(df.isnull().sum())

print("\n")

print("=" * 60)
print("CATEGORY DISTRIBUTION")
print("=" * 60)
print(df["Category"].value_counts())

# ==========================
# CREATE EMAIL TEXT
# ==========================

df["Email_Text"] = (
    df["Subject"].fillna("") +
    " " +
    df["Mail-Body"].fillna("")
)

print("\n")

print("=" * 60)
print("FIRST 5 EMAILS")
print("=" * 60)

print(df[["Email_Text", "Category"]].head())

# ==========================
# FEATURES AND LABELS
# ==========================

X = df["Email_Text"]
y = df["Category"]

print("\n")

print("=" * 60)
print("FIRST EMAIL")
print("=" * 60)

print(X.iloc[0])

print("\n")

print("=" * 60)
print("FIRST CATEGORY")
print("=" * 60)

print(y.iloc[0])

# ============================================================
# TEXT PREPROCESSING
# ============================================================

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def clean_text(text):

    text = text.lower()

    # Remove email ids
    text = re.sub(r"\S+@\S+", " ", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove numbers
    text = re.sub(r"\d+", " ", text)

    # Remove punctuation
    text = re.sub(r"[^\w\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()

    cleaned_words = []

    for word in words:

        if word not in stop_words:

            cleaned_words.append(
                lemmatizer.lemmatize(word)
            )

    return " ".join(cleaned_words)

# Apply preprocessing

X = X.apply(clean_text)

print("\n")

print("=" * 60)
print("FIRST CLEANED EMAIL")
print("=" * 60)

print(X.iloc[0])

# ============================================================
# TF-IDF FEATURE EXTRACTION
# ============================================================

print("\n")
print("=" * 60)
print("TF-IDF VECTORIZATION")
print("=" * 60)

# Create TF-IDF Vectorizer
vectorizer = TfidfVectorizer(max_features=5000)

# Convert text into numbers
X = vectorizer.fit_transform(X)

print("Shape after TF-IDF:")
print(X.shape)

# ============================================================
# TRAIN TEST SPLIT
# ============================================================

print("\n")
print("=" * 60)
print("TRAIN TEST SPLIT")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training Samples :", X_train.shape[0])
print("Testing Samples  :", X_test.shape[0])

print("\n")

print("X_train Shape :", X_train.shape)
print("X_test Shape  :", X_test.shape)

# ============================================================
# TRAINING MACHINE LEARNING MODELS
# ============================================================

print("\n")
print("=" * 60)
print("MODEL TRAINING")
print("=" * 60)

# ============================================================
# 1. NAIVE BAYES
# ============================================================

nb_model = MultinomialNB()

nb_model.fit(X_train, y_train)

nb_prediction = nb_model.predict(X_test)

nb_accuracy = accuracy_score(y_test, nb_prediction)

print("Naive Bayes Accuracy :", round(nb_accuracy * 100, 2), "%")


# ============================================================
# 2. LOGISTIC REGRESSION
# ============================================================

lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train, y_train)

lr_prediction = lr_model.predict(X_test)

lr_accuracy = accuracy_score(y_test, lr_prediction)

print("Logistic Regression Accuracy :", round(lr_accuracy * 100, 2), "%")


# ============================================================
# 3. LINEAR SVM
# ============================================================

svm_model = LinearSVC()

svm_model.fit(X_train, y_train)

svm_prediction = svm_model.predict(X_test)

svm_accuracy = accuracy_score(y_test, svm_prediction)

print("Linear SVM Accuracy :", round(svm_accuracy * 100, 2), "%")

# ============================================================
# MODEL EVALUATION
# ============================================================

print("\n")
print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(f"Naive Bayes Accuracy        : {nb_accuracy*100:.2f}%")
print(f"Logistic Regression Accuracy: {lr_accuracy*100:.2f}%")
print(f"Linear SVM Accuracy         : {svm_accuracy*100:.2f}%")

# ============================================================
# FIND BEST MODEL
# ============================================================

accuracy_dict = {
    "Naive Bayes": nb_accuracy,
    "Logistic Regression": lr_accuracy,
    "Linear SVM": svm_accuracy
}

best_model_name = max(accuracy_dict, key=accuracy_dict.get)

print("\n")
print("=" * 60)
print("BEST MODEL")
print("=" * 60)

print(best_model_name)

# ============================================================
# SAVE BEST MODEL
# ============================================================

if best_model_name == "Naive Bayes":
    best_model = nb_model

elif best_model_name == "Logistic Regression":
    best_model = lr_model

else:
    best_model = svm_model

joblib.dump(best_model, "email_classifier.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\n")
print("Best model saved successfully.")
print("TF-IDF Vectorizer saved successfully.")

# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n")
print("=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

prediction = best_model.predict(X_test)

print(classification_report(y_test, prediction))

# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n")
print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

cm = confusion_matrix(y_test, prediction)

print(cm)

print("\n")
print("=" * 60)
print("PROJECT BACKEND COMPLETED SUCCESSFULLY")
print("=" * 60)

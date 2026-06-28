# 🤖 AI Powered Email Classification Portal

An intelligent Email Classification System developed using **Machine Learning**, **Natural Language Processing (NLP)** and **Streamlit**.

This project automatically classifies emails into different categories such as Business, HR, Billing, Travel, Events, Personal, Promotions, Newsletter and Support using a trained Machine Learning model.

---

## 📌 Project Overview

Managing large numbers of emails manually is time-consuming and inefficient.

This project solves that problem by automatically predicting the category of an email based on its **Subject** and **Email Body** using Natural Language Processing and Machine Learning techniques.

The application also provides an interactive web interface where users can:

- View random emails
- Search emails by subject
- Predict email category
- View prediction confidence
- Download email
- Maintain prediction history

---

# 🚀 Features

- 📧 AI Powered Email Classification
- 🎲 Random Email Generator
- 📂 Search Email by Subject
- 🧠 Machine Learning Prediction
- 📈 Prediction Confidence Score
- 📜 Prediction History
- 📥 Download Email
- 🎨 Modern Streamlit User Interface
- ⚡ Fast Prediction using Saved ML Model

---

# 📂 Email Categories

The model predicts the following categories:

- Business
- HR
- Billing
- Events
- Travel
- Support
- Personal
- Promotions
- Newsletter

---

# 🛠 Technologies Used

## Programming Language

- Python

## Machine Learning

- Scikit-learn

## NLP

- NLTK
- TF-IDF Vectorizer

## Web Framework

- Streamlit

## Data Processing

- Pandas
- NumPy

## Model Storage

- Joblib

---

# 📊 Dataset

The dataset contains approximately **2100+ emails**.

Each email contains:

- Subject
- Email Body
- Category

---

# 🔄 Project Workflow

Dataset

↓

Data Cleaning

↓

Text Preprocessing

↓

TF-IDF Feature Extraction

↓

Machine Learning Model Training

↓

Model Saving (.pkl)

↓

Streamlit Web Application

↓

Email Category Prediction

---

# 📸 Application Screens

The application includes:

- Home Page
- Email Classifier
- Random Email Generator
- Subject Search
- Prediction Result
- Prediction Confidence
- Prediction History
- Download Email Option

---

# 📁 Project Structure

```
AI_Email_Classification_Project/

│
├── data/
│   └── Email_clean_data.csv
│
├── EmailApplication.py
├── main.py
├── email_classifier.pkl
├── tfidf_vectorizer.pkl
├── requirements.txt
├── README.md
└── screenshots/
```

---

# ▶️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/AI_Email_Classification_Project.git
```

Move into the project

```bash
cd AI_Email_Classification_Project
```

Install required libraries

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run EmailApplication.py
```

---

# 📈 Machine Learning Pipeline

- Data Cleaning
- Stopword Removal
- Lemmatization
- TF-IDF Vectorization
- Model Training
- Model Evaluation
- Prediction

---

# 🎯 Future Scope

- Upload custom email (.txt/.eml)
- Gmail API Integration
- Spam Detection
- Email Priority Prediction
- Multi-label Classification
- Deep Learning Models (LSTM/BERT)
- Email Summarization
- Cloud Deployment

---

# 👨‍💻 Developer

**Ayush Kumar Dixit**

B.Sc. (Hons.) Data Science & Artificial Intelligence

Indian Institute of Technology Guwahati

---

# ⭐ If you like this project

Please consider giving this repository a ⭐ on GitHub.

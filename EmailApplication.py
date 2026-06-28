import streamlit as st
import pandas as pd
import random
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# -----------------------------------------------------
# DOWNLOAD NLTK
# -----------------------------------------------------

nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

# -----------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------

st.set_page_config(
    page_title="AI Powered Email Classification Portal",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------
# CUSTOM CSS
# -----------------------------------------------------

st.markdown("""

<style>

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"]  {
    font-family: 'Poppins', sans-serif;
}

.stApp{
    background:#F4F8FC;
}

.main-title{

background:linear-gradient(90deg,#0F4C81,#2563EB);

padding:25px;

border-radius:15px;

text-align:center;

color:white;

box-shadow:0px 4px 15px rgba(0,0,0,.15);

margin-bottom:20px;

}

.main-title h1{

margin:0;

font-size:38px;

font-weight:700;

}

.main-title h4{

margin-top:10px;

font-weight:400;

color:#E8F1FF;

}

.card{

background:white;

padding:20px;

border-radius:15px;

box-shadow:0px 5px 15px rgba(0,0,0,.10);

margin-bottom:15px;

}

.subject{

font-size:22px;

font-weight:bold;

color:#0F4C81;

}

.footer{

text-align:center;

margin-top:40px;

color:gray;

}

</style>

""",unsafe_allow_html=True)

# -----------------------------------------------------
# HEADER
# -----------------------------------------------------

st.markdown("""

<div class="main-title">

<h1>🤖 AI Powered Email Classification Portal</h1>

<h4>Intelligent Email Categorization using Machine Learning</h4>

</div>

""",unsafe_allow_html=True)

# -----------------------------------------------------
# SIDEBAR
# -----------------------------------------------------

st.sidebar.image(
"https://img.icons8.com/fluency/96/artificial-intelligence.png",
width=90
)

st.sidebar.title("Navigation")

page=st.sidebar.radio(

"",

[
"🏠 Home",
"📧 Email Classifier",
"📜 Prediction History",
"ℹ About"
]

)

st.sidebar.markdown("---")



st.sidebar.markdown(
"""
### Instructions

• Choose Random Email

OR

• Select Email

• Click Predict

"""
)

st.sidebar.markdown("---")


# ==========================================================
# LOAD DATASET & MODEL
# ==========================================================

@st.cache_resource
def load_model():
    model = joblib.load("email_classifier.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer


@st.cache_data
def load_dataset():
    return pd.read_csv("data/Email_clean_data.csv")


model, vectorizer = load_model()
df = load_dataset()

# ==========================================================
# NLP PREPROCESSING
# ==========================================================

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))


def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()

    cleaned = []

    for word in words:

        if word not in stop_words:

            cleaned.append(
                lemmatizer.lemmatize(word)
            )

    return " ".join(cleaned)


# ==========================================================
# SESSION STATE
# ==========================================================

if "selected_email" not in st.session_state:
    st.session_state.selected_email = None

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# ==========================================================
# HOME PAGE
# ==========================================================

if page == "🏠 Home":

    st.markdown("## 👋 Welcome")

    st.write(
        """
Welcome to the **AI Powered Email Classification Portal**.

This application classifies emails into their respective
categories using Machine Learning.

Use the navigation panel on the left to begin classifying emails.
"""
    )

# ==========================================================
# ABOUT PAGE
# ==========================================================

elif page == "ℹ About":

    st.markdown("## 📘 About Project")

    st.write("""
This project demonstrates how Machine Learning and Natural Language Processing (NLP)
can automatically classify emails into predefined categories.

### Features

- 🎲 Random Email
- 📂 Select Email
- 🤖 AI Prediction
- 📈 Confidence Score
- 📜 Prediction History

""")

# ==========================================================
# PREDICTION HISTORY PAGE
# ==========================================================

elif page == "📜 Prediction History":

    st.markdown("## 📜 Prediction History")

    if len(st.session_state.prediction_history)==0:

        st.info("No predictions made yet.")

    else:

        history_df=pd.DataFrame(st.session_state.prediction_history)

        st.dataframe(
            history_df,
            use_container_width=True
        )

# ==========================================================
# EMAIL CLASSIFIER PAGE
# ==========================================================

elif page=="📧 Email Classifier":

    st.markdown("## 📧 Email Classifier")

    mode=st.radio(

        "Choose Email Source",

        [

            "🎲 Random Email",

            "📂 Select Email"

        ],

        horizontal=True

    )


    # ==========================================================
    # RANDOM EMAIL
    # ==========================================================

    if mode == "🎲 Random Email":

        if st.button("🎲 Generate Random Email", use_container_width=True):

            random_index = random.randint(0, len(df) - 1)

            st.session_state.selected_email = df.iloc[random_index]

    # ==========================================================
    # SELECT EMAIL
    # ==========================================================

    else:

        search = st.text_input(
            "🔍 Search Subject",
            placeholder="Type a few words from the subject..."
        )

        if search:

            filtered_df = df[
                df["Subject"].astype(str).str.contains(
                    search,
                    case=False,
                    na=False
                )
            ]

        else:

            filtered_df = df

        if len(filtered_df) == 0:

            st.warning("No email found.")

        else:

            subject = st.selectbox(

                "📂 Select Email",

                filtered_df["Subject"].tolist()

            )

            st.session_state.selected_email = filtered_df[
                filtered_df["Subject"] == subject
            ].iloc[0]

    # ==========================================================
    # DISPLAY EMAIL
    # ==========================================================

    if st.session_state.selected_email is not None:

        email = st.session_state.selected_email

        st.markdown("---")

        st.subheader("📧 Subject")

        st.text_input(

            "",

            value=str(email["Subject"]),

            disabled=True

        )

        st.subheader("📄 Email Body")

        st.text_area(

            "",

            value=str(email["Mail-Body"]),

            height=320,

            disabled=True

        )

        st.markdown("---")
        

        # ==========================================================
        # PREDICT BUTTON
        # ==========================================================

        if st.button("🚀 Predict Email Category", use_container_width=True):

            email_text = str(email["Subject"]) + " " + str(email["Mail-Body"])

            cleaned_text = clean_text(email_text)

            vector = vectorizer.transform([cleaned_text])

            prediction = model.predict(vector)[0]

            # Confidence (if supported)
            confidence = None

            try:
                confidence = model.predict_proba(vector).max() * 100
            except:
                confidence = None

            # Icons
            icons = {

                "Business":"💼",

                "Events":"🎉",

                "Travel":"✈️",

                "Support":"🛠️",

                "Billing":"💰",

                "HR":"👨‍💼",

                "Personal":"👤",

                "Promotions":"🛍️",

                "Newsletter":"📰"

            }

            predicted_icon = icons.get(prediction, "📧")

            actual = email["Category"]

            actual_icon = icons.get(actual, "📧")

            st.markdown("---")

            st.markdown("## 🏆 Prediction Result")

            st.success(
                f"{predicted_icon} **Predicted Category : {prediction}**"
            )

            st.info(
                f"{actual_icon} **Actual Category : {actual}**"
            )

            if confidence is not None:

                st.progress(confidence/100)

                st.write(
                    f"### 🎯 Confidence : {confidence:.2f}%"
                )

            if prediction == actual:

                st.success("✅ Correct Prediction")

            else:

                st.error("❌ Incorrect Prediction")

            # Save History

            st.session_state.prediction_history.append({

                "Subject": email["Subject"],

                "Predicted": prediction,

                "Actual": actual

            })


            # ============================================
            # SHOW EMAIL DETAILS
            # ============================================

            with st.expander("📄 View Complete Email"):

                st.write("### Subject")

                st.write(email["Subject"])

                st.write("### Email Body")

                st.write(email["Mail-Body"])


            # ============================================
            # DOWNLOAD EMAIL
            # ============================================

            st.download_button(

                label="📥 Download Email",

                data=f"Subject: {email['Subject']}\n\n{email['Mail-Body']}",

                file_name="Email.txt",

                mime="text/plain",

                use_container_width=True

            )


            # ============================================
            # CLEAR EMAIL
            # ============================================

            if st.button("🗑️ Clear Email", use_container_width=True):

                st.session_state.selected_email = None

                st.rerun()

                
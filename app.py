import streamlit as st
import pandas as pd
import joblib


# Black background
st.markdown("""
<style>
.stApp, header[data-testid="stHeader"] { background-color: #000000; }
.stApp h1, .stApp label, .stApp label p,
div[data-testid="stCaptionContainer"] p { color: #ffffff; }
.stApp h1 { color: #FF4B4B; }
.stButton button {
    background-color: #FF4B4B;
    border-color: #FF4B4B;
}
.stButton button p { color: #ffffff; }
</style>
""", unsafe_allow_html=True)


# Load the trained model, scaler, and columns
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")  
columns = joblib.load("columns.pkl")


# Title of the Streamlit app
st.title("Social Media Addiction Score Predictor")


# Input fields for user data
age = st.number_input("Age", 16, 30, 20)
usage = st.slider("Daily usage (hours)", 0.0, 12.0, 4.0)
sleep = st.slider("Sleep per night (hours)", 0.0, 12.0, 7.0)


# Categorical inputs or Dropdowns for user data
gender = st.selectbox("Gender", ["Female", "Male"])

level = st.selectbox("Academic level", ["Graduate", "High School", "Undergraduate"])

platform = st.selectbox("Most used platform", [ "Facebook", "Instagram", "KakaoTalk", "LINE", "LinkedIn", "Snapchat",
"TikTok", "Twitter", "VKontakte", "WeChat", "WhatsApp", "YouTube"])

affects = st.selectbox("Affects academic performance?", ["No", "Yes"])

relationship = st.selectbox("Relationship status", ["Complicated", "In Relationship", "Single"])


# Predict button and prediction logic

if st.button("Predict"):
    data = {
        "Age": age,
        "Gender": gender,
        "Academic_Level": level,
        "Avg_Daily_Usage_Hours": usage,
        "Most_Used_Platform": platform,
        "Affects_Academic_Performance": affects,
        "Sleep_Hours_Per_Night": sleep,
        "Relationship_Status": relationship,
    }
    row = pd.get_dummies(pd.DataFrame([data]), dtype=int)
    row = row.reindex(columns=columns, fill_value=0)

    score = model.predict(scaler.transform(row))[0]
    score = max(2, min(9, score))
    score = round(float(score), 1)
    st.success(f"Predicted Addiction Score: {score} (data range: 2 to 9)")

    if score < 5:
        st.info("Low addiction level")
    elif score < 7:
        st.warning("Moderate addiction level")
    else:
        st.error("Severe addiction level")

    st.caption("Levels are chosen for this learning project, not a medical diagnosis.")
import streamlit as st
import pickle

model = pickle.load(open('model/spam_model.pkl', 'rb'))
vectorizer = pickle.load(open('model/vectorizer.pkl', 'rb'))

st.title("Email Spam Identification App")

email_text = st.text_area("Enter Email Text")

if st.button("Predict"):
    email_vec = vectorizer.transform([email_text])
    prediction = model.predict(email_vec)

    if prediction[0] == 1:
        st.error("This is a SPAM Email")
    else:
        st.success("This is NOT Spam")

import streamlit as st
import numpy as np
import joblib
# load trained model
model = joblib.load("model.pkl")
student_encoder = joblib.load("name_en.pkl") 

st.title(" student  perdiction model made by Tanzeela")
# input feature
Studentname = st.text_input("student name")
Age = st.number_input('Age')
st.write(Age)
Fscmark = st.number_input('Fscmark')
st.write(Fscmark)
Fscsubject = st.selectbox("FScmark",['computer','Art','Medical','Math'])
st.write(Fscsubject)
# ----
if Studentname:
    Studentname_encoded = student_encoder.transform([Studentname])[0]
else:
    st.warning("please enter student name")
    st.stop()
#------
subject_map = {
    "computer":0,
    "Art":1,
    "Medical":2,
    "Math":3
}
Fscsubject_encoded = subject_map[Fscsubject]
#prepare input data
input_data = np.array([[ Studentname_encoded,Age,Fscmark,Fscsubject_encoded]])
# predict
if st.button("predict"):
    prediction = model.predict(input_data)
    st.success(f"prediction result :{prediction[0]}")







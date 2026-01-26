import streamlit as st
import pickle
import numpy as np

# ---------------- LOAD FILES ---------------- #

model = pickle.load(open("model.pkl", "rb"))
le = pickle.load(open("label_encoders.pkl", "rb"))
oe = pickle.load(open("ordinal_encoder.pkl", "rb"))

cert_le = le["Certifications"]
job_le = le["Job Role"]
target_le = le["Recruiter Decision"]

# ---------------- UI ---------------- #

st.title("🧑‍💼 Job Candidate Shortlisting System")

experience = st.number_input("Experience (Years)", min_value=0, value=1)
education = st.selectbox("Education",['B.Sc', 'B.Tech', 'MBA', 'M.Tech', 'PhD'])
certification = st.selectbox("Certifications",cert_le.classes_.tolist())
job_role = st.selectbox("Job Role",job_le.classes_.tolist())
salary = st.number_input("Salary Expectation ($)", min_value=0, value=50000)
projects = st.number_input("Projects Count", min_value=0, value=1)

# ---------------- ENCODING ---------------- #

education_encoded = oe.transform([[education]])[0][0]
cert_encoded = cert_le.transform([certification])[0]
job_encoded = job_le.transform([job_role])[0]
input_data = np.array([[experience,education_encoded,cert_encoded,job_encoded,salary,projects]])

# ---------------- PREDICTION ---------------- #

if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    result = target_le.inverse_transform([prediction])[0]

    if result == "Hire":
        st.success("✅ Prediction: HIRE")
    else:
        st.error("❌ Prediction: REJECT")

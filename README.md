# Job Candidate Shortlisting System (ML + Streamlit)

## Problem Statement
Manual screening of job candidates is inefficient and inconsistent when handling large applicant pools. This project develops a machine learning–based candidate shortlisting system using a Random Forest classifier to predict whether a candidate should be Hired or Rejected based on historical recruitment data.

🔗 **Live Application:**  
https://job-candidate-shortlisting-ml-i4jvathxwybwvvacckntnf.streamlit.app/

---
## Objectives
- Identify key factors influencing hiring decisions
- Perform exploratory data analysis on recruitment data
- Preprocess and encode candidate attributes
- Build and evaluate a Random Forest classification model
- Interpret feature importance for decision transparency
- 

## Dataset Overview
The dataset includes candidate attributes such as:
- Experience (Years)
- Education Level
- Certifications
- Projects Count
- Salary Expectations
- Recruiter Decision (Hire / Reject)

## Methodology
- Exploratory Data Analysis (EDA)
- Data cleaning and feature encoding
- Model training using Random Forest classifier
- Performance evaluation using accuracy, precision, recall, F1-score, and confusion matrix
- Feature importance analysis

## Tools & Technologies
- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- Jupyter Notebook

## Deployment Details
- The project is version-controlled using **GitHub**
- The trained model and encoders are serialized using **pickle**
- The application is deployed on **Streamlit Cloud**
- Dependencies are managed using `requirements.txt`
- The deployed app provides a user-friendly interface for real-time predictions

🔗 **Deployment Link:**  
https://job-candidate-shortlisting-ml-i4jvathxwybwvvacckntnf.streamlit.app/


## Key Insights
- Experience, Certifications, and Projects count were strong predictors of hiring decisions
- Random Forest handled non-linear relationships and data variability effectively
- Ensemble learning outperformed single-rule approaches in recruitment scenarios

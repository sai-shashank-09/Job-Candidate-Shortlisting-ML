#!/usr/bin/env python
# coding: utf-8

# In[16]:


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import warnings
warnings.filterwarnings('ignore')


# In[17]:


df = pd.read_csv(r"D:\My Files\IT Vedant\8Machine Learning Mastery\Capstone Project\Recruitment data.csv")
df


# # Data Cleaning & Preprocessing

# In[18]:


df=df.drop(columns=['Resume_ID', 'Name'])


# In[19]:


df["Certifications"]=df["Certifications"].fillna("None")


# # Encoding Categorical Variables

# In[20]:


# label_encoders = {}

# for col in ["Certifications", "Job Role", "Recruiter Decision"]:
#     le = LabelEncoder()
#     df[col] = le.fit_transform(df[col])  
#     label_encoders[col] = le
label_encoders = {}

# Certifications
cert_le = LabelEncoder()
df['Certifications'] = cert_le.fit_transform(df['Certifications'])
label_encoders['Certifications'] = cert_le

# Job Role
job_le = LabelEncoder()
df['Job Role'] = job_le.fit_transform(df['Job Role'])
label_encoders['Job Role'] = job_le

# Target
target_le = LabelEncoder()
df['Recruiter Decision'] = target_le.fit_transform(df['Recruiter Decision'])
label_encoders['Recruiter Decision'] = target_le


# In[21]:


edu_order = [['B.Sc', 'B.Tech', 'MBA', 'M.Tech', 'PhD']]
oe=OrdinalEncoder(categories=edu_order)
df['Education'] = oe.fit_transform(df[['Education']]).astype('int64')


# # Model Implementation

# In[22]:


# Target variable
y = df['Recruiter Decision']
# Feature variables (drop target + non-useful columns)
x = df.drop(columns=['Recruiter Decision'])


# In[23]:


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)


# In[24]:


rfc= RandomForestClassifier(n_estimators=100,random_state=42)
rfc.fit(x_train, y_train)


# In[25]:


y_pred = rfc.predict(x_test)


# In[26]:


print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))


# In[28]:


import pickle

pickle.dump(rfc, open("model.pkl", "wb"))
pickle.dump(label_encoders, open("label_encoders.pkl", "wb"))
pickle.dump(oe, open("ordinal_encoder.pkl", "wb"))


# In[ ]:





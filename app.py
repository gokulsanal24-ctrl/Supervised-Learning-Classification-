import streamlit as st
import numpy as np
import pickle

# Load models
lr = pickle.load(open("model_lr.pkl", "rb"))
knn = pickle.load(open("model_knn.pkl", "rb"))
svm = pickle.load(open("model_svm.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("💊 Drug Classification System")

model_choice = st.selectbox(
    "Choose Model",
    ["Logistic Regression", "KNN", "SVM"]
)

age = st.number_input("Age", 1, 100)
sex = st.selectbox("Sex", ["F", "M"])
bp = st.selectbox("Blood Pressure", ["LOW", "NORMAL", "HIGH"])
chol = st.selectbox("Cholesterol", ["NORMAL", "HIGH"])
na = st.number_input("Sodium (Na)", format="%.5f")
k = st.number_input("Potassium (K)", format="%.5f")

sex_map = {"F":0, "M":1}
bp_map = {"LOW":0, "NORMAL":1, "HIGH":2}
chol_map = {"NORMAL":0, "HIGH":1}

input_data = np.array([[
    age,
    sex_map[sex],
    bp_map[bp],
    chol_map[chol],
    na,
    k
]])

input_scaled = scaler.transform(input_data)

if st.button("Predict Drug"):
    if model_choice == "Logistic Regression":
        pred = lr.predict(input_scaled)
    elif model_choice == "KNN":
        pred = knn.predict(input_scaled)
    else:
        pred = svm.predict(input_scaled)

    drug_map = {
        0: "drugA",
        1: "drugB",
        2: "drugC",
        3: "drugX",
        4: "drugY"
    }

    st.success(f"💊 Predicted Drug: {drug_map[pred[0]]}")

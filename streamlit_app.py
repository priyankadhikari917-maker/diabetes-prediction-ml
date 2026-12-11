import os
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺")

BASE = os.path.dirname(os.path.abspath(__file__))
ZERO_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


@st.cache_resource
def train():
    df = pd.read_csv(os.path.join(BASE, "diabetes.csv"))
    df[ZERO_COLS] = df[ZERO_COLS].replace(0, np.nan)
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
    ])
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    proba = model.predict_proba(X_te)[:, 1]
    return model, list(X.columns), accuracy_score(y_te, pred), recall_score(y_te, pred), roc_auc_score(y_te, proba)


model, cols, acc, rec, auc = train()

st.title("🩺 Diabetes Prediction using Machine Learning")
st.write("Model: **Random Forest** | Dataset: Pima Indians Diabetes (768 patients)")
c1, c2, c3 = st.columns(3)
c1.metric("Accuracy", f"{acc:.3f}")
c2.metric("Recall", f"{rec:.3f}")
c3.metric("ROC-AUC", f"{auc:.3f}")

st.subheader("Enter patient details")
a, b = st.columns(2)
preg = a.number_input("Pregnancies", 0, 20, 2)
glu = b.number_input("Glucose", 0, 300, 150)
bp = a.number_input("Blood Pressure", 0, 200, 70)
skin = b.number_input("Skin Thickness", 0, 100, 30)
ins = a.number_input("Insulin", 0, 900, 100)
bmi = b.number_input("BMI", 0.0, 70.0, 33.6)
dpf = a.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
age = b.number_input("Age", 1, 120, 45)

if st.button("Predict", type="primary"):
    row = pd.DataFrame([[preg, glu, bp, skin, ins, bmi, dpf, age]], columns=cols)
    row[ZERO_COLS] = row[ZERO_COLS].replace(0, np.nan)
    p = float(model.predict_proba(row)[0][1])
    st.progress(min(max(p, 0.0), 1.0))
    if p >= 0.5:
        st.error(f"DIABETIC (High Risk) - risk score {p*100:.1f}%")
    else:
        st.success(f"NOT DIABETIC (Low Risk) - risk score {p*100:.1f}%")

st.caption("For educational screening only. Not a medical diagnosis.")

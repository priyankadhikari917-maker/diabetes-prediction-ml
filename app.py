import os
import numpy as np
import pandas as pd
import gradio as gr
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

BASE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE, "diabetes.csv"))

zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[zero_cols] = df[zero_cols].replace(0, np.nan)

X = df.drop("Outcome", axis=1)
y = df["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("sc", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
])
model.fit(X_train, y_train)

pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]
ACC = accuracy_score(y_test, pred)
REC = recall_score(y_test, pred)
AUC = roc_auc_score(y_test, proba)
COLS = list(X.columns)


def predict(preg, glu, bp, skin, ins, bmi, dpf, age):
    row = pd.DataFrame([[preg, glu, bp, skin, ins, bmi, dpf, age]], columns=COLS)
    row[zero_cols] = row[zero_cols].replace(0, np.nan)
    p = float(model.predict_proba(row)[0][1])
    verdict = "DIABETIC (High Risk)" if p >= 0.5 else "NOT DIABETIC (Low Risk)"
    return {"Diabetic": p, "Not Diabetic": 1 - p}, f"### Result: {verdict}\nRisk score: **{p*100:.1f}%**"


about = (
    f"**Model:** Random Forest | **Dataset:** Pima Indians Diabetes (768 patients)\n\n"
    f"Test Accuracy: **{ACC:.3f}** | Recall: **{REC:.3f}** | ROC-AUC: **{AUC:.3f}**\n\n"
    "_For educational screening only. Not a medical diagnosis._"
)

demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Pregnancies", value=2),
        gr.Number(label="Glucose", value=150),
        gr.Number(label="Blood Pressure", value=70),
        gr.Number(label="Skin Thickness", value=30),
        gr.Number(label="Insulin", value=100),
        gr.Number(label="BMI", value=33.6),
        gr.Number(label="Diabetes Pedigree Function", value=0.5),
        gr.Number(label="Age", value=45),
    ],
    outputs=[gr.Label(label="Probability"), gr.Markdown()],
    title="Diabetes Prediction using Machine Learning",
    description=about,
    examples=[
        [6, 180, 80, 35, 200, 38, 0.8, 50],
        [1, 85, 66, 20, 80, 23, 0.2, 25],
    ],
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()

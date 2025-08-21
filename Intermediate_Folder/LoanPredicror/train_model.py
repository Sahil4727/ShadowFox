import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
import joblib
import os

# ---------------- Dataset Path ----------------
DATA_PATH = r"C:\Users\pujar\OneDrive\Desktop\Intenship_Folder\Intermediate_Folder\LoanPredicror\loan_prediction.csv"

# ---------------- Save Paths ----------------
MODEL_PATH = r"C:\Users\pujar\OneDrive\Desktop\Intenship_Folder\Intermediate_Folder\LoanPredicror\loan_xgb.model"
SCALER_PATH = r"C:\Users\pujar\OneDrive\Desktop\Intenship_Folder\Intermediate_Folder\LoanPredicror\xgb_scaler.save"
COLUMNS_PATH = r"C:\Users\pujar\OneDrive\Desktop\Intenship_Folder\Intermediate_Folder\LoanPredicror\xgb_columns.pkl"

# ---------------- Load Dataset ----------------
df = pd.read_csv(DATA_PATH)

# ---------------- Handle Missing Values ----------------
for col in ["Gender", "Married", "Education", "Self_Employed", "Property_Area", "Dependents"]:
    df[col] = df[col].fillna(df[col].mode()[0])

for col in ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History"]:
    df[col] = df[col].fillna(df[col].median())

# ---------------- Encode Categorical Variables ----------------
df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
df["Married"] = df["Married"].map({"Yes": 1, "No": 0})
df["Education"] = df["Education"].map({"Graduate": 1, "Not Graduate": 0})
df["Self_Employed"] = df["Self_Employed"].map({"Yes": 1, "No": 0})
df["Property_Area"] = df["Property_Area"].map({"Rural": 0, "Semiurban": 1, "Urban": 2})
df["Dependents"] = df["Dependents"].replace("3+", 3).astype(int)

df["Credit_History"] = df["Credit_History"].astype(int)

# ---------------- Features & Target ----------------
X = df.drop(columns=["Loan_ID", "Loan_Status"])
y = df["Loan_Status"].map({"Y": 1, "N": 0})

# ---------------- Train-Test Split ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------- Scale Data ----------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------- Train Model ----------------
model = XGBClassifier(
    use_label_encoder=False,
    eval_metric="logloss",
    n_estimators=200,
    learning_rate=0.1,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model.fit(X_train_scaled, y_train)

# ---------------- Save Model & Scaler with FULL PATH ----------------
joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)
joblib.dump(list(X.columns), COLUMNS_PATH)

print("✅ Model, Scaler, and Columns saved successfully at:")
print(f"   Model:   {MODEL_PATH}")
print(f"   Scaler:  {SCALER_PATH}")
print(f"   Columns: {COLUMNS_PATH}")

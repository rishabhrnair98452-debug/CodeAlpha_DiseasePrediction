import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

# =========================
# LOAD DATASET
# =========================

data = pd.read_csv("heart.csv")

print(data.head())

# =========================
# FEATURES AND TARGET
# =========================

X = data.drop("target", axis=1)

y = data["target"]

# =========================
# SPLIT DATA
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Dataset Ready")

# =========================
# TRAIN XGBOOST MODEL
# =========================

model = XGBClassifier()

model.fit(X_train, y_train)

print("XGBoost Model Trained")

# =========================
# CHECK ACCURACY
# =========================

prediction = model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("Heart Disease Accuracy:", accuracy)

# =========================
# USER INPUT
# =========================

print("\nEnter Patient Details\n")

age = float(input("Age: "))
sex = float(input("Sex (1=Male, 0=Female): "))
cp = float(input("Chest Pain Type (0-3): "))
trestbps = float(input("Resting Blood Pressure: "))
chol = float(input("Cholesterol: "))
fbs = float(input("Fasting Blood Sugar (1=True,0=False): "))
restecg = float(input("Rest ECG (0-2): "))
thalach = float(input("Maximum Heart Rate: "))
exang = float(input("Exercise Angina (1=Yes,0=No): "))
oldpeak = float(input("Oldpeak: "))
slope = float(input("Slope (0-2): "))
ca = float(input("CA (0-4): "))
thal = float(input("Thal (0-3): "))

# =========================
# CREATE INPUT DATAFRAME
# =========================

input_data = pd.DataFrame([{
    "age": age,
    "sex": sex,
    "cp": cp,
    "trestbps": trestbps,
    "chol": chol,
    "fbs": fbs,
    "restecg": restecg,
    "thalach": thalach,
    "exang": exang,
    "oldpeak": oldpeak,
    "slope": slope,
    "ca": ca,
    "thal": thal
}])

# =========================
# PREDICTION
# =========================

result = model.predict(input_data)

if result[0] == 1:
    print("\nHigh chance of Heart Disease")
else:
    print("\nLow chance of Heart Disease")
from flask import Flask, render_template, request
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# ======================================
# CREATE FLASK APP
# ======================================

app = Flask(__name__)

# ======================================
# DIABETES MODEL
# ======================================

diabetes_data = pd.read_csv("diabetes.csv")

X_diabetes = diabetes_data.drop("Outcome", axis=1)
y_diabetes = diabetes_data["Outcome"]

X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(
    X_diabetes,
    y_diabetes,
    test_size=0.2,
    random_state=42
)

diabetes_model = RandomForestClassifier()

diabetes_model.fit(X_train_d, y_train_d)

print("Diabetes Model Ready")

# ======================================
# HEART DISEASE MODEL
# ======================================

heart_data = pd.read_csv("heart.csv")

X_heart = heart_data.drop("target", axis=1)
y_heart = heart_data["target"]

X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(
    X_heart,
    y_heart,
    test_size=0.2,
    random_state=42
)

heart_model = XGBClassifier()

heart_model.fit(X_train_h, y_train_h)

print("Heart Disease Model Ready")

# ======================================
# HOME PAGE
# ======================================

@app.route("/")
def home():
    return render_template("index.html")

# ======================================
# DIABETES PREDICTION
# ======================================

@app.route("/predict_diabetes", methods=["POST"])
def predict_diabetes():

    input_data = pd.DataFrame([{
        "Pregnancies": float(request.form["pregnancies"]),
        "Glucose": float(request.form["glucose"]),
        "BloodPressure": float(request.form["blood_pressure"]),
        "SkinThickness": float(request.form["skin_thickness"]),
        "Insulin": float(request.form["insulin"]),
        "BMI": float(request.form["bmi"]),
        "DiabetesPedigreeFunction": float(request.form["dpf"]),
        "Age": float(request.form["age"])
    }])

    result = diabetes_model.predict(input_data)

    if result[0] == 1:
        prediction = "High Chance of Diabetes"
    else:
        prediction = "Low Chance of Diabetes"

    return render_template(
        "index.html",
        prediction=prediction
    )

# ======================================
# HEART DISEASE PREDICTION
# ======================================

@app.route("/predict_heart", methods=["POST"])
def predict_heart():

    input_data = pd.DataFrame([{
        "age": float(request.form["heart_age"]),
        "sex": float(request.form["sex"]),
        "cp": float(request.form["cp"]),
        "trestbps": float(request.form["trestbps"]),
        "chol": float(request.form["chol"]),
        "fbs": float(request.form["fbs"]),
        "restecg": float(request.form["restecg"]),
        "thalach": float(request.form["thalach"]),
        "exang": float(request.form["exang"]),
        "oldpeak": float(request.form["oldpeak"]),
        "slope": float(request.form["slope"]),
        "ca": float(request.form["ca"]),
        "thal": float(request.form["thal"])
    }])

    result = heart_model.predict(input_data)

    if result[0] == 1:
        heart_prediction = "High Chance of Heart Disease"
    else:
        heart_prediction = "Low Chance of Heart Disease"

    return render_template(
        "index.html",
        heart_prediction=heart_prediction
    )

# ======================================
# RUN WEBSITE
# ======================================

if __name__ == "__main__":
    app.run(debug=True)
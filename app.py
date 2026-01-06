from flask import Flask, request, render_template
import pickle
import numpy as np
import os

app = Flask(__name__)

model_data = pickle.load(open("customer_churn_model.pkl", "rb"))
model = model_data["model"]
feature_names = model_data["features_names"]

encoders = pickle.load(open("encoders.pkl", "rb"))

default_values = {
    "Partner": "No",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "PaperlessBilling": "Yes"
}

@app.route("/")
def home():
  return render_template("index.html")

@app.route("/predict", methods = ["POST"])
def predict():
  user_input = request.form.to_dict()
  full_input = {**default_values, **user_input}

  processed = []
  for col in feature_names:
    val = full_input.get(col)
    if col in encoders:
      val = encoders[col].transform([val])[0]
    else:
      try:
        val = float(val)
      except (TypeError, ValueError):
        val = 0.0
    
    processed.append(val)

  final_input = np.array(processed).reshape(1, -1)

  prediction = model.predict(final_input)[0]
  if hasattr(model, "predict_proba"):
    proba = model.predict_proba(final_input)[0][1]*100
  else:
    proba = None

  if prediction == 1:
    result_text = f"Churn Prediction: Yes"
  else:
    result_text = f"Churn Prediction: No"
  
  if proba is not None:
    result_text += f" (Probability of Churn: {proba:.2f}%)"

  return render_template("index.html", prediction_text=result_text)

if __name__ == "__main__":
  app.run(debug=True)

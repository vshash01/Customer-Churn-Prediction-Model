# 🌀 Customer Churn Prediction (Flask + ML)
A machine learning web app built with **Flask** and deployed on **Render** to predict customer churn for a telecom dataset.

## 🚀 Live Demo
👉 [Try the App Here](https://customer-churn-prediction-gm6y.onrender.com)

## 📌 Features
- Web form for entering customer details  
- Encodes categorical features with pre-trained LabelEncoders  
- Predicts churn using a trained ML model (`RandomForest/XGBoost`)  
- Displays **Yes/No prediction** with **probability of churn**  
- Deployed on [Render](https://render.com)

## 🗂 Project Structure
├── app.py # Flask application
├── customer_churn_model.pkl # Trained ML model
├── encoders.pkl # Encoders for categorical variables
├── requirements.txt # Python dependencies
├── Procfile # Gunicorn entrypoint for Render
├── templates/
│ └── index.html # Frontend form
└── README.md

## 🛠 Tech Stack
- **Python 3**
- **Flask**
- **scikit-learn**
- **XGBoost**
- **Gunicorn** (for production)


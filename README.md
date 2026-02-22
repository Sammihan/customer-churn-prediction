# 📊 Customer Churn Prediction (End-to-End ML Project)

## 🚀 Project Overview

This project builds an end-to-end Machine Learning pipeline to predict customer churn for a telecom company. The objective is to identify customers who are likely to discontinue their service, enabling proactive retention strategies.

The solution includes data preprocessing, model comparison, class imbalance handling, feature interpretation, and deployment as an interactive Streamlit web application.

---

## 🎯 Problem Statement

Customer churn prediction is a binary classification problem where the goal is to determine whether a customer will leave the service.

**Input:** Customer features such as tenure, contract type, internet service, charges, etc.  
**Output:**  
- `0` → Customer will not churn  
- `1` → Customer will churn  

Reducing churn helps companies minimize revenue loss and improve customer retention.

---

## 📂 Dataset

- ~7,000 customer records  
- Structured tabular dataset  
- Imbalanced binary target variable (`Churn Value`)  

Dataset Source:  
[IBM Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

---

## ⚙️ Machine Learning Workflow

1. Data Cleaning & Preprocessing  
   - Removed data leakage columns  
   - Converted incorrect data types  
   - Handled missing values  

2. Feature Engineering  
   - One-Hot Encoding for categorical variables  
   - Stratified train-test split  

3. Model Comparison  
   - Logistic Regression  
   - Random Forest  
   - XGBoost  

4. Class Imbalance Handling  
   - Applied SMOTE (Synthetic Minority Oversampling Technique)

5. Feature Scaling  
   - StandardScaler for numeric features  

6. Model Evaluation  
   - Precision  
   - Recall  
   - F1-score  
   - ROC-AUC  

7. Model Interpretation  
   - Extracted feature importance using logistic regression coefficients  

8. Deployment  
   - Streamlit web application  
   - Real-time churn prediction  
   - Model and scaler saved using Joblib  

---

## 📈 Final Model Performance

**Final Model:** Logistic Regression + SMOTE + Scaling  

- Accuracy: **78%**  
- Recall (Churn Class): **67%**  
- ROC-AUC Score: **0.83**  

The model prioritizes churn recall to reduce potential revenue loss by identifying at-risk customers.

---

## 🔎 Key Business Insights

- Contract type significantly impacts churn probability.  
- Customers with shorter tenure are more likely to churn.  
- Fiber optic internet users showed higher churn tendency.  
- Longer-tenure customers are significantly less likely to leave.  

---

## 🖥️ Deployment

The trained model is deployed locally using **Streamlit** for real-time predictions.

Users can:
- Enter customer details  
- Receive churn prediction  
- View churn probability score  

🔗 Live Demo: *(Deployment in progress — will be hosted on Hugging Face Spaces)*  

📸 Application Preview: ![Customer Churn App Screenshot](app_screenshot.png)  

---

## 🛠️ Tech Stack

- Python  
- Pandas  
- NumPy  
- Scikit-learn  
- XGBoost  
- Imbalanced-learn (SMOTE)  
- Matplotlib & Seaborn  
- Streamlit  
- Joblib  

---

## 📁 Project Structure

```
customer-churn-prediction/
│
├── app.py               # Streamlit application
├── model.pkl            # Trained ML model
├── scaler.pkl           # Saved feature scaler
├── requirements.txt     # Project dependencies
├── README.md
│
├── data/                # Raw dataset
├── notebooks/           # EDA and model experimentation
└── src/                 # Preprocessing and training scripts
```

---

## 🧪 Getting Started (Run Locally)

Clone the repository:

```bash
git clone https://github.com/Sammihan/customer-churn-prediction.git
cd customer-churn-prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit app:

```bash
streamlit run app.py
```

---

## 🔮 Future Improvements

- Hyperparameter tuning using GridSearchCV  
- End-to-end sklearn Pipeline implementation  
- Cloud deployment using Docker / AWS / GCP  
- Model monitoring & performance tracking  

---

## 👨‍💻 Author

**Sammihan Takale**  
Machine Learning Engineer | Software Engineering Student  

- GitHub: https://github.com/Sammihan  
- LinkedIn: https://www.linkedin.com/in/samihan-t-50925b286  


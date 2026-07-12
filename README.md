# 🏥 Hospital Risk Intelligence Platform

## 📌 Project Overview

The Hospital Risk Intelligence Platform is an end-to-end Machine Learning project that predicts:

- Patient Visit Risk (Low / Medium / High)
- Insurance Claim Outcome (Paid / Pending / Rejected)

The project also includes:

- FastAPI deployment
- Swagger API documentation
- Audit logging
- Model monitoring
- Data drift reporting
- Governance documentation

---

## 🚀 Technologies Used

- Python
- SQL
- Pandas
- NumPy
- Scikit-learn
- FastAPI
- Uvicorn
- Joblib
- Pydantic

---

## 📁 Project Structure

Hospital_Risk_Intelligence/

├── notebooks/

│ ├── Phase1_SQL.ipynb

│ ├── Phase2_EDA.ipynb

│ ├── Phase3_Modeling.ipynb

│ └── Phase4_Evaluation.ipynb

├── hospital_api/

│ ├── main.py

│ ├── model_a_best.pkl

│ ├── model_b_best.pkl

│ ├── scaler_a.pkl

│ ├── scaler_b.pkl

│ ├── model_a_features.json

│ ├── model_b_features.json

│ ├── audit_log.csv

│ └── requirements.txt

---

## 📊 API Endpoints

| Endpoint | Description |
|----------|-------------|
| POST /predict/risk | Predict patient visit risk |
| POST /predict/claim | Predict insurance claim outcome |
| GET /monitor | API monitoring dashboard |
| GET /predictions/history | Prediction history |
| GET /drift-report | Data drift report |
| GET /governance | Model governance information |

---

## 📈 Features

- Patient Risk Prediction
- Insurance Claim Prediction
- Probability Scores
- Clinical Recommendations
- Audit Logging
- Prediction History
- Monitoring Dashboard
- Drift Monitoring
- Governance Information

---

## ▶️ Run the Project

```bash
pip install -r requirements.txt

uvicorn main:app --reload
```

Open:

```
http://127.0.0.1:8000/docs
```

---

## 👩‍💻 Author

**Vishi Elango**

AI & Digital Marketing Enthusiast
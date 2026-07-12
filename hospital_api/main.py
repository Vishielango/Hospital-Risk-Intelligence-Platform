# ============================================================
# PHASE 5: FastAPI Deployment
# Hospital Operations & Revenue Risk Intelligence Platform
# ============================================================

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import joblib
import json
import numpy as np
import pandas as pd
import os
from datetime import datetime
import warnings

# ============================================================
# Monitoring Variables
# ============================================================

api_start_time = datetime.now()

total_requests = 0
risk_predictions = 0
claim_predictions = 0
total_errors = 0
prediction_log = []
import csv

def save_audit_log(prediction_type, prediction, confidence):

    with open("audit_log.csv", "a", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            datetime.now().isoformat(),
            prediction_type,
            prediction,
            round(confidence * 100, 2)
        ])

warnings.filterwarnings('ignore')
import warnings
warnings.filterwarnings('ignore')

# ── Load models and features ──────────────────────────────────
print("Loading models...")

model_a        = joblib.load('model_a_best.pkl')
model_b        = joblib.load('model_b_best.pkl')

with open('model_a_features.json', 'r') as f:
    model_a_features = json.load(f)

with open('model_b_features.json', 'r') as f:
    model_b_features = json.load(f)

print("✅ Models loaded successfully!")

# ── Label mappings ────────────────────────────────────────────
RISK_LABELS  = {0: 'Low', 1: 'Medium', 2: 'High'}
CLAIM_LABELS = {0: 'Paid', 1: 'Pending', 2: 'Rejected'}

# ── Create FastAPI app ────────────────────────────────────────
app = FastAPI(
    title="Hospital Risk Intelligence API",
    description="""
    Hospital Operations & Revenue Risk Intelligence Platform
    
    Two prediction endpoints:
    - /predict/risk  → Predicts visit risk (Low/Medium/High)
    - /predict/claim → Predicts claim outcome (Paid/Pending/Rejected)
    
    Built for IITM Capstone Project
    """,
    version="1.0.0"
)

# ── Input schemas ─────────────────────────────────────────────
class VisitRiskInput(BaseModel):
    """
    Input data for Visit Risk prediction (Model A)
    Send these details about a hospital visit
    and get back a risk score prediction.
    """
    age                     : int
    gender                  : str       # M or F
    chronic_flag            : int       # 0 or 1
    department              : str       # Cardiology, ICU etc
    visit_type              : str       # OPD, ER, ICU
    length_of_stay_hours    : float
    billed_amount           : float
    insurance_provider      : str
    city                    : str
    doctor_id               : int
    visit_month             : Optional[int]   = 6
    visit_quarter           : Optional[int]   = 2
    is_weekend              : Optional[int]   = 0
    days_since_registration : Optional[int]   = 100
    chronic_flag            : Optional[int]   = 0
    is_high_risk_age        : Optional[int]   = 0
    is_icu_visit            : Optional[int]   = 0
    is_er_visit             : Optional[int]   = 0
    is_high_bill            : Optional[int]   = 0
    is_long_stay            : Optional[int]   = 0
    patient_visit_count     : Optional[int]   = 1
    patient_avg_los         : Optional[float] = 10.0

class ClaimOutcomeInput(BaseModel):
    """
    Input data for Claim Outcome prediction (Model B)
    Send these billing details and get back
    a prediction of Paid/Pending/Rejected.
    """
    billed_amount           : float
    age                     : int
    chronic_flag            : int
    visit_type              : str
    department              : str
    insurance_provider      : str
    length_of_stay_hours    : float
    risk_score_encoded      : Optional[int]   = 1
    is_high_bill            : Optional[int]   = 0
    is_long_stay            : Optional[int]   = 0
    is_icu_visit            : Optional[int]   = 0
    is_er_visit             : Optional[int]   = 0
    is_high_risk_age        : Optional[int]   = 0
    billing_delay_days      : Optional[int]   = 5
    patient_visit_count     : Optional[int]   = 1
    patient_avg_bill        : Optional[float] = 25000.0
    provider_rejection_rate : Optional[float] = 0.15
    realisation_ratio       : Optional[float] = 0.85

# ── Helper: build feature vector ─────────────────────────────
def build_feature_vector(input_dict, feature_list):
    """
    Converts input data into the exact feature vector
    the model expects. Missing features are filled with 0.
    """
    # One-hot encode department
    dept_cols = [
        'dept_Cardiology', 'dept_General',
        'dept_ICU', 'dept_Neurology',
        'dept_Orthopedics', 'dept_ER'
    ]
    for col in dept_cols:
        dept_name = col.replace('dept_', '')
        input_dict[col] = (
            1 if input_dict.get('department')
            == dept_name else 0
        )

    # One-hot encode city
    city_cols = [
        'city_Bangalore', 'city_Chennai',
        'city_Hyderabad', 'city_Mumbai',
        'city_Pune'
    ]
    for col in city_cols:
        city_name = col.replace('city_', '')
        input_dict[col] = (
            1 if input_dict.get('city')
            == city_name else 0
        )

    # One-hot encode insurance
    ins_cols = [
        'ins_CareOne', 'ins_HealthPlus',
        'ins_MediCareX', 'ins_SecureLife'
    ]
    for col in ins_cols:
        ins_name = col.replace('ins_', '')
        input_dict[col] = (
            1 if input_dict.get('insurance_provider')
            == ins_name else 0
        )

    # Encode gender
    input_dict['gender_encoded'] = (
        1 if input_dict.get('gender') == 'F' else 0
    )

    # Encode visit type
    visit_map = {'OPD': 0, 'ER': 1, 'ICU': 2}
    input_dict['visit_type_encoded'] = visit_map.get(
        input_dict.get('visit_type', 'OPD'), 0
    )

    # Auto-calculate derived features
    input_dict['is_high_risk_age'] = (
        1 if input_dict.get('age', 0) >= 60 else 0
    )
    input_dict['chronic_high_risk'] = (
        1 if (input_dict.get('chronic_flag', 0) == 1
              and input_dict.get('is_high_risk_age') == 1)
        else 0
    )
    input_dict['is_icu_visit'] = (
        1 if input_dict.get('visit_type') == 'ICU' else 0
    )
    input_dict['is_er_visit'] = (
        1 if input_dict.get('visit_type') == 'ER' else 0
    )

    # Build final vector in correct order
    vector = []
    for feat in feature_list:
        vector.append(float(input_dict.get(feat, 0)))

    return np.array(vector).reshape(1, -1)

# ── LOG predictions ───────────────────────────────────────────
prediction_log = []
# ============================================================
# Audit Log Configuration
# ============================================================

AUDIT_LOG_FILE = "audit_log.csv"

# Create audit log if it doesn't exist
if not os.path.exists(AUDIT_LOG_FILE):

    audit_df = pd.DataFrame(columns=[
        "timestamp",
        "endpoint",
        "prediction",
        "confidence"
    ])

    audit_df.to_csv(
        AUDIT_LOG_FILE,
        index=False
    )

def log_prediction(model, input_data,
                   prediction, confidence):
    prediction_log.append({
        'timestamp' : datetime.now().isoformat(),
        'model'     : model,
        'prediction': prediction,
        'confidence': confidence,
        'input'     : input_data
    })
    import os

def save_audit_log(endpoint,prediction_type, prediction, confidence):
    """
    Save each prediction to audit_log.csv
    """

    filename = "audit_log.csv"

    row = {
        "timestamp": datetime.now().isoformat(),
        "prediction_type": prediction_type,
        "prediction": prediction,
        "confidence": round(confidence * 100, 2)
    }

    df = pd.DataFrame([row])

    if os.path.exists(filename):
        df.to_csv(filename, mode="a", header=False, index=False)
    else:
        df.to_csv(filename, index=False)

    new_record = pd.DataFrame([{
        "timestamp": datetime.now().isoformat(),
        "endpoint": endpoint,
        "prediction": prediction,
        "confidence": round(confidence * 100, 2)
    }])

    new_record.to_csv(
        AUDIT_LOG_FILE,
        mode="a",
        header=False,
        index=False
    )

# ═══════════════════════════════════════════════════════
# API ENDPOINTS
# ═══════════════════════════════════════════════════════

# ── Root endpoint ─────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "message"    : "Hospital Risk Intelligence API",
        "status"     : "running",
        "version"    : "1.0.0",
        "endpoints"  : {
            "health"      : "/health",
            "predict_risk": "/predict/risk",
            "predict_claim": "/predict/claim",
            "model_info"  : "/model/info",
            "docs"        : "/docs"
        }
    }

# ── Health check ──────────────────────────────────────────────
@app.get("/health")
def health_check():
    return {
        "status"          : "healthy",
        "timestamp"       : datetime.now().isoformat(),
        "model_a_loaded"  : model_a is not None,
        "model_b_loaded"  : model_b is not None,
        "model_a_type"    : type(model_a).__name__,
        "model_b_type"    : type(model_b).__name__,
        "total_predictions": len(prediction_log)
    }

# ── Model info ────────────────────────────────────────────────
@app.get("/model/info")
def model_info():
    return {
        "model_a": {
            "name"       : "Visit Risk Classifier",
            "type"       : type(model_a).__name__,
            "task"       : "3-class classification",
            "classes"    : ["Low", "Medium", "High"],
            "features"   : len(model_a_features),
            "use_case"   : "Clinical triage support"
        },
        "model_b": {
            "name"       : "Claim Outcome Classifier",
            "type"       : type(model_b).__name__,
            "task"       : "3-class classification",
            "classes"    : ["Paid", "Pending", "Rejected"],
            "features"   : len(model_b_features),
            "use_case"   : "Revenue protection"
        }
    }

# ── Predict Visit Risk (Model A) ──────────────────────────────
@app.post("/predict/risk")
def predict_risk(data: VisitRiskInput):
    """
    Predict the risk level of a hospital visit.

    Input  : Patient and visit details
    Output : Risk prediction (Low / Medium / High)
             with confidence scores
    """
    try:
        global total_requests
        global risk_predictions

        total_requests += 1
        risk_predictions += 1
        # Convert input to dict
        input_dict = data.dict()

        # Build feature vector
        features = build_feature_vector(
            input_dict, model_a_features
        )

        # Get prediction
        prediction     = model_a.predict(features)[0]
        probabilities  = model_a.predict_proba(features)[0]
        risk_label     = RISK_LABELS[int(prediction)]
        confidence     = float(max(probabilities))

        # Log prediction
        log_prediction(
            'model_a', input_dict,
            risk_label, confidence
        )

        save_audit_log(
            "risk",
            risk_label,
            confidence
        )

        # Build response
        response = {
            "prediction"   : risk_label,
            "confidence"   : round(confidence * 100, 2),
            "probabilities": {
                "Low"   : round(float(probabilities[0])*100, 2),
                "Medium": round(float(probabilities[1])*100, 2),
                "High"  : round(float(probabilities[2])*100, 2)
            },
            "clinical_action": {
                "Low"   : "Routine care — standard protocol",
                "Medium": "Monitor closely — review in 2 hours",
                "High"  : "Immediate attention — escalate now"
            }[risk_label],
            "timestamp": datetime.now().isoformat()
        }
        return response

    except Exception as e:
        global total_errors
        total_errors += 1

        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )

         
# ── Predict Claim Outcome (Model B) ──────────────────────────
@app.post("/predict/claim")
def predict_claim(data: ClaimOutcomeInput):
    """
    Predict the outcome of an insurance claim.

    Input  : Billing and visit details
    Output : Claim prediction (Paid / Pending / Rejected)
             with confidence and recommended action
    """
    try:

        global total_requests
        global claim_predictions

        total_requests += 1
        claim_predictions += 1
        input_dict = data.dict()

        features = build_feature_vector(
            input_dict, model_b_features
        )

        prediction    = model_b.predict(features)[0]
        probabilities = model_b.predict_proba(features)[0]
        claim_label   = CLAIM_LABELS[int(prediction)]
        confidence    = float(max(probabilities))

        log_prediction(
            'model_b', input_dict,
            claim_label, confidence
        )
        save_audit_log(
    "claim",
    claim_label,
    confidence
    )

        response = {
            "prediction"   : claim_label,
            "confidence"   : round(confidence * 100, 2),
            "probabilities": {
                "Paid"    : round(
                    float(probabilities[0])*100, 2
                ),
                "Pending" : round(
                    float(probabilities[1])*100, 2
                ),
                "Rejected": round(
                    float(probabilities[2])*100, 2
                )
            },
            "revenue_risk" : {
                "billed_amount": data.billed_amount,
                "at_risk"      : claim_label == "Rejected",
                "action_needed": claim_label != "Paid"
            },
            "recommended_action": {
                "Paid"    : "Claim likely approved — submit normally",
                "Pending" : "Review documentation before submission",
                "Rejected": "HIGH RISK — review billing codes and escalate to insurance liaison team"
            }[claim_label],
            "timestamp": datetime.now().isoformat()
        }
        return response

    except Exception as e:
        global total_errors
        total_errors += 1

        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )
    

@app.get("/predictions/history")
def get_history():
    return {
        "total_predictions": len(prediction_log),
        "recent_10": prediction_log[-10:]
    }

@app.get("/monitor")
def monitor():

    uptime = datetime.now() - api_start_time

    return {
        "api_status": "Running",
        "uptime": str(uptime).split(".")[0],

        "requests": {
            "total_requests": total_requests,
            "risk_predictions": risk_predictions,
            "claim_predictions": claim_predictions,
            "errors": total_errors
        },

        "models": {
            "model_a_loaded": model_a is not None,
            "model_b_loaded": model_b is not None
        },

        "server_time": datetime.now().isoformat()
    }
    return {
        "total_predictions": len(prediction_log),
        "recent_10"        : prediction_log[-10:]
    }

# ── Run the API ───────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
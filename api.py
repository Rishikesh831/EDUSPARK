"""
FastAPI application for EduSpark skill recommendation system.
This API provides endpoints to predict micro-credentials based on student data.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List
import joblib
import numpy as np
import pandas as pd
import os

# Initialize FastAPI app
app = FastAPI(
    title="EduSpark API",
    description="API for predicting skill recommendations using trained XGBoost models",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
try:
    model1 = joblib.load(os.path.join(MODEL_DIR, 'model1.joblib'))
    model2 = joblib.load(os.path.join(MODEL_DIR, 'model2.joblib'))
    model3 = joblib.load(os.path.join(MODEL_DIR, 'model3.joblib'))
except FileNotFoundError as e:
    raise RuntimeError(f"Model files not found: {e}")

# Define input schema based on the feature set from the notebook
class StudentProfile(BaseModel):
    """Student profile for prediction"""
    current_skills_count: int = Field(..., ge=0, description="Number of current skills")
    consistency_level: int = Field(..., ge=0, le=10, description="Consistency level (0-10)")
    gpa: float = Field(..., ge=0, le=10, description="GPA (0-10)")
    target_company_type: int = Field(..., description="Encoded company type (0=Product, 1=Service)")
    weak_dsa: int = Field(..., ge=0, description="DSA weakness score")
    weak_cs_core: int = Field(..., ge=0, description="CS core weakness score")
    weak_dev: int = Field(..., ge=0, description="Development weakness score")
    weak_sql: int = Field(..., ge=0, description="SQL weakness score")
    weak_git: int = Field(..., ge=0, description="Git weakness score")
    weak_aptitude: int = Field(..., ge=0, description="Aptitude weakness score")
    weak_english: int = Field(..., ge=0, description="English weakness score")
    time_dsa: int = Field(..., ge=0, description="Time allocated to DSA")
    time_cs_core: int = Field(..., ge=0, description="Time allocated to CS core")
    time_dev: int = Field(..., ge=0, description="Time allocated to development")
    time_sql: int = Field(..., ge=0, description="Time allocated to SQL")
    time_git: int = Field(..., ge=0, description="Time allocated to Git")
    time_aptitude: int = Field(..., ge=0, description="Time allocated to aptitude")
    time_english: int = Field(..., ge=0, description="Time allocated to English")
    learning_speed: float = Field(..., ge=0, description="Learning speed (skill_level * daily_time)")
    knowledge: float = Field(..., ge=0, description="Knowledge score (consistency * year)")


class PredictionResponse(BaseModel):
    """Response model for predictions"""
    micro_credential_1: str = Field(..., description="Predicted micro-credential 1")
    micro_credential_2: str = Field(..., description="Predicted micro-credential 2")
    micro_credential_3: str = Field(..., description="Predicted micro-credential 3")
    confidence: dict = Field(..., description="Confidence scores for each prediction")


# Mapping for micro-credentials (classes)
MICRO_CREDENTIALS = {
    "Arrays Basics": 0,
    "Git Basics": 1,
    "HTML Basics": 2,
    "OS - Processes": 3,
    "Percentages": 4,
    "SQL Basics": 5,
    "Vocabulary Basics": 6,
}

# Reverse mapping for predictions
REVERSE_MICRO_CREDENTIALS = {v: k for k, v in MICRO_CREDENTIALS.items()}


@app.get("/", tags=["Health"])
async def root():
    """Root endpoint"""
    return {
        "message": "EduSpark API is running",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "health": "/health",
            "docs": "/docs"
        }
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": True,
        "model1": "Available",
        "model2": "Available",
        "model3": "Available"
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict(student: StudentProfile):
    """
    Predict micro-credentials for a student based on their profile.
    
    The prediction uses a three-stage cascading model:
    - Model 1 predicts micro_credential_1
    - Model 2 uses Model 1's prediction + student features to predict micro_credential_2
    - Model 3 uses Model 1 & 2's predictions + student features to predict micro_credential_3
    """
    try:
        # Prepare features for Model 1 (20 features based on training data)
        # Create feature vector
        X = np.array([[
            student.current_skills_count,
            student.consistency_level,
            student.gpa,
            student.target_company_type,
            student.weak_dsa,
            student.weak_cs_core,
            student.weak_dev,
            student.weak_sql,
            student.weak_git,
            student.weak_aptitude,
            student.weak_english,
            student.time_dsa,
            student.time_cs_core,
            student.time_dev,
            student.time_sql,
            student.time_git,
            student.time_aptitude,
            student.time_english,
            student.learning_speed,
            student.knowledge,
        ]])
        
        # Prediction Stage 1: Model 1
        pred_micro1 = model1.predict(X)[0]
        pred_micro1_proba = model1.predict_proba(X)[0]
        
        # Prepare features for Model 2 (includes Model 1 prediction)
        X_with_pred1 = np.concatenate([X, [[pred_micro1]]], axis=1)
        
        # Prediction Stage 2: Model 2
        pred_micro2 = model2.predict(X_with_pred1)[0]
        pred_micro2_proba = model2.predict_proba(X_with_pred1)[0]
        
        # Prepare features for Model 3 (includes Model 1 and 2 predictions)
        X_with_pred12 = np.concatenate([X, [[pred_micro1, pred_micro2]]], axis=1)
        
        # Prediction Stage 3: Model 3
        pred_micro3 = model3.predict(X_with_pred12)[0]
        pred_micro3_proba = model3.predict_proba(X_with_pred12)[0]
        
        # Convert predictions to micro-credential names
        micro1_name = REVERSE_MICRO_CREDENTIALS.get(int(pred_micro1), f"Skill_{int(pred_micro1)}")
        micro2_name = REVERSE_MICRO_CREDENTIALS.get(int(pred_micro2), f"Skill_{int(pred_micro2)}")
        micro3_name = REVERSE_MICRO_CREDENTIALS.get(int(pred_micro3), f"Skill_{int(pred_micro3)}")
        
        return PredictionResponse(
            micro_credential_1=micro1_name,
            micro_credential_2=micro2_name,
            micro_credential_3=micro3_name,
            confidence={
                "micro_credential_1": float(max(pred_micro1_proba)),
                "micro_credential_2": float(max(pred_micro2_proba)),
                "micro_credential_3": float(max(pred_micro3_proba)),
            }
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/batch-predict", tags=["Predictions"])
async def batch_predict(students: List[StudentProfile]):
    """
    Predict micro-credentials for multiple students at once.
    """
    predictions = []
    for student in students:
        try:
            prediction = await predict(student)
            predictions.append(prediction)
        except Exception as e:
            predictions.append({"error": str(e)})
    
    return {"predictions": predictions, "total": len(predictions)}


@app.get("/micro-credentials", tags=["Reference"])
async def get_micro_credentials():
    """Get the list of available micro-credentials"""
    return {
        "micro_credentials": list(MICRO_CREDENTIALS.keys()),
        "mapping": REVERSE_MICRO_CREDENTIALS
    }


if __name__ == "__main__":
    import uvicorn, os
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))

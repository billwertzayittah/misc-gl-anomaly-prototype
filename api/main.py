"""
FastAPI Endpoint for Transaction Scoring

Provides /score endpoint for real-time transaction risk scoring.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List, Dict
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.preprocessing import TransactionPreprocessor
from src.models import AnomalyDetector
from src.scoring import RiskScorer
from src.explainability import ExplanationGenerator

app = FastAPI(
    title="Financial Anomaly Detection API",
    description="Unsupervised anomaly detection for ERP transactions",
    version="1.0.0"
)

# Global variables for loaded models
preprocessor = None
detector = None
scorer = None
explainer = None
training_data = None


class TransactionRequest(BaseModel):
    """Request model for transaction scoring."""
    transaction_id: str
    transaction_date: str
    amount: float = Field(..., gt=0)
    debit_credit_flag: str = Field(..., pattern="^(D|C)$")
    gl_account: str
    cost_center: Optional[str] = None
    transaction_source: str
    journal_source: str
    description: str
    batch_id: Optional[str] = None
    created_by: Optional[str] = None
    created_at: Optional[str] = None


class TransactionResponse(BaseModel):
    """Response model for transaction scoring."""
    transaction_id: str
    risk_score: float
    explanation: str
    model_scores: Dict[str, float]
    rule_flags: Dict[str, bool]


@app.on_event("startup")
async def startup_event():
    """Load models and training data on startup."""
    global preprocessor, detector, scorer, explainer, training_data
    
    try:
        # Load training data
        data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'synthetic_transactions.csv')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Training data not found at {data_path}. Please generate data first.")
        
        training_data = pd.read_csv(data_path)
        
        # Initialize components
        preprocessor = TransactionPreprocessor()
        df_processed, X = preprocessor.fit_transform(training_data)
        
        # Train detector
        detector = AnomalyDetector()
        detector.fit(X, contamination=0.1)
        
        # Initialize scorer and explainer
        scorer = RiskScorer()
        explainer = ExplanationGenerator()
        
        print("Models loaded successfully")
        
    except Exception as e:
        print(f"Error loading models: {e}")
        raise


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Financial Anomaly Detection API",
        "version": "1.0.0",
        "endpoints": {
            "/score": "POST - Score a single transaction",
            "/health": "GET - Health check"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    if detector is None or preprocessor is None:
        return {"status": "unhealthy", "message": "Models not loaded"}
    return {"status": "healthy", "message": "API is ready"}


@app.post("/score", response_model=TransactionResponse)
async def score_transaction(request: TransactionRequest):
    """
    Score a single transaction for anomaly risk.
    
    Args:
        request: Transaction data
    
    Returns:
        Risk score and explanation
    """
    if detector is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Models not loaded. Please wait for startup.")
    
    try:
        # Convert request to DataFrame (single row)
        transaction_dict = request.dict()
        df_single = pd.DataFrame([transaction_dict])
        
        # Preprocess
        df_processed, X = preprocessor.transform(df_single)
        
        # Get model scores
        model_scores = detector.predict_scores(X)
        
        # Calculate rule-based signals
        rule_signals = scorer.calculate_rule_based_signals(df_processed)
        
        # Calculate final risk score
        risk_scores, detailed_signals = scorer.calculate_final_risk_scores(
            model_scores, rule_signals, df_processed
        )
        
        risk_score = float(risk_scores[0])
        
        # Generate explanation
        row = df_processed.iloc[0]
        signals_row = detailed_signals.iloc[0]
        explanation = explainer.generate_explanation(row, signals_row, risk_score)
        
        # Extract model scores
        model_scores_dict = {
            'isolation_forest': float(model_scores['isolation_forest'][0] * 100),
            'autoencoder': float(model_scores['autoencoder'][0] * 100),
            'z_score': float(model_scores['z_score'][0] * 100),
        }
        
        # Extract rule flags
        rule_flags = {}
        for rule_col in scorer.rule_descriptions.keys():
            if rule_col in rule_signals.columns:
                rule_flags[rule_col] = bool(rule_signals[rule_col].iloc[0] > 0)
        
        return TransactionResponse(
            transaction_id=request.transaction_id,
            risk_score=risk_score,
            explanation=explanation,
            model_scores=model_scores_dict,
            rule_flags=rule_flags
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing transaction: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)



"""
FastAPI endpoint for comparable property ranking.
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from explainability.explain import generate_scorecard, load_model_and_feature_names


# Request/Response schemas
class PropertyFeatures(BaseModel):
    sqft: float
    bedrooms: int
    bathrooms: float
    condition_grade: int
    quality_grade: int
    has_garage: bool
    has_pool: bool
    latitude: float
    longitude: float


class CandidateComparable(BaseModel):
    id: str
    sqft: float
    bedrooms: int
    bathrooms: float
    sale_price: float
    days_since_sale: int
    distance_miles: float
    condition_grade: int
    quality_grade: int
    has_garage: bool
    has_pool: bool


class RankCompsRequest(BaseModel):
    subject: PropertyFeatures
    candidates: List[CandidateComparable]


class RankCompsResponse(BaseModel):
    ranked_candidates: List[Dict[str, Any]]


# Initialize FastAPI app
app = FastAPI(
    title="Automax Comp Ranker API",
    description="Comparable property ranking with explainability",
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

# Global model and feature names
MODEL = None
FEATURE_NAMES = None


@app.on_event("startup")
async def load_model():
    """
    Load the trained model on startup.
    """
    global MODEL, FEATURE_NAMES
    
    project_root = Path(__file__).parent.parent
    model_path = project_root / "model" / "comp_ranker.pkl"
    
    if model_path.exists():
        try:
            MODEL, FEATURE_NAMES = load_model_and_feature_names(model_path)
            print(f"✓ Model loaded from {model_path}")
            print(f"✓ Features: {FEATURE_NAMES}")
        except Exception as e:
            print(f"✗ Error loading model: {e}")
    else:
        print(f"✗ Model not found at {model_path}")
        print("  Run `python model/train.py` first")


@app.get("/health")
async def health_check():
    """
    Health check endpoint.
    """
    model_status = "ready" if MODEL is not None else "not_ready"
    return {
        "status": "ok",
        "model": model_status
    }


@app.post("/rank-comps", response_model=RankCompsResponse)
async def rank_comps(request: RankCompsRequest):
    """
    Rank comparable properties for a subject property.
    
    Args:
        request: RankCompsRequest containing subject and candidate properties
        
    Returns:
        Ranked candidates with SHAP-based explanations
    """
    
    if MODEL is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run model/train.py first."
        )
    
    try:
        # Convert candidates to DataFrame with calculated features
        candidates_data = []
        
        for candidate in request.candidates:
            # Calculate features relative to subject
            sqft_delta = abs(request.subject.sqft - candidate.sqft)
            sqft_pct_diff = sqft_delta / max(request.subject.sqft, 1)
            bedroom_delta = abs(request.subject.bedrooms - candidate.bedrooms)
            bathroom_delta = abs(request.subject.bathrooms - candidate.bathrooms)
            condition_delta = abs(request.subject.condition_grade - candidate.condition_grade)
            quality_delta = abs(request.subject.quality_grade - candidate.quality_grade)
            garage_match = 1 if request.subject.has_garage == candidate.has_garage else 0
            pool_match = 1 if request.subject.has_pool == candidate.has_pool else 0
            price_per_sqft = candidate.sale_price / max(candidate.sqft, 1)
            
            candidates_data.append({
                'id': candidate.id,
                'sqft_delta': sqft_delta,
                'sqft_pct_diff': sqft_pct_diff,
                'bedroom_delta': bedroom_delta,
                'bathroom_delta': bathroom_delta,
                'days_since_sale': candidate.days_since_sale,
                'distance_miles': candidate.distance_miles,
                'condition_delta': condition_delta,
                'quality_delta': quality_delta,
                'garage_match': garage_match,
                'pool_match': pool_match,
                'price_per_sqft': price_per_sqft,
                'candidate_sqft': candidate.sqft,
                'candidate_bedrooms': candidate.bedrooms,
                'candidate_bathrooms': candidate.bathrooms,
                'candidate_sale_price': candidate.sale_price,
                'candidate_condition': candidate.condition_grade,
                'candidate_quality': candidate.quality_grade,
                'candidate_has_garage': candidate.has_garage,
                'candidate_has_pool': candidate.has_pool,
            })
        
        candidate_df = pd.DataFrame(candidates_data)
        
        # Generate scorecards
        subject_features = {
            'sqft': request.subject.sqft,
            'bedrooms': request.subject.bedrooms,
            'bathrooms': request.subject.bathrooms,
            'condition_grade': request.subject.condition_grade,
            'quality_grade': request.subject.quality_grade,
            'has_garage': request.subject.has_garage,
            'has_pool': request.subject.has_pool,
        }
        
        scorecards = generate_scorecard(
            MODEL,
            subject_features,
            candidate_df,
            FEATURE_NAMES
        )
        
        # Sort by rank
        scorecards = sorted(scorecards, key=lambda x: x['rank'])
        
        return RankCompsResponse(ranked_candidates=scorecards)
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error ranking comparables: {str(e)}"
        )


@app.post("/batch-rank-comps")
async def batch_rank_comps(requests: List[RankCompsRequest]):
    """
    Rank comparables for multiple properties in a batch.
    """
    results = []
    
    for req in requests:
        result = await rank_comps(req)
        results.append(result)
    
    return {"results": results}


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )

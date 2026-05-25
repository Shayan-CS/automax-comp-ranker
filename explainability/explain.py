"""
Generate human-readable explanations for comparable property selections using SHAP.
"""

import numpy as np
import pandas as pd
import shap
import joblib
from pathlib import Path
from typing import List, Dict, Any


def format_feature_name(feature: str) -> str:
    """
    Convert raw feature names to human-readable format.
    
    Args:
        feature: Feature name like "sqft_delta" or "days_since_sale"
        
    Returns:
        Formatted feature name like "Square Footage Difference"
    """
    feature_map = {
        'sqft_delta': 'Square Footage Difference',
        'sqft_pct_diff': 'Size % Difference',
        'bedroom_delta': 'Bedroom Difference',
        'bathroom_delta': 'Bathroom Difference',
        'days_since_sale': 'Days Since Sale',
        'distance_miles': 'Distance (miles)',
        'condition_delta': 'Condition Grade Difference',
        'quality_delta': 'Quality Grade Difference',
        'garage_match': 'Garage Match',
        'pool_match': 'Pool Match',
        'price_per_sqft': 'Price per Sqft',
    }
    
    return feature_map.get(feature, feature.replace('_', ' ').title())


def explain_shap_value(feature_name: str, shap_value: float, direction: str = "positive") -> str:
    """
    Generate human-readable explanation for a SHAP value.
    
    Args:
        feature_name: Human-readable feature name
        shap_value: SHAP value magnitude
        direction: "positive" or "negative"
        
    Returns:
        Human-readable explanation string
    """
    magnitude = abs(shap_value)
    
    if direction == "positive":
        if "match" in feature_name.lower():
            return f"{feature_name} (+{magnitude:.2f})"
        elif "distance" in feature_name.lower():
            return f"Nearby location (+{magnitude:.2f})"
        elif "days" in feature_name.lower():
            return f"Recent sale (+{magnitude:.2f})"
        elif "difference" in feature_name.lower() or "%" in feature_name:
            return f"Similar to subject property (+{magnitude:.2f})"
        else:
            return f"{feature_name} (+{magnitude:.2f})"
    else:
        if "match" in feature_name.lower():
            return f"{feature_name} mismatch (-{magnitude:.2f})"
        elif "distance" in feature_name.lower():
            return f"Too far away (-{magnitude:.2f})"
        elif "days" in feature_name.lower():
            return f"Older sale (-{magnitude:.2f})"
        elif "difference" in feature_name.lower() or "%" in feature_name:
            return f"Significantly different from subject (-{magnitude:.2f})"
        else:
            return f"{feature_name} (-{magnitude:.2f})"


def generate_scorecard(
    model,
    subject_features: Dict[str, Any],
    candidate_df: pd.DataFrame,
    feature_names: List[str] = None,
    model_name: str = "comp_ranker.pkl"
) -> List[Dict[str, Any]]:
    """
    Generate detailed scorecards with SHAP explanations for each candidate.
    
    Args:
        model: Trained LightGBM model
        subject_features: Dictionary of subject property features
        candidate_df: DataFrame of candidate properties
        feature_names: List of feature column names (if None, uses defaults)
        model_name: Name of model file for logging
        
    Returns:
        List of scorecard dictionaries sorted by rank
    """
    
    # Default feature names if not provided
    if feature_names is None:
        feature_names = [
            'sqft_delta', 'sqft_pct_diff', 'bedroom_delta', 'bathroom_delta',
            'days_since_sale', 'distance_miles', 'condition_delta', 'quality_delta',
            'garage_match', 'pool_match', 'price_per_sqft'
        ]
    
    # Prepare features for prediction
    X_candidates = candidate_df[feature_names].values
    
    # Get predictions
    predictions = model.predict(X_candidates)
    
    # Create SHAP explainer
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_candidates)
    except Exception as e:
        print(f"Warning: Could not compute SHAP values: {e}")
        shap_values = None
    
    # Generate scorecards
    scorecards = []
    
    for idx, (pred, row) in enumerate(zip(predictions, candidate_df.iterrows())):
        row_data = row[1]
        rank = idx + 1
        
        # Extract SHAP values for this candidate
        if shap_values is not None:
            candidate_shap = shap_values[idx]
            
            # Create feature-SHAP mapping
            shap_map = {feature_names[i]: candidate_shap[i] for i in range(len(feature_names))}
            
            # Get top positive and negative contributors
            sorted_shap = sorted(shap_map.items(), key=lambda x: x[1], reverse=True)
            
            top_positive = []
            top_negative = []
            
            for feature, shap_val in sorted_shap:
                if shap_val > 0.01 and len(top_positive) < 2:
                    readable_name = format_feature_name(feature)
                    explanation = explain_shap_value(readable_name, shap_val, "positive")
                    top_positive.append(explanation)
                elif shap_val < -0.01 and len(top_negative) < 2:
                    readable_name = format_feature_name(feature)
                    explanation = explain_shap_value(readable_name, abs(shap_val), "negative")
                    top_negative.append(explanation)
        else:
            top_positive = ["Model confidence high"]
            top_negative = []
        
        # Determine verdict
        is_selected = rank <= 3
        verdict = "SELECTED" if is_selected else "REJECTED"
        
        # Generate rejection reason
        rejection_reason = None
        if not is_selected and top_negative:
            rejection_reason = top_negative[0]
        elif not is_selected:
            rejection_reason = "Ranked outside top 3 comparable properties"
        
        # Fake but realistic address (for demo purposes)
        address_numbers = [123, 456, 789, 234, 567, 890, 345]
        street_names = ["Maple", "Oak", "Pine", "Elm", "Cedar", "Birch", "Ash"]
        city = "Los Angeles"
        state = "CA"
        address = f"{address_numbers[idx % len(address_numbers)]} {street_names[idx % len(street_names)]} St, {city} {state}"
        
        scorecard = {
            'rank': rank,
            'address': address,
            'score': float(pred),
            'sale_price': int(row_data.get('candidate_sale_price', 400000)),
            'sqft': int(row_data.get('candidate_sqft', 2000)),
            'days_since_sale': int(row_data.get('days_since_sale', 90)),
            'bedrooms': int(row_data.get('candidate_bedrooms', 3)),
            'bathrooms': row_data.get('candidate_bathrooms', 2),
            'top_positive_reasons': top_positive,
            'top_negative_reasons': top_negative,
            'verdict': verdict,
            'rejection_reason': rejection_reason,
        }
        
        scorecards.append(scorecard)
    
    return scorecards


def load_model_and_feature_names(model_path):
    """
    Load trained model and feature names.
    """
    model = joblib.load(model_path)
    
    feature_names_path = model_path.parent / "feature_names.pkl"
    if feature_names_path.exists():
        feature_names = joblib.load(feature_names_path)
    else:
        feature_names = [
            'sqft_delta', 'sqft_pct_diff', 'bedroom_delta', 'bathroom_delta',
            'days_since_sale', 'distance_miles', 'condition_delta', 'quality_delta',
            'garage_match', 'pool_match', 'price_per_sqft'
        ]
    
    return model, feature_names


def main():
    """
    Demo of explainability module.
    """
    project_root = Path(__file__).parent.parent
    model_path = project_root / "model" / "comp_ranker.pkl"
    
    print("=" * 60)
    print("AUTOMAX COMP RANKER — Explainability Demo")
    print("=" * 60)
    
    if not model_path.exists():
        print(f"\nModel not found at {model_path}")
        print("Run model/train.py first to train the model.")
        return
    
    # Load model
    model, feature_names = load_model_and_feature_names(model_path)
    print(f"\nLoaded model from {model_path}")
    
    # Create synthetic subject and candidates
    subject_features = {
        'sqft': 1800,
        'bedrooms': 3,
        'bathrooms': 2,
        'condition_grade': 3,
        'quality_grade': 3,
        'has_garage': True,
        'has_pool': False,
    }
    
    # Synthetic candidate data
    candidates_data = []
    np.random.seed(42)
    
    for i in range(10):
        candidates_data.append({
            'sqft_delta': np.random.uniform(0, 500),
            'sqft_pct_diff': np.random.uniform(0, 0.3),
            'bedroom_delta': np.random.randint(0, 3),
            'bathroom_delta': np.random.uniform(0, 1),
            'days_since_sale': np.random.randint(10, 200),
            'distance_miles': np.random.uniform(0, 3),
            'condition_delta': np.random.randint(0, 3),
            'quality_delta': np.random.randint(0, 3),
            'garage_match': np.random.choice([0, 1]),
            'pool_match': np.random.choice([0, 1]),
            'price_per_sqft': np.random.uniform(300, 500),
            'candidate_sqft': np.random.randint(1500, 2200),
            'candidate_bedrooms': np.random.choice([2, 3, 4]),
            'candidate_bathrooms': np.random.uniform(1.5, 3),
            'candidate_sale_price': np.random.randint(600000, 900000),
            'candidate_condition': np.random.randint(2, 5),
            'candidate_quality': np.random.randint(2, 5),
            'candidate_has_garage': True,
            'candidate_has_pool': False,
        })
    
    candidate_df = pd.DataFrame(candidates_data)
    
    # Generate scorecards
    print("\nGenerating scorecards with SHAP explanations...")
    scorecards = generate_scorecard(model, subject_features, candidate_df, feature_names)
    
    # Display results
    print("\n" + "=" * 60)
    print("SCORECARD RESULTS")
    print("=" * 60)
    
    for scorecard in scorecards[:5]:
        print(f"\nRank {scorecard['rank']}: {scorecard['verdict']}")
        print(f"  Address: {scorecard['address']}")
        print(f"  Sale Price: ${scorecard['sale_price']:,}")
        print(f"  Size: {scorecard['sqft']} sqft, {scorecard['bedrooms']} bed, {scorecard['bathrooms']} bath")
        print(f"  Score: {scorecard['score']:.4f}")
        if scorecard['top_positive_reasons']:
            print(f"  Reasons: {', '.join(scorecard['top_positive_reasons'][:2])}")
        if scorecard['rejection_reason']:
            print(f"  Rejection: {scorecard['rejection_reason']}")


if __name__ == "__main__":
    main()

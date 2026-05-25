"""
Feature engineering for comparable property ranking.
Creates training pairs from subject-candidate relationships.
"""

import pandas as pd
import numpy as np
from pathlib import Path


def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate great-circle distance between two points on Earth in miles.
    
    Args:
        lat1, lon1: Subject property coordinates
        lat2, lon2: Candidate property coordinates
        
    Returns:
        Distance in miles
    """
    R = 3959  # Earth radius in miles
    
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)
    
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    
    a = np.sin(dlat/2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    
    return R * c


def create_subject_candidate_pairs(df, subject_idx=None, seed=42):
    """
    Create training pairs: one subject property vs. candidate comps.
    
    Args:
        df: DataFrame with property data
        subject_idx: Index of subject property (if None, random)
        seed: Random seed for reproducibility
        
    Returns:
        DataFrame with features, labels, and group_id
    """
    np.random.seed(seed)
    
    if subject_idx is None:
        subject_idx = np.random.randint(0, len(df))
    
    subject = df.iloc[subject_idx].copy()
    
    # Get candidate properties within 10 miles
    candidates = []
    candidate_indices = []
    
    for idx, row in df.iterrows():
        if idx == subject_idx:
            continue
        
        # Calculate distance
        dist = haversine_distance(
            subject.get('latitude', 34.05),
            subject.get('longitude', -118.25),
            row.get('latitude', 34.05),
            row.get('longitude', -118.25)
        )
        
        if dist <= 10.0:
            candidates.append(row)
            candidate_indices.append(idx)
    
    if len(candidates) < 5:
        # If not enough candidates within 10 miles, expand search
        for idx, row in df.iterrows():
            if idx == subject_idx or idx in candidate_indices:
                continue
            
            dist = haversine_distance(
                subject.get('latitude', 34.05),
                subject.get('longitude', -118.25),
                row.get('latitude', 34.05),
                row.get('longitude', -118.25)
            )
            
            candidates.append(row)
            candidate_indices.append(idx)
            
            if len(candidates) >= 20:
                break
    
    if len(candidates) == 0:
        return pd.DataFrame()
    
    # Build feature matrix
    pairs_data = []
    
    for candidate in candidates:
        # Calculate distance if not already in candidate
        dist = haversine_distance(
            subject.get('latitude', 34.05),
            subject.get('longitude', -118.25),
            candidate.get('latitude', 34.05),
            candidate.get('longitude', -118.25)
        )
        
        sqft_delta = abs(subject.get('sqft', 2000) - candidate.get('sqft', 2000))
        subject_sqft = max(subject.get('sqft', 2000), 1)
        sqft_pct_diff = sqft_delta / subject_sqft
        
        bedroom_delta = abs(subject.get('bedrooms', 3) - candidate.get('bedrooms', 3))
        bathroom_delta = abs(subject.get('bathrooms', 2) - candidate.get('bathrooms', 2))
        
        days_since_sale = candidate.get('days_since_sale', 90)
        
        condition_delta = abs(subject.get('condition_grade', 3) - candidate.get('condition_grade', 3))
        quality_delta = abs(subject.get('quality_grade', 3) - candidate.get('quality_grade', 3))
        
        garage_match = 1 if subject.get('has_garage', True) == candidate.get('has_garage', True) else 0
        pool_match = 1 if subject.get('has_pool', False) == candidate.get('has_pool', False) else 0
        
        price_per_sqft = candidate.get('sale_price', 400000) / max(candidate.get('sqft', 2000), 1)
        
        # Label: good comp if all criteria met
        is_good_comp = (
            dist < 1.0 and
            days_since_sale < 180 and
            sqft_pct_diff < 0.20 and
            bedroom_delta <= 1
        )
        
        pairs_data.append({
            'group_id': subject_idx,
            'sqft_delta': sqft_delta,
            'sqft_pct_diff': sqft_pct_diff,
            'bedroom_delta': bedroom_delta,
            'bathroom_delta': bathroom_delta,
            'days_since_sale': days_since_sale,
            'distance_miles': dist,
            'condition_delta': condition_delta,
            'quality_delta': quality_delta,
            'garage_match': garage_match,
            'pool_match': pool_match,
            'price_per_sqft': price_per_sqft,
            'label': 1 if is_good_comp else 0,
            # Store original features for later reference
            'candidate_sqft': candidate.get('sqft', 2000),
            'candidate_bedrooms': candidate.get('bedrooms', 3),
            'candidate_bathrooms': candidate.get('bathrooms', 2),
            'candidate_sale_price': candidate.get('sale_price', 400000),
            'candidate_condition': candidate.get('condition_grade', 3),
            'candidate_quality': candidate.get('quality_grade', 3),
            'candidate_has_garage': candidate.get('has_garage', True),
            'candidate_has_pool': candidate.get('has_pool', False),
        })
    
    return pd.DataFrame(pairs_data)


def build_training_data(df, n_subjects=200, seed=42):
    """
    Build complete training dataset by creating pairs for multiple subjects.
    
    Args:
        df: DataFrame with all properties
        n_subjects: Number of subject properties to sample
        seed: Random seed for reproducibility
        
    Returns:
        Training DataFrame with all subject-candidate pairs
    """
    np.random.seed(seed)
    
    all_pairs = []
    subject_indices = np.random.choice(len(df), size=min(n_subjects, len(df)), replace=False)
    
    print(f"Building training data with {len(subject_indices)} subjects...")
    
    for i, subject_idx in enumerate(subject_indices):
        pairs = create_subject_candidate_pairs(df, subject_idx=subject_idx, seed=seed + i)
        
        if len(pairs) >= 5:  # Only keep groups with at least 5 candidates
            all_pairs.append(pairs)
        
        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(subject_indices)} subjects...")
    
    training_df = pd.concat(all_pairs, ignore_index=True)
    print(f"\nTraining dataset created: {len(training_df)} candidate pairs from {training_df['group_id'].nunique()} subjects")
    
    return training_df


def main():
    """
    Main entry point for feature engineering demonstration.
    """
    project_root = Path(__file__).parent.parent
    data_path = project_root / "data" / "housing_data.csv"
    
    print("=" * 60)
    print("AUTOMAX COMP RANKER — Feature Engineering")
    print("=" * 60)
    
    if not data_path.exists():
        print(f"Error: {data_path} not found. Run data/fetch_data.py first.")
        return
    
    df = pd.read_csv(data_path)
    print(f"\nLoaded {len(df)} properties from {data_path}")
    
    # Build training data
    training_data = build_training_data(df, n_subjects=50, seed=42)
    
    print("\nTraining data sample:")
    print(training_data.head(10))
    print("\nLabel distribution:")
    print(training_data['label'].value_counts())
    print("\nFeature statistics:")
    print(training_data.describe())


if __name__ == "__main__":
    main()

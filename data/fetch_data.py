"""
Download and parse housing market data from public sources.
Falls back to synthetic data if external sources are unavailable.
"""

import os
import pandas as pd
import numpy as np
import gzip
import urllib.request
from pathlib import Path


def fetch_redfin_data():
    """
    Attempt to download Redfin public market tracker data.
    Returns None if download fails.
    """
    url = "https://redfin-public-data.s3.us-west-2.amazonaws.com/redfin_market_tracker/redfin_data_center_market_tracker.tsv000.gz"
    try:
        print("Fetching Redfin data from public S3 bucket...")
        with urllib.request.urlopen(url, timeout=30) as response:
            with gzip.GzipFile(fileobj=response) as gz_file:
                df = pd.read_csv(gz_file, sep="\t", low_memory=False)
        
        print(f"Successfully fetched Redfin data: {df.shape[0]} rows")
        return df
    except Exception as e:
        print(f"Failed to fetch Redfin data: {e}")
        return None


def clean_redfin_data(df):
    """
    Clean and filter Redfin data to required columns.
    """
    required_cols = [
        'city', 'state', 'median_sale_price', 'median_ppsf',
        'homes_sold', 'median_dom', 'avg_sale_to_list', 'sold_above_list',
        'period_begin', 'period_end', 'property_type', 'region_type'
    ]
    
    # Filter to available columns
    available_cols = [col for col in required_cols if col in df.columns]
    df_clean = df[available_cols].copy()
    
    # Drop rows with missing values
    df_clean = df_clean.dropna()
    
    return df_clean


def generate_synthetic_housing_data(n_samples=5000):
    """
    Generate realistic synthetic housing data for California.
    Features correlate meaningfully to reflect real market dynamics.
    """
    np.random.seed(42)
    
    data = {
        'sale_price': np.random.normal(loc=650000, scale=300000, size=n_samples),
        'sqft': np.random.normal(loc=2000, scale=800, size=n_samples),
        'bedrooms': np.random.choice([1, 2, 3, 4, 5, 6], size=n_samples, p=[0.05, 0.15, 0.35, 0.30, 0.12, 0.03]),
        'bathrooms': np.random.choice([1, 1.5, 2, 2.5, 3, 4], size=n_samples, p=[0.08, 0.12, 0.35, 0.20, 0.20, 0.05]),
        'days_since_sale': np.random.randint(1, 730, size=n_samples),
        'distance_miles': np.random.exponential(scale=2.5, size=n_samples),
        'latitude': np.random.normal(loc=34.05, scale=0.5, size=n_samples),
        'longitude': np.random.normal(loc=-118.25, scale=0.5, size=n_samples),
        'zip_code': np.random.choice(['90210', '90001', '90210', '90057', '90028', '90011'], size=n_samples),
        'condition_grade': np.random.choice([1, 2, 3, 4, 5, 6], size=n_samples, p=[0.02, 0.08, 0.20, 0.35, 0.28, 0.07]),
        'quality_grade': np.random.choice([1, 2, 3, 4, 5, 6], size=n_samples, p=[0.02, 0.08, 0.20, 0.35, 0.28, 0.07]),
        'has_garage': np.random.choice([True, False], size=n_samples, p=[0.75, 0.25]),
        'has_pool': np.random.choice([True, False], size=n_samples, p=[0.20, 0.80]),
    }
    
    df = pd.DataFrame(data)
    
    # Add realistic correlation: price correlates with sqft, bedrooms, condition
    df['sale_price'] = (
        300000 +
        df['sqft'] * 250 +
        df['bedrooms'] * 50000 +
        df['condition_grade'] * 30000 +
        df['quality_grade'] * 25000 +
        (df['has_garage'].astype(int) * 50000) +
        (df['has_pool'].astype(int) * 80000) +
        np.random.normal(0, 50000, size=n_samples)
    )
    
    # Ensure prices are positive and realistic
    df['sale_price'] = df['sale_price'].clip(lower=100000, upper=2000000)
    df['sqft'] = df['sqft'].clip(lower=500, upper=5000)
    df['bedrooms'] = df['bedrooms'].astype(int)
    df['bathrooms'] = df['bathrooms'].round(1)
    
    print(f"Generated {n_samples} synthetic housing records with realistic correlations")
    return df


def fetch_or_generate_data():
    """
    Try to fetch real Redfin data, fall back to synthetic if unavailable.
    Returns a clean DataFrame ready for feature engineering.
    """
    df = fetch_redfin_data()
    
    if df is not None:
        try:
            df_clean = clean_redfin_data(df)
            if len(df_clean) > 0:
                print(f"Using {len(df_clean)} rows from Redfin data")
                return df_clean
        except Exception as e:
            print(f"Error cleaning Redfin data: {e}")
    
    print("\nFalling back to synthetic data generation...")
    return generate_synthetic_housing_data(n_samples=5000)


def main():
    """
    Main entry point: fetch/generate data and save to CSV.
    """
    project_root = Path(__file__).parent.parent
    data_path = project_root / "data" / "housing_data.csv"
    
    # Create data directory if it doesn't exist
    data_path.parent.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("AUTOMAX COMP RANKER — Data Fetch")
    print("=" * 60)
    
    df = fetch_or_generate_data()
    
    # Save to CSV
    df.to_csv(data_path, index=False)
    print(f"\nData saved to {data_path}")
    print(f"\nDataset shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nColumn dtypes:")
    print(df.dtypes)
    print("\nBasic statistics:")
    print(df.describe())


if __name__ == "__main__":
    main()

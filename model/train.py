"""
Train LightGBM LambdaRank model for comparable property ranking.
Uses NDCG@3 as the primary evaluation metric.
"""

import os
import sys
import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from features.feature_engineering import build_training_data
from data.fetch_data import fetch_or_generate_data


def prepare_training_data(df, test_size=0.2, seed=42):
    """
    Prepare training and validation data, keeping groups intact.
    
    Args:
        df: Training DataFrame with features, labels, and group_id
        test_size: Fraction for validation split
        seed: Random seed
        
    Returns:
        (X_train, X_val, y_train, y_val, groups_train, groups_val)
    """
    np.random.seed(seed)
    
    # Get unique groups
    groups = df['group_id'].unique()
    
    # Split groups (not individual samples)
    train_groups, val_groups = train_test_split(
        groups,
        test_size=test_size,
        random_state=seed
    )
    
    # Create train/val datasets
    train_df = df[df['group_id'].isin(train_groups)].copy()
    val_df = df[df['group_id'].isin(val_groups)].copy()
    
    # Feature columns (exclude label, group_id, and original features)
    feature_cols = [col for col in train_df.columns if col not in [
        'label', 'group_id',
        'candidate_sqft', 'candidate_bedrooms', 'candidate_bathrooms',
        'candidate_sale_price', 'candidate_condition', 'candidate_quality',
        'candidate_has_garage', 'candidate_has_pool'
    ]]
    
    X_train = train_df[feature_cols]
    y_train = train_df['label']
    groups_train = train_df['group_id'].values
    
    X_val = val_df[feature_cols]
    y_val = val_df['label']
    groups_val = val_df['group_id'].values
    
    return X_train, X_val, y_train, y_val, groups_train, groups_val, feature_cols


def get_group_sizes(group_array):
    """
    Convert group array to group sizes array needed by LightGBM.
    """
    _, group_sizes = np.unique(group_array, return_counts=True)
    return group_sizes


def train_lambdarank_model(X_train, y_train, groups_train, X_val, y_val, groups_val, seed=42):
    """
    Train LightGBM LambdaRank model.
    
    Args:
        X_train, y_train, groups_train: Training data
        X_val, y_val, groups_val: Validation data
        seed: Random seed
        
    Returns:
        Trained LightGBM model
    """
    np.random.seed(seed)
    
    # LambdaRank parameters
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [3],
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 5,
        "verbose": -1,
        "seed": seed,
        "bagging_fraction": 0.8,
        "feature_fraction": 0.8,
    }
    
    # Create LightGBM datasets
    train_data = lgb.Dataset(
        X_train,
        label=y_train,
        group=get_group_sizes(groups_train),
    )
    
    val_data = lgb.Dataset(
        X_val,
        label=y_val,
        group=get_group_sizes(groups_val),
        reference=train_data,
    )
    
    print("\nTraining LambdaRank model...")
    print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
    
    # Train model
    model = lgb.train(
        params,
        train_data,
        num_boost_round=200,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'valid'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=20, verbose=True),
            lgb.log_evaluation(period=20)
        ]
    )
    
    return model


def evaluate_model(model, X_val, y_val, groups_val):
    """
    Evaluate model performance on validation set.
    """
    # Get predictions
    predictions = model.predict(X_val)
    
    # Calculate NDCG@3 manually for validation
    ndcg_scores = []
    
    current_group = None
    group_preds = []
    group_labels = []
    
    for idx, (pred, label, group_id) in enumerate(zip(predictions, y_val, groups_val)):
        if current_group is None:
            current_group = group_id
        
        if group_id != current_group:
            # Calculate NDCG@3 for previous group
            if len(group_preds) > 0:
                ndcg = calculate_ndcg_at_k(group_labels, group_preds, k=3)
                ndcg_scores.append(ndcg)
            
            current_group = group_id
            group_preds = []
            group_labels = []
        
        group_preds.append(pred)
        group_labels.append(label)
    
    # Don't forget last group
    if len(group_preds) > 0:
        ndcg = calculate_ndcg_at_k(group_labels, group_preds, k=3)
        ndcg_scores.append(ndcg)
    
    mean_ndcg = np.mean(ndcg_scores) if ndcg_scores else 0
    print(f"\nValidation NDCG@3: {mean_ndcg:.4f}")
    
    return mean_ndcg


def calculate_ndcg_at_k(labels, predictions, k=3):
    """
    Calculate NDCG@k for a single ranking group.
    """
    # Sort by predictions
    sorted_indices = np.argsort(predictions)[::-1][:k]
    
    # DCG
    dcg = 0
    for i, idx in enumerate(sorted_indices):
        rel = labels[idx]
        dcg += rel / np.log2(i + 2)
    
    # IDCG (ideal: all top k are relevant)
    idcg = 0
    sorted_labels = sorted(labels, reverse=True)[:k]
    for i, rel in enumerate(sorted_labels):
        idcg += rel / np.log2(i + 2)
    
    # NDCG
    ndcg = dcg / idcg if idcg > 0 else 0
    return ndcg


def plot_feature_importance(model, feature_names, output_path):
    """
    Plot and save feature importance chart.
    """
    importances = model.feature_importance()
    
    # Sort by importance
    indices = np.argsort(importances)[::-1][:15]  # Top 15 features
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(indices)), importances[indices])
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel("Importance")
    ax.set_title("Top 15 Most Important Features for Comp Ranking")
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nFeature importance plot saved to {output_path}")
    plt.close()


def main():
    """
    Main training pipeline.
    """
    project_root = Path(__file__).parent.parent
    
    print("=" * 60)
    print("AUTOMAX COMP RANKER — Model Training")
    print("=" * 60)
    
    # Step 1: Load or generate data
    data_path = project_root / "data" / "housing_data.csv"
    
    if not data_path.exists():
        print(f"\nData not found at {data_path}")
        print("Fetching/generating data...")
        df = fetch_or_generate_data()
        data_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(data_path, index=False)
    else:
        print(f"\nLoaded data from {data_path}")
        df = pd.read_csv(data_path)
    
    print(f"Dataset: {len(df)} properties")
    
    # Step 2: Build training pairs
    print("\n" + "=" * 60)
    print("Building training pairs...")
    print("=" * 60)
    training_df = build_training_data(df, n_subjects=200, seed=42)
    
    # Step 3: Prepare train/val split
    print("\n" + "=" * 60)
    print("Preparing training/validation split...")
    print("=" * 60)
    X_train, X_val, y_train, y_val, groups_train, groups_val, feature_cols = prepare_training_data(
        training_df,
        test_size=0.2,
        seed=42
    )
    
    print(f"Training: {len(X_train)} samples, {len(np.unique(groups_train))} groups")
    print(f"Validation: {len(X_val)} samples, {len(np.unique(groups_val))} groups")
    print(f"Features: {len(feature_cols)}")
    print(f"Feature names: {feature_cols}")
    
    # Step 4: Train model
    print("\n" + "=" * 60)
    print("Training LambdaRank model...")
    print("=" * 60)
    model = train_lambdarank_model(
        X_train, y_train, groups_train,
        X_val, y_val, groups_val,
        seed=42
    )
    
    # Step 5: Evaluate model
    print("\n" + "=" * 60)
    print("Evaluating model...")
    print("=" * 60)
    ndcg_at_3 = evaluate_model(model, X_val, y_val, groups_val)
    
    # Step 6: Save model
    print("\n" + "=" * 60)
    print("Saving model...")
    print("=" * 60)
    model_path = project_root / "model" / "comp_ranker.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")
    
    # Save feature names for later use
    feature_names_path = project_root / "model" / "feature_names.pkl"
    joblib.dump(feature_cols, feature_names_path)
    print(f"Feature names saved to {feature_names_path}")
    
    # Step 7: Plot feature importance
    print("\n" + "=" * 60)
    print("Generating feature importance plot...")
    print("=" * 60)
    importance_path = project_root / "model" / "feature_importance.png"
    plot_feature_importance(model, feature_cols, importance_path)
    
    # Summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Final NDCG@3 Score: {ndcg_at_3:.4f}")
    print(f"Model saved: {model_path}")
    print(f"Feature importance: {importance_path}")


if __name__ == "__main__":
    main()

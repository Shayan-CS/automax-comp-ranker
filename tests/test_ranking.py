"""
pytest tests for comparable property ranking system.
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from features.feature_engineering import create_subject_candidate_pairs, build_training_data
from data.fetch_data import generate_synthetic_housing_data


class TestFeatureEngineering:
    """Tests for feature engineering module."""
    
    @pytest.fixture
    def sample_df(self):
        """Generate sample housing data."""
        return generate_synthetic_housing_data(n_samples=100)
    
    def test_create_subject_candidate_pairs(self, sample_df):
        """Test that subject-candidate pairs are created correctly."""
        pairs = create_subject_candidate_pairs(sample_df, subject_idx=0)
        
        # Check that pairs DataFrame has required columns
        required_cols = [
            'group_id', 'sqft_delta', 'sqft_pct_diff', 'bedroom_delta',
            'bathroom_delta', 'days_since_sale', 'distance_miles',
            'condition_delta', 'quality_delta', 'garage_match', 'pool_match',
            'price_per_sqft', 'label'
        ]
        
        for col in required_cols:
            assert col in pairs.columns, f"Missing column: {col}"
    
    def test_pairs_have_labels(self, sample_df):
        """Test that all pairs have labels (0 or 1)."""
        pairs = create_subject_candidate_pairs(sample_df, subject_idx=0)
        
        assert 'label' in pairs.columns
        assert pairs['label'].dtype in [np.int64, int, np.int32]
        assert all(pairs['label'].isin([0, 1]))
    
    def test_label_criteria_enforced(self, sample_df):
        """Test that label criteria are correctly enforced."""
        pairs = create_subject_candidate_pairs(sample_df, subject_idx=0)
        
        # Good comps should have specific criteria met
        good_comps = pairs[pairs['label'] == 1]
        
        if len(good_comps) > 0:
            # Check criteria for good comps
            assert (good_comps['distance_miles'] < 1.0).all(), "Good comps should be within 1 mile"
            assert (good_comps['days_since_sale'] < 180).all(), "Good comps should be within 180 days"
            assert (good_comps['sqft_pct_diff'] < 0.20).all(), "Good comps should have <20% size difference"
            assert (good_comps['bedroom_delta'] <= 1).all(), "Good comps should have <=1 bedroom difference"
    
    def test_build_training_data_returns_dataframe(self, sample_df):
        """Test that training data builder returns a DataFrame."""
        training_data = build_training_data(sample_df, n_subjects=10, seed=42)
        
        assert isinstance(training_data, pd.DataFrame)
        assert len(training_data) > 0
    
    def test_training_data_has_multiple_groups(self, sample_df):
        """Test that training data contains multiple groups."""
        training_data = build_training_data(sample_df, n_subjects=20, seed=42)
        
        n_groups = training_data['group_id'].nunique()
        assert n_groups > 1, "Training data should have multiple groups"
        
        # Each group should have at least 5 candidates
        group_sizes = training_data.groupby('group_id').size()
        assert (group_sizes >= 5).all(), "Each group should have at least 5 candidates"
    
    def test_training_data_reproducibility(self, sample_df):
        """Test that training data is reproducible with same seed."""
        data1 = build_training_data(sample_df, n_subjects=10, seed=42)
        data2 = build_training_data(sample_df, n_subjects=10, seed=42)
        
        # Should be identical
        pd.testing.assert_frame_equal(data1, data2)


class TestRanking:
    """Tests for ranking system."""
    
    @pytest.fixture
    def sample_training_data(self):
        """Generate sample training data."""
        df = generate_synthetic_housing_data(n_samples=50)
        return build_training_data(df, n_subjects=10, seed=42)
    
    def test_training_data_label_distribution(self, sample_training_data):
        """Test that training data has reasonable label distribution."""
        labels = sample_training_data['label'].value_counts()
        
        # Should have both positive and negative examples
        assert 0 in labels.index, "Should have negative examples"
        assert 1 in labels.index, "Should have positive examples"
    
    def test_training_data_no_nan_values(self, sample_training_data):
        """Test that training data has no NaN values."""
        feature_cols = [col for col in sample_training_data.columns if col not in [
            'group_id', 'label', 'candidate_sqft', 'candidate_bedrooms',
            'candidate_bathrooms', 'candidate_sale_price', 'candidate_condition',
            'candidate_quality', 'candidate_has_garage', 'candidate_has_pool'
        ]]
        
        assert sample_training_data[feature_cols].isnull().sum().sum() == 0


class TestExplainability:
    """Tests for SHAP explainability module."""
    
    def test_generate_scorecard_returns_list(self):
        """Test that scorecard generation returns a list."""
        # Import here to avoid issues if explainability module not available
        try:
            from explainability.explain import generate_scorecard
            
            # Create minimal mock model and data
            class MockModel:
                def predict(self, X):
                    return np.linspace(0.9, 0.1, len(X))
            
            mock_model = MockModel()
            subject_features = {
                'sqft': 1800,
                'bedrooms': 3,
                'bathrooms': 2,
            }
            
            candidates_data = []
            for i in range(5):
                candidates_data.append({
                    'sqft_delta': 100,
                    'sqft_pct_diff': 0.05,
                    'bedroom_delta': 0,
                    'bathroom_delta': 0,
                    'days_since_sale': 90,
                    'distance_miles': 0.5,
                    'condition_delta': 0,
                    'quality_delta': 0,
                    'garage_match': 1,
                    'pool_match': 0,
                    'price_per_sqft': 400,
                    'candidate_sqft': 1900,
                    'candidate_bedrooms': 3,
                    'candidate_bathrooms': 2,
                    'candidate_sale_price': 700000,
                    'candidate_condition': 3,
                    'candidate_quality': 3,
                    'candidate_has_garage': True,
                    'candidate_has_pool': False,
                })
            
            candidate_df = pd.DataFrame(candidates_data)
            
            # Generate scorecards without SHAP (will gracefully degrade)
            scorecards = generate_scorecard(mock_model, subject_features, candidate_df)
            
            assert isinstance(scorecards, list)
            assert len(scorecards) == 5
        
        except ImportError:
            pytest.skip("SHAP not available")
    
    def test_scorecard_has_required_fields(self):
        """Test that scorecards have all required fields."""
        try:
            from explainability.explain import generate_scorecard
            
            class MockModel:
                def predict(self, X):
                    return np.linspace(0.9, 0.1, len(X))
            
            mock_model = MockModel()
            subject_features = {
                'sqft': 1800,
                'bedrooms': 3,
                'bathrooms': 2,
            }
            
            candidates_data = [{
                'sqft_delta': 100,
                'sqft_pct_diff': 0.05,
                'bedroom_delta': 0,
                'bathroom_delta': 0,
                'days_since_sale': 90,
                'distance_miles': 0.5,
                'condition_delta': 0,
                'quality_delta': 0,
                'garage_match': 1,
                'pool_match': 0,
                'price_per_sqft': 400,
                'candidate_sqft': 1900,
                'candidate_bedrooms': 3,
                'candidate_bathrooms': 2,
                'candidate_sale_price': 700000,
                'candidate_condition': 3,
                'candidate_quality': 3,
                'candidate_has_garage': True,
                'candidate_has_pool': False,
            }]
            
            candidate_df = pd.DataFrame(candidates_data)
            scorecards = generate_scorecard(mock_model, subject_features, candidate_df)
            
            required_fields = ['rank', 'score', 'verdict', 'top_positive_reasons']
            
            for scorecard in scorecards:
                for field in required_fields:
                    assert field in scorecard, f"Missing field: {field}"
                    assert scorecard[field] is not None
        
        except ImportError:
            pytest.skip("SHAP not available")
    
    def test_top_3_are_selected(self):
        """Test that top 3 ranked candidates are marked SELECTED."""
        try:
            from explainability.explain import generate_scorecard
            
            class MockModel:
                def predict(self, X):
                    return np.linspace(0.9, 0.1, len(X))
            
            mock_model = MockModel()
            subject_features = {
                'sqft': 1800,
                'bedrooms': 3,
                'bathrooms': 2,
            }
            
            candidates_data = []
            for i in range(10):
                candidates_data.append({
                    'sqft_delta': 100,
                    'sqft_pct_diff': 0.05,
                    'bedroom_delta': 0,
                    'bathroom_delta': 0,
                    'days_since_sale': 90,
                    'distance_miles': 0.5,
                    'condition_delta': 0,
                    'quality_delta': 0,
                    'garage_match': 1,
                    'pool_match': 0,
                    'price_per_sqft': 400,
                    'candidate_sqft': 1900,
                    'candidate_bedrooms': 3,
                    'candidate_bathrooms': 2,
                    'candidate_sale_price': 700000,
                    'candidate_condition': 3,
                    'candidate_quality': 3,
                    'candidate_has_garage': True,
                    'candidate_has_pool': False,
                })
            
            candidate_df = pd.DataFrame(candidates_data)
            scorecards = generate_scorecard(mock_model, subject_features, candidate_df)
            
            selected = [s for s in scorecards if s['verdict'] == 'SELECTED']
            assert len(selected) == 3, "Should have exactly 3 selected comps"
            
            for scorecard in selected:
                assert scorecard['rank'] <= 3
        
        except ImportError:
            pytest.skip("SHAP not available")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

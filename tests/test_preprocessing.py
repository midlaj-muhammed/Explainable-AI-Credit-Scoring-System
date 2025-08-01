"""
Unit tests for data preprocessing module.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from data.preprocessing import CreditDataPreprocessor


class TestCreditDataPreprocessor:
    """Test cases for CreditDataPreprocessor class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        # Create larger sample to avoid SMOTE issues
        np.random.seed(42)
        n_samples = 50

        data = {
            'age': np.random.randint(18, 80, n_samples).astype(float),
            'income': np.random.randint(20000, 100000, n_samples).astype(float),
            'employment_length': np.random.uniform(0, 20, n_samples),
            'credit_score': np.random.randint(300, 850, n_samples).astype(float),
            'num_credit_lines': np.random.randint(0, 10, n_samples).astype(float),
            'credit_utilization': np.random.uniform(0, 1, n_samples),
            'num_delinquencies': np.random.randint(0, 5, n_samples).astype(float),
            'debt_to_income': np.random.uniform(0, 0.8, n_samples),
            'loan_amount': np.random.randint(1000, 50000, n_samples).astype(float),
            'loan_term': np.random.choice([12, 24, 36, 48, 60], n_samples),
            'interest_rate': np.random.uniform(3, 25, n_samples),
            'home_ownership': np.random.choice(['RENT', 'OWN', 'MORTGAGE', 'OTHER'], n_samples),
            'purpose': np.random.choice(['debt_consolidation', 'credit_card', 'home_improvement', 'medical', 'vacation'], n_samples),
            'employment_status': np.random.choice(['employed', 'self_employed', 'unemployed', 'retired'], n_samples),
        }

        # Add some missing values
        data['age'][0] = np.nan
        data['income'][1] = np.nan

        # Create target with some correlation
        target_prob = (
            (data['credit_score'] < 600).astype(int) * 0.3 +
            (data['num_delinquencies'] > 2).astype(int) * 0.4 +
            np.random.uniform(0, 0.3, n_samples)
        )
        data['default'] = (target_prob > 0.5).astype(int)

        return pd.DataFrame(data)
    
    @pytest.fixture
    def preprocessor(self):
        """Create preprocessor instance with test configuration."""
        preprocessor = CreditDataPreprocessor()
        # Disable SMOTE for most tests to avoid sample size issues
        preprocessor.config.config['smote']['apply'] = False
        return preprocessor
    
    def test_split_features_target(self, preprocessor, sample_data):
        """Test feature-target splitting."""
        X, y = preprocessor.split_features_target(sample_data)
        
        assert X.shape[0] == sample_data.shape[0]
        assert X.shape[1] == sample_data.shape[1] - 1  # Excluding target
        assert 'default' not in X.columns
        assert len(y) == len(sample_data)
        assert y.name == 'default'
    
    def test_identify_feature_types(self, preprocessor, sample_data):
        """Test feature type identification."""
        X, _ = preprocessor.split_features_target(sample_data)
        feature_types = preprocessor.identify_feature_types(X)
        
        assert 'numerical' in feature_types
        assert 'categorical' in feature_types
        assert len(feature_types['numerical']) > 0
        assert len(feature_types['categorical']) > 0
        assert 'home_ownership' in feature_types['categorical']
        assert 'age' in feature_types['numerical']
    
    def test_handle_missing_values(self, preprocessor, sample_data):
        """Test missing value handling."""
        X, _ = preprocessor.split_features_target(sample_data)
        feature_types = preprocessor.identify_feature_types(X)
        
        # Check that there are missing values initially
        assert X.isnull().sum().sum() > 0
        
        # Handle missing values
        X_processed = preprocessor.handle_missing_values(X, feature_types, fit=True)
        
        # Check that missing values are handled
        assert X_processed.isnull().sum().sum() == 0
    
    def test_encode_categorical_features(self, preprocessor, sample_data):
        """Test categorical feature encoding."""
        X, y = preprocessor.split_features_target(sample_data)
        feature_types = preprocessor.identify_feature_types(X)
        
        # Handle missing values first
        X_processed = preprocessor.handle_missing_values(X, feature_types, fit=True)
        
        # Encode categorical features
        X_encoded = preprocessor.encode_categorical_features(X_processed, y, feature_types, fit=True)
        
        # Check that categorical features are encoded (should be numerical now)
        for col in feature_types['categorical']:
            assert pd.api.types.is_numeric_dtype(X_encoded[col])
    
    def test_scale_features(self, preprocessor, sample_data):
        """Test feature scaling."""
        X, y = preprocessor.split_features_target(sample_data)
        feature_types = preprocessor.identify_feature_types(X)
        
        # Process data
        X_processed = preprocessor.handle_missing_values(X, feature_types, fit=True)
        X_encoded = preprocessor.encode_categorical_features(X_processed, y, feature_types, fit=True)
        
        # Update feature types after encoding
        feature_types_updated = preprocessor.identify_feature_types(X_encoded)
        
        # Scale features
        X_scaled = preprocessor.scale_features(X_encoded, feature_types_updated, fit=True)
        
        # Check that numerical features are scaled (mean ~0, std ~1)
        numerical_cols = [col for col in feature_types_updated['numerical'] if col in X_scaled.columns]
        if numerical_cols:
            means = X_scaled[numerical_cols].mean()
            stds = X_scaled[numerical_cols].std()
            
            # Allow some tolerance for small datasets
            assert all(abs(mean) < 0.2 for mean in means), f"Means not close to 0: {means}"
            assert all(abs(std - 1) < 0.3 for std in stds), f"Stds not close to 1: {stds}"
    
    def test_fit_transform(self, preprocessor, sample_data):
        """Test complete fit_transform pipeline."""
        X, y = preprocessor.split_features_target(sample_data)
        
        X_processed, y_processed = preprocessor.fit_transform(X, y)
        
        # Check output shapes
        assert X_processed.shape[0] >= X.shape[0]  # SMOTE may increase samples
        assert len(y_processed) == X_processed.shape[0]
        
        # Check that feature names are stored
        assert preprocessor.feature_names is not None
        assert len(preprocessor.feature_names) == X_processed.shape[1]
        
        # Check that no missing values remain
        assert not np.isnan(X_processed).any().any()
    
    def test_transform(self, preprocessor, sample_data):
        """Test transform method on new data."""
        X, y = preprocessor.split_features_target(sample_data)
        
        # Fit on training data
        X_train_processed, y_train_processed = preprocessor.fit_transform(X, y)
        
        # Create new test data (subset of original)
        X_test = X.iloc[:2].copy()
        
        # Transform test data
        X_test_processed = preprocessor.transform(X_test)
        
        # Check output shape
        assert X_test_processed.shape[0] == 2
        assert X_test_processed.shape[1] == X_train_processed.shape[1]
        
        # Check that no missing values remain
        assert not np.isnan(X_test_processed).any().any()
    
    def test_preprocessor_persistence(self, preprocessor, sample_data, tmp_path):
        """Test saving and loading preprocessors."""
        X, y = preprocessor.split_features_target(sample_data)
        
        # Fit preprocessor
        X_processed, y_processed = preprocessor.fit_transform(X, y)
        
        # Save preprocessors
        save_dir = str(tmp_path)
        preprocessor.save_preprocessors(save_dir)
        
        # Check that files are created
        assert (tmp_path / "scalers.joblib").exists()
        assert (tmp_path / "encoders.joblib").exists()
        assert (tmp_path / "imputers.joblib").exists()
        assert (tmp_path / "feature_names.joblib").exists()
        
        # Create new preprocessor and load
        new_preprocessor = CreditDataPreprocessor()
        new_preprocessor.load_preprocessors(save_dir)
        
        # Check that feature names are loaded
        assert new_preprocessor.feature_names == preprocessor.feature_names
        
        # Test transform with loaded preprocessor
        X_test = X.iloc[:1].copy()
        X_test_processed = new_preprocessor.transform(X_test)
        
        assert X_test_processed.shape[1] == len(preprocessor.feature_names)


if __name__ == "__main__":
    pytest.main([__file__])

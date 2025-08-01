"""
Unit tests for model training and evaluation modules.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path
from unittest.mock import Mock, patch

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from models.train_models import CreditScoringModels


class TestCreditScoringModels:
    """Test cases for CreditScoringModels class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample processed data for testing."""
        np.random.seed(42)
        n_samples = 100
        n_features = 14
        
        X_train = pd.DataFrame(
            np.random.randn(n_samples, n_features),
            columns=[f'feature_{i}' for i in range(n_features)]
        )
        X_test = pd.DataFrame(
            np.random.randn(20, n_features),
            columns=[f'feature_{i}' for i in range(n_features)]
        )
        
        # Create binary target with some correlation to features
        y_train = (X_train.iloc[:, 0] + X_train.iloc[:, 1] + np.random.randn(n_samples) * 0.5 > 0).astype(int)
        y_test = (X_test.iloc[:, 0] + X_test.iloc[:, 1] + np.random.randn(20) * 0.5 > 0).astype(int)
        
        return X_train, X_test, y_train, y_test
    
    @pytest.fixture
    def model_trainer(self):
        """Create model trainer instance."""
        return CreditScoringModels()
    
    def test_create_xgboost_model(self, model_trainer):
        """Test XGBoost model creation."""
        model = model_trainer.create_xgboost_model()
        
        assert model is not None
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')
        assert hasattr(model, 'predict_proba')
        assert model.objective == 'binary:logistic'
    
    def test_create_lightgbm_model(self, model_trainer):
        """Test LightGBM model creation."""
        model = model_trainer.create_lightgbm_model()
        
        assert model is not None
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')
        assert hasattr(model, 'predict_proba')
        assert model.objective == 'binary'
    
    def test_train_model(self, model_trainer, sample_data):
        """Test model training."""
        X_train, X_test, y_train, y_test = sample_data
        
        # Create and train XGBoost model
        xgb_model = model_trainer.create_xgboost_model()
        trained_model = model_trainer.train_model(xgb_model, X_train, y_train, 'XGBoost')
        
        assert trained_model is not None
        assert 'XGBoost' in model_trainer.models
        assert model_trainer.models['XGBoost'] == trained_model
        
        # Check that model can make predictions
        predictions = trained_model.predict(X_test)
        assert len(predictions) == len(X_test)
        assert all(pred in [0, 1] for pred in predictions)
    
    def test_evaluate_model(self, model_trainer, sample_data):
        """Test model evaluation."""
        X_train, X_test, y_train, y_test = sample_data
        
        # Train model first
        xgb_model = model_trainer.create_xgboost_model()
        trained_model = model_trainer.train_model(xgb_model, X_train, y_train, 'XGBoost')
        
        # Evaluate model
        metrics = model_trainer.evaluate_model(trained_model, X_test, y_test, 'XGBoost')
        
        # Check that all expected metrics are present
        expected_metrics = ['roc_auc', 'accuracy', 'precision', 'recall', 'f1']
        for metric in expected_metrics:
            assert metric in metrics
            assert 0 <= metrics[metric] <= 1
        
        # Check confusion matrix components
        assert 'tn' in metrics
        assert 'fp' in metrics
        assert 'fn' in metrics
        assert 'tp' in metrics
        
        # Check that predictions are stored
        assert 'y_pred' in metrics
        assert 'y_pred_proba' in metrics
        assert len(metrics['y_pred']) == len(X_test)
        assert len(metrics['y_pred_proba']) == len(X_test)
    
    def test_get_feature_importance(self, model_trainer, sample_data):
        """Test feature importance extraction."""
        X_train, X_test, y_train, y_test = sample_data
        feature_names = X_train.columns.tolist()
        
        # Train model first
        xgb_model = model_trainer.create_xgboost_model()
        trained_model = model_trainer.train_model(xgb_model, X_train, y_train, 'XGBoost')
        
        # Get feature importance
        importance_df = model_trainer.get_feature_importance(trained_model, feature_names, 'XGBoost')
        
        assert isinstance(importance_df, pd.DataFrame)
        assert len(importance_df) == len(feature_names)
        assert 'feature' in importance_df.columns
        assert 'importance' in importance_df.columns
        
        # Check that importances are non-negative and sorted
        assert all(importance_df['importance'] >= 0)
        assert importance_df['importance'].is_monotonic_decreasing
    
    def test_compare_models(self, model_trainer, sample_data):
        """Test model comparison."""
        X_train, X_test, y_train, y_test = sample_data
        
        # Train both models
        xgb_model = model_trainer.create_xgboost_model()
        lgb_model = model_trainer.create_lightgbm_model()
        
        model_trainer.train_model(xgb_model, X_train, y_train, 'XGBoost')
        model_trainer.train_model(lgb_model, X_train, y_train, 'LightGBM')
        
        # Evaluate both models
        model_trainer.evaluate_model(xgb_model, X_test, y_test, 'XGBoost')
        model_trainer.evaluate_model(lgb_model, X_test, y_test, 'LightGBM')
        
        # Compare models
        comparison_df = model_trainer.compare_models()
        
        assert isinstance(comparison_df, pd.DataFrame)
        assert len(comparison_df) == 2  # Two models
        assert 'roc_auc' in comparison_df.columns
        assert comparison_df.index.tolist() == ['LightGBM', 'XGBoost'] or comparison_df.index.tolist() == ['XGBoost', 'LightGBM']
    
    @patch('joblib.dump')
    def test_save_models(self, mock_dump, model_trainer, sample_data, tmp_path):
        """Test model saving."""
        X_train, X_test, y_train, y_test = sample_data
        
        # Train a model
        xgb_model = model_trainer.create_xgboost_model()
        model_trainer.train_model(xgb_model, X_train, y_train, 'XGBoost')
        model_trainer.evaluate_model(xgb_model, X_test, y_test, 'XGBoost')
        
        # Save models
        save_dir = str(tmp_path)
        model_trainer.save_models(save_dir)
        
        # Check that joblib.dump was called
        assert mock_dump.call_count >= 2  # At least model and scores
    
    def test_cross_validate_model(self, model_trainer, sample_data):
        """Test cross-validation."""
        X_train, X_test, y_train, y_test = sample_data
        
        # Create model
        xgb_model = model_trainer.create_xgboost_model()
        
        # Perform cross-validation
        cv_results = model_trainer.cross_validate_model(xgb_model, X_train, y_train, 'XGBoost')
        
        assert isinstance(cv_results, dict)
        
        # Check that expected metrics are present
        expected_metrics = ['roc_auc', 'accuracy', 'f1']
        for metric in expected_metrics:
            assert metric in cv_results
            assert 'mean' in cv_results[metric]
            assert 'std' in cv_results[metric]
            assert 'scores' in cv_results[metric]
            
            # Check that mean and std are reasonable
            assert 0 <= cv_results[metric]['mean'] <= 1
            assert cv_results[metric]['std'] >= 0
            
            # Check that scores list has expected length
            assert len(cv_results[metric]['scores']) == 3  # 3-fold CV by default


class TestModelIntegration:
    """Integration tests for the complete model pipeline."""
    
    def test_complete_pipeline(self, tmp_path):
        """Test the complete model training pipeline."""
        # Create synthetic data
        np.random.seed(42)
        n_samples = 200
        n_features = 10
        
        X = pd.DataFrame(
            np.random.randn(n_samples, n_features),
            columns=[f'feature_{i}' for i in range(n_features)]
        )
        y = (X.iloc[:, 0] + X.iloc[:, 1] + np.random.randn(n_samples) * 0.3 > 0).astype(int)
        
        # Split data
        split_idx = int(0.8 * n_samples)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Initialize trainer
        trainer = CreditScoringModels()
        
        # Train both models
        xgb_model = trainer.create_xgboost_model()
        lgb_model = trainer.create_lightgbm_model()
        
        trainer.train_model(xgb_model, X_train, y_train, 'XGBoost')
        trainer.train_model(lgb_model, X_train, y_train, 'LightGBM')
        
        # Evaluate models
        xgb_metrics = trainer.evaluate_model(xgb_model, X_test, y_test, 'XGBoost')
        lgb_metrics = trainer.evaluate_model(lgb_model, X_test, y_test, 'LightGBM')
        
        # Check that both models perform reasonably
        assert xgb_metrics['roc_auc'] > 0.5  # Better than random
        assert lgb_metrics['roc_auc'] > 0.5  # Better than random
        
        # Compare models
        comparison = trainer.compare_models()
        assert len(comparison) == 2
        
        # Test feature importance
        feature_names = X.columns.tolist()
        xgb_importance = trainer.get_feature_importance(xgb_model, feature_names, 'XGBoost')
        lgb_importance = trainer.get_feature_importance(lgb_model, feature_names, 'LightGBM')
        
        assert len(xgb_importance) == n_features
        assert len(lgb_importance) == n_features


if __name__ == "__main__":
    pytest.main([__file__])

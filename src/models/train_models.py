"""
Model training pipeline for credit scoring.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
import lightgbm as lgb
import joblib
from pathlib import Path
import sys
import os
import warnings
warnings.filterwarnings('ignore')

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.config_loader import config
from utils.logger import setup_logger

logger = setup_logger(__name__)


class CreditScoringModels:
    """Credit scoring model training and evaluation."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize the model trainer with configuration."""
        self.config = config
        self.models = {}
        self.model_scores = {}
        
    def load_processed_data(self) -> tuple:
        """
        Load preprocessed training and test data.
        
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        data_path = Path("data/processed")
        
        X_train = pd.read_csv(data_path / "X_train.csv")
        X_test = pd.read_csv(data_path / "X_test.csv")
        y_train = pd.read_csv(data_path / "y_train.csv")['default']
        y_test = pd.read_csv(data_path / "y_test.csv")['default']
        
        logger.info(f"Loaded training data: X_train {X_train.shape}, y_train {y_train.shape}")
        logger.info(f"Loaded test data: X_test {X_test.shape}, y_test {y_test.shape}")
        logger.info(f"Training class distribution: {y_train.value_counts().to_dict()}")
        logger.info(f"Test class distribution: {y_test.value_counts().to_dict()}")
        
        return X_train, X_test, y_train, y_test
    
    def create_xgboost_model(self) -> xgb.XGBClassifier:
        """
        Create XGBoost model with configuration parameters.
        
        Returns:
            xgb.XGBClassifier: Configured XGBoost model
        """
        xgb_config = self.config.get_section('models.xgboost')
        
        model = xgb.XGBClassifier(
            objective=xgb_config.get('objective', 'binary:logistic'),
            eval_metric=xgb_config.get('eval_metric', 'auc'),
            max_depth=xgb_config.get('max_depth', 6),
            learning_rate=xgb_config.get('learning_rate', 0.1),
            n_estimators=xgb_config.get('n_estimators', 100),
            subsample=xgb_config.get('subsample', 0.8),
            colsample_bytree=xgb_config.get('colsample_bytree', 0.8),
            random_state=xgb_config.get('random_state', 42),
            n_jobs=-1
        )
        
        logger.info("XGBoost model created with configuration parameters")
        return model
    
    def create_lightgbm_model(self) -> lgb.LGBMClassifier:
        """
        Create LightGBM model with configuration parameters.
        
        Returns:
            lgb.LGBMClassifier: Configured LightGBM model
        """
        lgb_config = self.config.get_section('models.lightgbm')
        
        model = lgb.LGBMClassifier(
            objective=lgb_config.get('objective', 'binary'),
            metric=lgb_config.get('metric', 'auc'),
            boosting_type=lgb_config.get('boosting_type', 'gbdt'),
            num_leaves=lgb_config.get('num_leaves', 31),
            learning_rate=lgb_config.get('learning_rate', 0.1),
            n_estimators=lgb_config.get('n_estimators', 100),
            subsample=lgb_config.get('subsample', 0.8),
            colsample_bytree=lgb_config.get('colsample_bytree', 0.8),
            random_state=lgb_config.get('random_state', 42),
            n_jobs=-1,
            verbose=-1
        )
        
        logger.info("LightGBM model created with configuration parameters")
        return model
    
    def train_model(self, model, X_train: pd.DataFrame, y_train: pd.Series, 
                   model_name: str) -> object:
        """
        Train a model and store it.
        
        Args:
            model: Model to train
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training target
            model_name (str): Name of the model
            
        Returns:
            object: Trained model
        """
        logger.info(f"Training {model_name} model...")
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Store the trained model
        self.models[model_name] = model
        
        logger.info(f"{model_name} model training completed")
        return model
    
    def evaluate_model(self, model, X_test: pd.DataFrame, y_test: pd.Series, 
                      model_name: str) -> dict:
        """
        Evaluate a trained model.
        
        Args:
            model: Trained model
            X_test (pd.DataFrame): Test features
            y_test (pd.Series): Test target
            model_name (str): Name of the model
            
        Returns:
            dict: Evaluation metrics
        """
        logger.info(f"Evaluating {model_name} model...")
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred)
        }
        
        # Store metrics
        self.model_scores[model_name] = metrics
        
        # Log metrics
        logger.info(f"{model_name} Evaluation Results:")
        for metric, value in metrics.items():
            logger.info(f"  {metric.upper()}: {value:.4f}")
        
        # Print classification report
        logger.info(f"\n{model_name} Classification Report:")
        logger.info(f"\n{classification_report(y_test, y_pred)}")
        
        return metrics
    
    def cross_validate_model(self, model, X_train: pd.DataFrame, y_train: pd.Series,
                           model_name: str) -> dict:
        """
        Perform cross-validation on a model.

        Args:
            model: Model to cross-validate
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training target
            model_name (str): Name of the model

        Returns:
            dict: Cross-validation scores
        """
        logger.info(f"Performing cross-validation for {model_name}...")

        cv_folds = self.config.get('evaluation.cv_folds', 3)  # Reduced for speed
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True,
                           random_state=self.config.get('evaluation.random_state', 42))

        # Perform cross-validation for different metrics
        cv_scores = {}

        # ROC-AUC
        roc_auc_scores = cross_val_score(model, X_train, y_train,
                                       cv=cv, scoring='roc_auc', n_jobs=1)  # Single job for stability
        cv_scores['roc_auc'] = {
            'mean': roc_auc_scores.mean(),
            'std': roc_auc_scores.std(),
            'scores': roc_auc_scores.tolist()
        }

        # Accuracy
        accuracy_scores = cross_val_score(model, X_train, y_train,
                                        cv=cv, scoring='accuracy', n_jobs=1)
        cv_scores['accuracy'] = {
            'mean': accuracy_scores.mean(),
            'std': accuracy_scores.std(),
            'scores': accuracy_scores.tolist()
        }

        # F1 Score
        f1_scores = cross_val_score(model, X_train, y_train,
                                  cv=cv, scoring='f1', n_jobs=1)
        cv_scores['f1'] = {
            'mean': f1_scores.mean(),
            'std': f1_scores.std(),
            'scores': f1_scores.tolist()
        }

        # Log results
        logger.info(f"{model_name} Cross-Validation Results:")
        for metric, scores in cv_scores.items():
            logger.info(f"  {metric.upper()}: {scores['mean']:.4f} (+/- {scores['std']*2:.4f})")

        return cv_scores
    
    def get_feature_importance(self, model, feature_names: list, model_name: str) -> pd.DataFrame:
        """
        Get feature importance from trained model.
        
        Args:
            model: Trained model
            feature_names (list): List of feature names
            model_name (str): Name of the model
            
        Returns:
            pd.DataFrame: Feature importance dataframe
        """
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            logger.info(f"\n{model_name} Top 10 Feature Importances:")
            logger.info(f"\n{importance_df.head(10).to_string(index=False)}")
            
            return importance_df
        else:
            logger.warning(f"{model_name} does not have feature_importances_ attribute")
            return pd.DataFrame()
    
    def save_models(self, save_dir: str = "models/") -> None:
        """
        Save trained models to disk.
        
        Args:
            save_dir (str): Directory to save models
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        for model_name, model in self.models.items():
            model_file = save_path / f"{model_name}_model.joblib"
            joblib.dump(model, model_file)
            logger.info(f"{model_name} model saved to: {model_file}")
        
        # Save model scores
        scores_file = save_path / "model_scores.joblib"
        joblib.dump(self.model_scores, scores_file)
        logger.info(f"Model scores saved to: {scores_file}")
    
    def compare_models(self) -> pd.DataFrame:
        """
        Compare performance of all trained models.
        
        Returns:
            pd.DataFrame: Model comparison dataframe
        """
        if not self.model_scores:
            logger.warning("No model scores available for comparison")
            return pd.DataFrame()
        
        comparison_df = pd.DataFrame(self.model_scores).T
        comparison_df = comparison_df.sort_values('roc_auc', ascending=False)
        
        logger.info("\n=== MODEL COMPARISON ===")
        logger.info(f"\n{comparison_df.to_string()}")
        
        # Identify best model
        best_model = comparison_df.index[0]
        best_auc = comparison_df.loc[best_model, 'roc_auc']
        
        logger.info(f"\nBest Model: {best_model} (ROC-AUC: {best_auc:.4f})")
        
        return comparison_df


def main():
    """Main function to train and evaluate models."""
    # Initialize model trainer
    trainer = CreditScoringModels()
    
    # Load processed data
    X_train, X_test, y_train, y_test = trainer.load_processed_data()
    
    # Get feature names
    feature_names = X_train.columns.tolist()
    
    # Create and train XGBoost model
    xgb_model = trainer.create_xgboost_model()
    trainer.train_model(xgb_model, X_train, y_train, 'XGBoost')
    
    # Create and train LightGBM model
    lgb_model = trainer.create_lightgbm_model()
    trainer.train_model(lgb_model, X_train, y_train, 'LightGBM')
    
    # Evaluate models
    trainer.evaluate_model(xgb_model, X_test, y_test, 'XGBoost')
    trainer.evaluate_model(lgb_model, X_test, y_test, 'LightGBM')
    
    # Cross-validation
    trainer.cross_validate_model(xgb_model, X_train, y_train, 'XGBoost')
    trainer.cross_validate_model(lgb_model, X_train, y_train, 'LightGBM')
    
    # Feature importance
    trainer.get_feature_importance(xgb_model, feature_names, 'XGBoost')
    trainer.get_feature_importance(lgb_model, feature_names, 'LightGBM')
    
    # Compare models
    trainer.compare_models()
    
    # Save models
    trainer.save_models()
    
    logger.info("Model training and evaluation completed successfully!")


if __name__ == "__main__":
    main()

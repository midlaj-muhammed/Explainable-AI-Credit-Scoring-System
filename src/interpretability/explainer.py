"""
Model interpretability and explainability module using SHAP and LIME.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import lime
import lime.lime_tabular
import joblib
from pathlib import Path
import warnings
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.config_loader import config
from utils.logger import setup_logger

warnings.filterwarnings('ignore')
logger = setup_logger(__name__)


class ModelExplainer:
    """Comprehensive model explainability using SHAP and LIME."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize the explainer with configuration."""
        self.config = config
        self.models = {}
        self.shap_explainers = {}
        self.lime_explainer = None
        self.feature_names = None
        self.X_train = None
        self.X_test = None
        self.y_test = None
        
    def load_models_and_data(self) -> None:
        """Load trained models and processed data."""
        # Load models
        models_path = Path("models")
        self.models['XGBoost'] = joblib.load(models_path / "XGBoost_model.joblib")
        self.models['LightGBM'] = joblib.load(models_path / "LightGBM_model.joblib")
        self.feature_names = joblib.load(models_path / "feature_names.joblib")
        
        # Load processed data
        data_path = Path("data/processed")
        self.X_train = pd.read_csv(data_path / "X_train.csv")
        self.X_test = pd.read_csv(data_path / "X_test.csv")
        self.y_test = pd.read_csv(data_path / "y_test.csv")['default']
        
        logger.info("Models and data loaded successfully")
        logger.info(f"Available models: {list(self.models.keys())}")
        logger.info(f"Feature names: {self.feature_names}")
    
    def initialize_shap_explainers(self) -> None:
        """Initialize SHAP explainers for all models."""
        logger.info("Initializing SHAP explainers...")
        
        for model_name, model in self.models.items():
            try:
                if model_name in ['XGBoost', 'LightGBM']:
                    # Tree explainer for tree-based models
                    self.shap_explainers[model_name] = shap.TreeExplainer(model)
                else:
                    # Kernel explainer for other models
                    background_data = shap.sample(self.X_train, 100)
                    self.shap_explainers[model_name] = shap.KernelExplainer(
                        model.predict_proba, background_data
                    )
                
                logger.info(f"SHAP explainer initialized for {model_name}")
                
            except Exception as e:
                logger.error(f"Failed to initialize SHAP explainer for {model_name}: {e}")
    
    def initialize_lime_explainer(self) -> None:
        """Initialize LIME explainer."""
        logger.info("Initializing LIME explainer...")
        
        try:
            self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
                self.X_train.values,
                feature_names=self.feature_names,
                class_names=['No Default', 'Default'],
                mode='classification',
                discretize_continuous=self.config.get('interpretability.lime.discretize_continuous', True),
                random_state=self.config.get('data.random_state', 42)
            )
            
            logger.info("LIME explainer initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize LIME explainer: {e}")
    
    def get_shap_values(self, model_name: str, X_data: pd.DataFrame = None) -> np.ndarray:
        """
        Get SHAP values for a specific model.
        
        Args:
            model_name (str): Name of the model
            X_data (pd.DataFrame, optional): Data to explain. Defaults to test set.
            
        Returns:
            np.ndarray: SHAP values
        """
        if X_data is None:
            X_data = self.X_test
        
        if model_name not in self.shap_explainers:
            logger.error(f"SHAP explainer not found for {model_name}")
            return None
        
        try:
            explainer = self.shap_explainers[model_name]
            shap_values = explainer.shap_values(X_data)
            
            # For binary classification, return positive class SHAP values
            if isinstance(shap_values, list) and len(shap_values) == 2:
                shap_values = shap_values[1]
            
            logger.info(f"SHAP values computed for {model_name}")
            return shap_values
            
        except Exception as e:
            logger.error(f"Failed to compute SHAP values for {model_name}: {e}")
            return None
    
    def plot_shap_summary(self, model_name: str, save_path: str = None) -> None:
        """
        Create SHAP summary plot.
        
        Args:
            model_name (str): Name of the model
            save_path (str, optional): Path to save the plot
        """
        shap_values = self.get_shap_values(model_name)
        
        if shap_values is None:
            return
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, self.X_test, feature_names=self.feature_names, show=False)
        plt.title(f'SHAP Summary Plot - {model_name}')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"SHAP summary plot saved to: {save_path}")
        
        plt.show()
    
    def plot_shap_waterfall(self, model_name: str, instance_idx: int = 0, save_path: str = None) -> None:
        """
        Create SHAP waterfall plot for a specific instance.
        
        Args:
            model_name (str): Name of the model
            instance_idx (int): Index of the instance to explain
            save_path (str, optional): Path to save the plot
        """
        shap_values = self.get_shap_values(model_name)
        
        if shap_values is None:
            return
        
        # Get the explainer for expected value
        explainer = self.shap_explainers[model_name]
        
        plt.figure(figsize=(10, 6))
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values[instance_idx],
                base_values=explainer.expected_value if hasattr(explainer, 'expected_value') else 0,
                data=self.X_test.iloc[instance_idx].values,
                feature_names=self.feature_names
            ),
            show=False
        )
        plt.title(f'SHAP Waterfall Plot - {model_name} (Instance {instance_idx})')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"SHAP waterfall plot saved to: {save_path}")
        
        plt.show()
    
    def get_shap_feature_importance(self, model_name: str) -> pd.DataFrame:
        """
        Get feature importance based on SHAP values.
        
        Args:
            model_name (str): Name of the model
            
        Returns:
            pd.DataFrame: Feature importance dataframe
        """
        shap_values = self.get_shap_values(model_name)
        
        if shap_values is None:
            return pd.DataFrame()
        
        # Calculate mean absolute SHAP values
        feature_importance = np.abs(shap_values).mean(axis=0)
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        logger.info(f"SHAP feature importance computed for {model_name}")
        return importance_df
    
    def explain_instance_with_lime(self, model_name: str, instance_idx: int = 0, 
                                 num_features: int = 10) -> dict:
        """
        Explain a single instance using LIME.
        
        Args:
            model_name (str): Name of the model
            instance_idx (int): Index of the instance to explain
            num_features (int): Number of features to include in explanation
            
        Returns:
            dict: LIME explanation
        """
        if self.lime_explainer is None:
            logger.error("LIME explainer not initialized")
            return {}
        
        model = self.models[model_name]
        instance = self.X_test.iloc[instance_idx].values
        
        try:
            explanation = self.lime_explainer.explain_instance(
                instance,
                model.predict_proba,
                num_features=num_features,
                top_labels=2
            )
            
            # Extract explanation data
            explanation_data = {
                'instance_idx': instance_idx,
                'prediction': model.predict_proba([instance])[0],
                'features': explanation.as_list(label=1),  # Positive class
                'intercept': explanation.intercept[1],
                'score': explanation.score
            }
            
            logger.info(f"LIME explanation generated for {model_name}, instance {instance_idx}")
            return explanation_data
            
        except Exception as e:
            logger.error(f"Failed to generate LIME explanation: {e}")
            return {}
    
    def plot_lime_explanation(self, model_name: str, instance_idx: int = 0, 
                            num_features: int = 10, save_path: str = None) -> None:
        """
        Plot LIME explanation for a specific instance.
        
        Args:
            model_name (str): Name of the model
            instance_idx (int): Index of the instance to explain
            num_features (int): Number of features to include
            save_path (str, optional): Path to save the plot
        """
        explanation_data = self.explain_instance_with_lime(model_name, instance_idx, num_features)
        
        if not explanation_data:
            return
        
        features = explanation_data['features']
        feature_names = [f[0] for f in features]
        feature_values = [f[1] for f in features]
        
        plt.figure(figsize=(10, 6))
        colors = ['red' if x < 0 else 'green' for x in feature_values]
        plt.barh(range(len(feature_names)), feature_values, color=colors, alpha=0.7)
        plt.yticks(range(len(feature_names)), feature_names)
        plt.xlabel('Feature Contribution')
        plt.title(f'LIME Explanation - {model_name} (Instance {instance_idx})')
        plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"LIME explanation plot saved to: {save_path}")
        
        plt.show()
    
    def generate_global_explanations(self, model_name: str) -> dict:
        """
        Generate global explanations for a model.
        
        Args:
            model_name (str): Name of the model
            
        Returns:
            dict: Global explanation summary
        """
        logger.info(f"Generating global explanations for {model_name}")
        
        # SHAP feature importance
        shap_importance = self.get_shap_feature_importance(model_name)
        
        # Model feature importance (if available)
        model = self.models[model_name]
        model_importance = None
        if hasattr(model, 'feature_importances_'):
            model_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
        
        global_explanations = {
            'model_name': model_name,
            'shap_importance': shap_importance,
            'model_importance': model_importance,
            'top_features_shap': shap_importance.head(10)['feature'].tolist(),
            'top_features_model': model_importance.head(10)['feature'].tolist() if model_importance is not None else []
        }
        
        logger.info(f"Global explanations generated for {model_name}")
        return global_explanations
    
    def save_explanations(self, explanations: dict, save_path: str = "models/explanations.joblib") -> None:
        """
        Save explanations to disk.
        
        Args:
            explanations (dict): Explanations to save
            save_path (str): Path to save explanations
        """
        joblib.dump(explanations, save_path)
        logger.info(f"Explanations saved to: {save_path}")


def main():
    """Main function to demonstrate explainability features."""
    # Initialize explainer
    explainer = ModelExplainer()
    
    # Load models and data
    explainer.load_models_and_data()
    
    # Initialize explainers
    explainer.initialize_shap_explainers()
    explainer.initialize_lime_explainer()
    
    # Generate explanations for both models
    all_explanations = {}
    
    for model_name in explainer.models.keys():
        logger.info(f"\n=== Generating explanations for {model_name} ===")
        
        # Global explanations
        global_exp = explainer.generate_global_explanations(model_name)
        all_explanations[model_name] = global_exp
        
        # SHAP plots
        explainer.plot_shap_summary(model_name, f"docs/{model_name}_shap_summary.png")
        explainer.plot_shap_waterfall(model_name, 0, f"docs/{model_name}_shap_waterfall.png")
        
        # LIME explanation
        explainer.plot_lime_explanation(model_name, 0, 10, f"docs/{model_name}_lime_explanation.png")
        
        # Print top features
        print(f"\n{model_name} Top 5 Features (SHAP):")
        print(global_exp['shap_importance'].head().to_string(index=False))
    
    # Save all explanations
    explainer.save_explanations(all_explanations)
    
    logger.info("Model explainability analysis completed!")


if __name__ == "__main__":
    main()

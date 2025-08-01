"""
Data preprocessing pipeline for credit scoring.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer
from category_encoders import TargetEncoder, OneHotEncoder
from imblearn.over_sampling import SMOTE
from pathlib import Path
import joblib
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.config_loader import config
from utils.logger import setup_logger

logger = setup_logger(__name__)


class CreditDataPreprocessor:
    """Comprehensive data preprocessing pipeline for credit scoring."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize the preprocessor with configuration."""
        self.config = config
        self.scalers = {}
        self.encoders = {}
        self.imputers = {}
        self.feature_names = None
        self.target_column = 'default'
        
    def load_data(self, file_path: str) -> pd.DataFrame:
        """
        Load dataset from file.
        
        Args:
            file_path (str): Path to the dataset file
            
        Returns:
            pd.DataFrame: Loaded dataset
        """
        logger.info(f"Loading data from: {file_path}")
        df = pd.read_csv(file_path)
        logger.info(f"Loaded dataset with shape: {df.shape}")
        return df
    
    def split_features_target(self, df: pd.DataFrame) -> tuple:
        """
        Split dataset into features and target.
        
        Args:
            df (pd.DataFrame): Input dataset
            
        Returns:
            tuple: (X, y) features and target
        """
        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]
        
        logger.info(f"Features shape: {X.shape}")
        logger.info(f"Target distribution: {y.value_counts().to_dict()}")
        
        return X, y
    
    def identify_feature_types(self, X: pd.DataFrame) -> dict:
        """
        Identify numerical and categorical features.
        
        Args:
            X (pd.DataFrame): Feature dataframe
            
        Returns:
            dict: Dictionary with 'numerical' and 'categorical' feature lists
        """
        numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = X.select_dtypes(include=['object']).columns.tolist()
        
        feature_types = {
            'numerical': numerical_features,
            'categorical': categorical_features
        }
        
        logger.info(f"Numerical features ({len(numerical_features)}): {numerical_features}")
        logger.info(f"Categorical features ({len(categorical_features)}): {categorical_features}")
        
        return feature_types
    
    def handle_missing_values(self, X: pd.DataFrame, feature_types: dict, fit: bool = True) -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Args:
            X (pd.DataFrame): Feature dataframe
            feature_types (dict): Dictionary with feature types
            fit (bool): Whether to fit the imputers
            
        Returns:
            pd.DataFrame: Dataset with missing values handled
        """
        X_processed = X.copy()
        
        if not self.config.get('preprocessing.handle_missing', True):
            return X_processed
        
        missing_strategy = self.config.get('preprocessing.missing_strategy', 'median')
        
        # Handle numerical features
        if feature_types['numerical']:
            if fit:
                self.imputers['numerical'] = SimpleImputer(strategy=missing_strategy)
                X_processed[feature_types['numerical']] = self.imputers['numerical'].fit_transform(
                    X_processed[feature_types['numerical']]
                )
            else:
                X_processed[feature_types['numerical']] = self.imputers['numerical'].transform(
                    X_processed[feature_types['numerical']]
                )
        
        # Handle categorical features
        if feature_types['categorical']:
            if fit:
                self.imputers['categorical'] = SimpleImputer(strategy='most_frequent')
                X_processed[feature_types['categorical']] = self.imputers['categorical'].fit_transform(
                    X_processed[feature_types['categorical']]
                )
            else:
                X_processed[feature_types['categorical']] = self.imputers['categorical'].transform(
                    X_processed[feature_types['categorical']]
                )
        
        logger.info("Missing values handled")
        return X_processed
    
    def encode_categorical_features(self, X: pd.DataFrame, y: pd.Series, 
                                  feature_types: dict, fit: bool = True) -> pd.DataFrame:
        """
        Encode categorical features.
        
        Args:
            X (pd.DataFrame): Feature dataframe
            y (pd.Series): Target variable
            feature_types (dict): Dictionary with feature types
            fit (bool): Whether to fit the encoders
            
        Returns:
            pd.DataFrame: Dataset with encoded categorical features
        """
        X_processed = X.copy()
        
        if not feature_types['categorical'] or not self.config.get('preprocessing.encode_categorical', True):
            return X_processed
        
        encoding_method = self.config.get('preprocessing.encoding_method', 'target')
        
        if encoding_method == 'target':
            if fit:
                self.encoders['categorical'] = TargetEncoder()
                X_processed[feature_types['categorical']] = self.encoders['categorical'].fit_transform(
                    X_processed[feature_types['categorical']], y
                )
            else:
                X_processed[feature_types['categorical']] = self.encoders['categorical'].transform(
                    X_processed[feature_types['categorical']]
                )
        
        elif encoding_method == 'onehot':
            if fit:
                self.encoders['categorical'] = OneHotEncoder(use_cat_names=True)
                encoded_features = self.encoders['categorical'].fit_transform(
                    X_processed[feature_types['categorical']]
                )
                # Drop original categorical columns and add encoded ones
                X_processed = X_processed.drop(columns=feature_types['categorical'])
                X_processed = pd.concat([X_processed, encoded_features], axis=1)
            else:
                encoded_features = self.encoders['categorical'].transform(
                    X_processed[feature_types['categorical']]
                )
                X_processed = X_processed.drop(columns=feature_types['categorical'])
                X_processed = pd.concat([X_processed, encoded_features], axis=1)
        
        logger.info(f"Categorical features encoded using {encoding_method} method")
        return X_processed
    
    def scale_features(self, X: pd.DataFrame, feature_types: dict, fit: bool = True) -> pd.DataFrame:
        """
        Scale numerical features.
        
        Args:
            X (pd.DataFrame): Feature dataframe
            feature_types (dict): Dictionary with feature types
            fit (bool): Whether to fit the scalers
            
        Returns:
            pd.DataFrame: Dataset with scaled features
        """
        X_processed = X.copy()
        
        if not feature_types['numerical'] or not self.config.get('preprocessing.scale_features', True):
            return X_processed
        
        scaling_method = self.config.get('preprocessing.scaling_method', 'standard')
        
        # Select scaler
        if scaling_method == 'standard':
            scaler_class = StandardScaler
        elif scaling_method == 'minmax':
            scaler_class = MinMaxScaler
        elif scaling_method == 'robust':
            scaler_class = RobustScaler
        else:
            logger.warning(f"Unknown scaling method: {scaling_method}. Using StandardScaler.")
            scaler_class = StandardScaler
        
        # Get numerical columns that exist in current dataframe
        numerical_cols = [col for col in feature_types['numerical'] if col in X_processed.columns]
        
        if numerical_cols:
            if fit:
                self.scalers['numerical'] = scaler_class()
                X_processed[numerical_cols] = self.scalers['numerical'].fit_transform(
                    X_processed[numerical_cols]
                )
            else:
                X_processed[numerical_cols] = self.scalers['numerical'].transform(
                    X_processed[numerical_cols]
                )
        
        logger.info(f"Features scaled using {scaling_method} method")
        return X_processed
    
    def apply_smote(self, X: pd.DataFrame, y: pd.Series) -> tuple:
        """
        Apply SMOTE for handling class imbalance.
        
        Args:
            X (pd.DataFrame): Feature dataframe
            y (pd.Series): Target variable
            
        Returns:
            tuple: (X_resampled, y_resampled)
        """
        if not self.config.get('smote.apply', True):
            return X, y
        
        logger.info(f"Original class distribution: {y.value_counts().to_dict()}")
        
        smote = SMOTE(
            sampling_strategy=self.config.get('smote.sampling_strategy', 'auto'),
            k_neighbors=self.config.get('smote.k_neighbors', 5),
            random_state=self.config.get('smote.random_state', 42)
        )
        
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        logger.info(f"After SMOTE class distribution: {pd.Series(y_resampled).value_counts().to_dict()}")
        logger.info(f"Dataset shape after SMOTE: {X_resampled.shape}")
        
        return X_resampled, y_resampled
    
    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> tuple:
        """
        Fit and transform the training data.
        
        Args:
            X (pd.DataFrame): Training features
            y (pd.Series): Training target
            
        Returns:
            tuple: (X_processed, y_processed)
        """
        logger.info("Starting preprocessing pipeline (fit_transform)")
        
        # Identify feature types
        feature_types = self.identify_feature_types(X)
        
        # Handle missing values
        X_processed = self.handle_missing_values(X, feature_types, fit=True)
        
        # Encode categorical features
        X_processed = self.encode_categorical_features(X_processed, y, feature_types, fit=True)
        
        # Update feature types after encoding (in case of one-hot encoding)
        feature_types = self.identify_feature_types(X_processed)
        
        # Scale features
        X_processed = self.scale_features(X_processed, feature_types, fit=True)
        
        # Store feature names
        self.feature_names = X_processed.columns.tolist()
        
        # Apply SMOTE
        X_processed, y_processed = self.apply_smote(X_processed, y)
        
        logger.info("Preprocessing pipeline completed (fit_transform)")
        return X_processed, y_processed
    
    def transform(self, X: pd.DataFrame, y: pd.Series = None) -> pd.DataFrame:
        """
        Transform new data using fitted preprocessors.
        
        Args:
            X (pd.DataFrame): Features to transform
            y (pd.Series, optional): Target variable (for encoding)
            
        Returns:
            pd.DataFrame: Transformed features
        """
        logger.info("Starting preprocessing pipeline (transform)")
        
        # Identify feature types
        feature_types = self.identify_feature_types(X)
        
        # Handle missing values
        X_processed = self.handle_missing_values(X, feature_types, fit=False)
        
        # Encode categorical features
        X_processed = self.encode_categorical_features(X_processed, y, feature_types, fit=False)
        
        # Update feature types after encoding
        feature_types = self.identify_feature_types(X_processed)
        
        # Scale features
        X_processed = self.scale_features(X_processed, feature_types, fit=False)
        
        logger.info("Preprocessing pipeline completed (transform)")
        return X_processed
    
    def save_preprocessors(self, save_dir: str = "models/") -> None:
        """
        Save fitted preprocessors to disk.
        
        Args:
            save_dir (str): Directory to save preprocessors
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save all preprocessors
        joblib.dump(self.scalers, save_path / "scalers.joblib")
        joblib.dump(self.encoders, save_path / "encoders.joblib")
        joblib.dump(self.imputers, save_path / "imputers.joblib")
        joblib.dump(self.feature_names, save_path / "feature_names.joblib")
        
        logger.info(f"Preprocessors saved to: {save_path}")
    
    def load_preprocessors(self, save_dir: str = "models/") -> None:
        """
        Load fitted preprocessors from disk.
        
        Args:
            save_dir (str): Directory to load preprocessors from
        """
        save_path = Path(save_dir)
        
        self.scalers = joblib.load(save_path / "scalers.joblib")
        self.encoders = joblib.load(save_path / "encoders.joblib")
        self.imputers = joblib.load(save_path / "imputers.joblib")
        self.feature_names = joblib.load(save_path / "feature_names.joblib")
        
        logger.info(f"Preprocessors loaded from: {save_path}")


def main():
    """Main function to test preprocessing pipeline."""
    # Initialize preprocessor
    preprocessor = CreditDataPreprocessor()
    
    # Load data
    data_path = "data/synthetic/credit_data.csv"
    df = preprocessor.load_data(data_path)
    
    # Split features and target
    X, y = preprocessor.split_features_target(df)
    
    # Split into train/test
    test_size = preprocessor.config.get('evaluation.test_size', 0.2)
    random_state = preprocessor.config.get('evaluation.random_state', 42)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    logger.info(f"Train set shape: {X_train.shape}")
    logger.info(f"Test set shape: {X_test.shape}")
    
    # Fit and transform training data
    X_train_processed, y_train_processed = preprocessor.fit_transform(X_train, y_train)
    
    # Transform test data
    X_test_processed = preprocessor.transform(X_test)
    
    logger.info(f"Processed train set shape: {X_train_processed.shape}")
    logger.info(f"Processed test set shape: {X_test_processed.shape}")
    
    # Save preprocessors
    preprocessor.save_preprocessors()
    
    # Save processed data
    processed_data_path = Path("data/processed")
    processed_data_path.mkdir(parents=True, exist_ok=True)
    
    # Convert to DataFrame for saving
    X_train_df = pd.DataFrame(X_train_processed, columns=preprocessor.feature_names)
    X_test_df = pd.DataFrame(X_test_processed, columns=preprocessor.feature_names)
    
    X_train_df.to_csv(processed_data_path / "X_train.csv", index=False)
    X_test_df.to_csv(processed_data_path / "X_test.csv", index=False)
    pd.Series(y_train_processed).to_csv(processed_data_path / "y_train.csv", index=False, header=['default'])
    pd.Series(y_test).to_csv(processed_data_path / "y_test.csv", index=False, header=['default'])
    
    logger.info("Processed data saved to data/processed/")


if __name__ == "__main__":
    main()

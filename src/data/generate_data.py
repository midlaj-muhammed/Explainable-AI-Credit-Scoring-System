"""
Synthetic credit scoring dataset generator.
"""

import pandas as pd
import numpy as np
from faker import Faker
from pathlib import Path
import yaml
from typing import Tuple, Dict, Any
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.config_loader import config
from utils.logger import setup_logger

logger = setup_logger(__name__)


class CreditDataGenerator:
    """Generate synthetic credit scoring dataset with realistic features."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize the data generator with configuration."""
        self.config = config
        self.fake = Faker()
        Faker.seed(self.config.get('data.random_state', 42))
        np.random.seed(self.config.get('data.random_state', 42))
    
    def generate_dataset(self) -> pd.DataFrame:
        """
        Generate synthetic credit scoring dataset.
        
        Returns:
            pd.DataFrame: Generated dataset
        """
        n_samples = self.config.get('synthetic_data.n_samples', 10000)
        default_rate = self.config.get('synthetic_data.default_rate', 0.15)
        
        logger.info(f"Generating {n_samples} samples with {default_rate:.1%} default rate")
        
        # Generate base features
        data = {}
        
        # Demographic features
        data['age'] = np.random.normal(40, 12, n_samples).clip(18, 80).astype(int)
        data['income'] = np.random.lognormal(10.5, 0.8, n_samples).clip(20000, 500000)
        data['employment_length'] = np.random.exponential(5, n_samples).clip(0, 40)
        
        # Credit history features
        data['credit_score'] = np.random.normal(650, 100, n_samples).clip(300, 850).astype(int)
        data['num_credit_lines'] = np.random.poisson(3, n_samples).clip(0, 20)
        data['credit_utilization'] = np.random.beta(2, 5, n_samples)
        data['num_delinquencies'] = np.random.poisson(0.5, n_samples).clip(0, 10)
        data['debt_to_income'] = np.random.beta(2, 3, n_samples) * 0.8
        
        # Loan features
        data['loan_amount'] = np.random.lognormal(9.5, 0.7, n_samples).clip(1000, 100000)
        data['loan_term'] = np.random.choice([12, 24, 36, 48, 60], n_samples, 
                                           p=[0.1, 0.2, 0.4, 0.2, 0.1])
        data['interest_rate'] = np.random.normal(12, 4, n_samples).clip(3, 30)
        
        # Categorical features
        data['home_ownership'] = np.random.choice(
            ['RENT', 'OWN', 'MORTGAGE', 'OTHER'], n_samples,
            p=[0.4, 0.2, 0.35, 0.05]
        )
        
        data['purpose'] = np.random.choice([
            'debt_consolidation', 'credit_card', 'home_improvement', 
            'major_purchase', 'medical', 'vacation', 'other'
        ], n_samples, p=[0.3, 0.2, 0.15, 0.1, 0.1, 0.05, 0.1])
        
        data['employment_status'] = np.random.choice([
            'employed', 'self_employed', 'unemployed', 'retired'
        ], n_samples, p=[0.7, 0.15, 0.1, 0.05])
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Generate target variable with realistic relationships
        df['default'] = self._generate_target(df, default_rate)
        
        logger.info(f"Generated dataset with shape: {df.shape}")
        logger.info(f"Default rate: {df['default'].mean():.3f}")
        
        return df
    
    def _generate_target(self, df: pd.DataFrame, default_rate: float) -> np.ndarray:
        """
        Generate target variable based on feature relationships.
        
        Args:
            df (pd.DataFrame): Feature dataframe
            default_rate (float): Desired default rate
            
        Returns:
            np.ndarray: Binary target variable
        """
        # Create risk score based on features
        risk_score = (
            -0.3 * (df['credit_score'] - 650) / 100 +
            -0.2 * np.log(df['income'] / 50000) +
            0.4 * df['debt_to_income'] +
            0.3 * df['credit_utilization'] +
            0.2 * df['num_delinquencies'] +
            -0.1 * df['employment_length'] / 10 +
            0.1 * (df['loan_amount'] / df['income']) +
            np.random.normal(0, 0.5, len(df))  # Add noise
        )
        
        # Convert to probabilities
        probabilities = 1 / (1 + np.exp(-risk_score))
        
        # Adjust to match desired default rate
        threshold = np.percentile(probabilities, (1 - default_rate) * 100)
        
        return (probabilities > threshold).astype(int)
    
    def save_dataset(self, df: pd.DataFrame, filename: str = "credit_data.csv") -> str:
        """
        Save dataset to file.
        
        Args:
            df (pd.DataFrame): Dataset to save
            filename (str): Output filename
            
        Returns:
            str: Path to saved file
        """
        output_path = Path(self.config.get('data.synthetic_data_path', 'data/synthetic/')) / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        df.to_csv(output_path, index=False)
        logger.info(f"Dataset saved to: {output_path}")
        
        return str(output_path)


def main():
    """Generate and save synthetic credit scoring dataset."""
    generator = CreditDataGenerator()
    
    # Generate dataset
    df = generator.generate_dataset()
    
    # Save dataset
    output_path = generator.save_dataset(df)
    
    # Print basic statistics
    print("\n=== Dataset Summary ===")
    print(f"Shape: {df.shape}")
    print(f"Default rate: {df['default'].mean():.3f}")
    print(f"Saved to: {output_path}")
    
    print("\n=== Feature Statistics ===")
    print(df.describe())
    
    print("\n=== Categorical Features ===")
    categorical_cols = ['home_ownership', 'purpose', 'employment_status']
    for col in categorical_cols:
        print(f"\n{col}:")
        print(df[col].value_counts())


if __name__ == "__main__":
    main()

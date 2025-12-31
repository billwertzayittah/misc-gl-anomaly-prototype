"""
Data Preprocessing Module

Handles feature engineering and data preparation for anomaly detection.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Tuple, Dict
import warnings
warnings.filterwarnings('ignore')


class TransactionPreprocessor:
    """Preprocesses transaction data for anomaly detection."""
    
    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        np.random.seed(random_seed)
        self.feature_columns = None
        self.cost_center_frequency = None
        self.gl_account_frequency = None
        
    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Fit preprocessor and transform data.
        
        Args:
            df: Raw transaction DataFrame
        
        Returns:
            Tuple of (processed DataFrame, feature array)
        """
        df_processed = df.copy()
        
        # Extract temporal features
        df_processed['transaction_date'] = pd.to_datetime(df_processed['transaction_date'])
        df_processed['created_at'] = pd.to_datetime(df_processed['created_at'])
        
        df_processed['year'] = df_processed['transaction_date'].dt.year
        df_processed['month'] = df_processed['transaction_date'].dt.month
        df_processed['day_of_week'] = df_processed['transaction_date'].dt.dayofweek
        df_processed['day_of_month'] = df_processed['transaction_date'].dt.day
        df_processed['is_month_end'] = (df_processed['day_of_month'] >= 25).astype(int)
        df_processed['is_quarter_end'] = df_processed['month'].isin([3, 6, 9, 12]).astype(int)
        
        # Time delta between transaction and creation
        df_processed['creation_delay_hours'] = (
            (df_processed['created_at'] - df_processed['transaction_date']).dt.total_seconds() / 3600
        )
        
        # Amount features
        df_processed['amount_log'] = np.log1p(df_processed['amount'])
        df_processed['amount_sqrt'] = np.sqrt(df_processed['amount'])
        
        # Debit/Credit encoding
        df_processed['is_debit'] = (df_processed['debit_credit_flag'] == 'D').astype(int)
        
        # GL Account features
        df_processed['is_misc_account'] = df_processed['gl_account'].str.contains('9999', na=False).astype(int)
        
        # Cost Center features
        df_processed['cost_center'] = df_processed['cost_center'].fillna('MISSING')
        df_processed['cost_center'] = df_processed['cost_center'].replace(['', '000', 'UNKNOWN'], 'MISSING')
        
        # Calculate cost center frequency (for rarity detection)
        self.cost_center_frequency = df_processed['cost_center'].value_counts().to_dict()
        df_processed['cost_center_frequency'] = df_processed['cost_center'].map(
            lambda x: self.cost_center_frequency.get(x, 0)
        )
        df_processed['is_rare_cost_center'] = (df_processed['cost_center_frequency'] < 10).astype(int)
        df_processed['is_missing_cost_center'] = (df_processed['cost_center'] == 'MISSING').astype(int)
        
        # GL Account frequency
        self.gl_account_frequency = df_processed['gl_account'].value_counts().to_dict()
        df_processed['gl_account_frequency'] = df_processed['gl_account'].map(
            lambda x: self.gl_account_frequency.get(x, 0)
        )
        
        # Transaction Source encoding
        source_risk_map = {
            'System': 0,
            'Payroll': 0,
            'Payments': 1,
            'Payables': 1,
            'Manual': 2,
            'Manual_Journal': 3,
        }
        df_processed['source_risk_score'] = df_processed['transaction_source'].map(
            lambda x: source_risk_map.get(x, 2)
        )
        df_processed['is_manual'] = df_processed['transaction_source'].isin(['Manual', 'Manual_Journal']).astype(int)
        df_processed['is_manual_journal'] = (df_processed['transaction_source'] == 'Manual_Journal').astype(int)
        
        # Journal Source encoding
        journal_risk_map = {
            'Auto': 0,
            'System': 0,
            'User': 2,
            'Spreadsheet Upload': 3,
        }
        df_processed['journal_risk_score'] = df_processed['journal_source'].map(
            lambda x: journal_risk_map.get(x, 2)
        )
        df_processed['is_user_journal'] = df_processed['journal_source'].isin(['User', 'Spreadsheet Upload']).astype(int)
        
        # Description features
        df_processed['description_length'] = df_processed['description'].str.len()
        df_processed['description_word_count'] = df_processed['description'].str.split().str.len()
        
        # Vague description indicators
        vague_keywords = ['adjustment', 'correction', 'misc', 'other', 'various', 'sundry', 
                         'general', 'unclassified', 'to be determined', 'review needed']
        df_processed['has_vague_description'] = df_processed['description'].str.lower().str.contains(
            '|'.join(vague_keywords), na=False, regex=True
        ).astype(int)
        
        # Description quality score (lower = worse)
        df_processed['description_quality'] = (
            (df_processed['description_length'] > 20).astype(int) * 2 +
            (df_processed['description_word_count'] > 3).astype(int) * 2 -
            df_processed['has_vague_description'] * 3
        )
        
        # Amount threshold features (common approval thresholds)
        df_processed['near_10k_threshold'] = ((df_processed['amount'] >= 9000) & 
                                             (df_processed['amount'] < 10000)).astype(int)
        df_processed['near_50k_threshold'] = ((df_processed['amount'] >= 45000) & 
                                              (df_processed['amount'] < 50000)).astype(int)
        df_processed['near_100k_threshold'] = ((df_processed['amount'] >= 90000) & 
                                                (df_processed['amount'] < 100000)).astype(int)
        df_processed['near_threshold'] = (
            df_processed['near_10k_threshold'] | 
            df_processed['near_50k_threshold'] | 
            df_processed['near_100k_threshold']
        ).astype(int)
        
        # Feature selection for ML models
        feature_columns = [
            'amount_log',
            'amount_sqrt',
            'is_debit',
            'is_misc_account',
            'cost_center_frequency',
            'is_rare_cost_center',
            'is_missing_cost_center',
            'gl_account_frequency',
            'source_risk_score',
            'is_manual',
            'is_manual_journal',
            'journal_risk_score',
            'is_user_journal',
            'description_length',
            'description_word_count',
            'has_vague_description',
            'description_quality',
            'near_threshold',
            'year',
            'month',
            'day_of_week',
            'is_month_end',
            'is_quarter_end',
            'creation_delay_hours',
        ]
        
        self.feature_columns = feature_columns
        
        # Create feature array
        X = df_processed[feature_columns].values.astype(np.float32)
        
        # Handle any remaining NaN values
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        return df_processed, X
    
    def transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Transform new data using fitted preprocessor.
        
        Args:
            df: Raw transaction DataFrame
        
        Returns:
            Tuple of (processed DataFrame, feature array)
        """
        if self.cost_center_frequency is None or self.gl_account_frequency is None:
            raise ValueError("Preprocessor must be fitted first. Use fit_transform() instead.")
        
        return self.fit_transform(df)  # For simplicity, we refit on new data too


def load_and_preprocess_data(file_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """
    Load and preprocess transaction data.
    
    Args:
        file_path: Path to CSV file
    
    Returns:
        Tuple of (raw DataFrame, processed DataFrame, feature array)
    """
    df_raw = pd.read_csv(file_path)
    preprocessor = TransactionPreprocessor()
    df_processed, X = preprocessor.fit_transform(df_raw)
    return df_raw, df_processed, X



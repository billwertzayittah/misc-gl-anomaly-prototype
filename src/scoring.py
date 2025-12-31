"""
Risk Scoring Module

Combines model scores with rule-based signals to produce final risk scores.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple


class RiskScorer:
    """Calculates final risk scores combining ML models and rule-based signals."""
    
    def __init__(self):
        self.model_weights = {
            'isolation_forest': 0.3,
            'autoencoder': 0.3,
            'z_score': 0.2,
        }
        self.rule_weight = 0.2  # 20% weight for rule-based signals
    
    def calculate_rule_based_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate rule-based risk signals.
        
        Args:
            df: Processed DataFrame with features
        
        Returns:
            DataFrame with rule-based signal columns
        """
        signals = pd.DataFrame(index=df.index)
        
        # Rule 1: Manual journal + Miscellaneous account
        signals['rule_manual_misc'] = (
            (df['is_manual_journal'] == 1) & 
            (df['is_misc_account'] == 1)
        ).astype(int) * 0.3
        
        # Rule 2: New/rare cost center + High amount
        signals['rule_rare_cost_center_high_amount'] = (
            (df['is_rare_cost_center'] == 1) & 
            (df['amount'] > df['amount'].quantile(0.9))
        ).astype(int) * 0.25
        
        # Rule 3: Weak/vague description
        signals['rule_vague_description'] = (
            df['has_vague_description'] == 1
        ).astype(int) * 0.15
        
        # Rule 4: Amount just below approval thresholds
        signals['rule_near_threshold'] = (
            df['near_threshold'] == 1
        ).astype(int) * 0.2
        
        # Rule 5: One-off transaction pattern
        # (Misc account + rare cost center + vague description)
        signals['rule_one_off'] = (
            (df['is_misc_account'] == 1) &
            (df['is_rare_cost_center'] == 1) &
            (df['has_vague_description'] == 1)
        ).astype(int) * 0.3
        
        # Rule 6: Manual entry with missing cost center
        signals['rule_manual_missing_cc'] = (
            (df['is_manual'] == 1) &
            (df['is_missing_cost_center'] == 1)
        ).astype(int) * 0.2
        
        # Rule 7: High amount + user journal source
        signals['rule_high_amount_user_journal'] = (
            (df['is_user_journal'] == 1) &
            (df['amount'] > df['amount'].quantile(0.95))
        ).astype(int) * 0.25
        
        # Combined rule-based score (sum of all rules, capped at 1.0)
        signals['rule_based_score'] = (
            signals['rule_manual_misc'] +
            signals['rule_rare_cost_center_high_amount'] +
            signals['rule_vague_description'] +
            signals['rule_near_threshold'] +
            signals['rule_one_off'] +
            signals['rule_manual_missing_cc'] +
            signals['rule_high_amount_user_journal']
        ).clip(0, 1.0)
        
        return signals
    
    def calculate_final_risk_scores(
        self, 
        model_scores: Dict[str, np.ndarray],
        rule_signals: pd.DataFrame,
        df: pd.DataFrame
    ) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Calculate final risk scores (0-100 scale).
        
        Args:
            model_scores: Dictionary of model anomaly scores
            rule_signals: DataFrame with rule-based signals
            df: Processed DataFrame
        
        Returns:
            Tuple of (risk_scores array, detailed signals DataFrame)
        """
        # Combine model scores
        model_score = (
            model_scores['isolation_forest'] * self.model_weights['isolation_forest'] +
            model_scores['autoencoder'] * self.model_weights['autoencoder'] +
            model_scores['z_score'] * self.model_weights['z_score']
        )
        
        # Combine with rule-based signals
        rule_score = rule_signals['rule_based_score'].values
        
        # Final risk score: weighted combination
        final_score = (
            model_score * (1 - self.rule_weight) +
            rule_score * self.rule_weight
        )
        
        # Scale to 0-100
        risk_scores = final_score * 100
        
        # Create detailed signals DataFrame
        detailed_signals = pd.DataFrame({
            'risk_score': risk_scores,
            'model_score': model_score * 100,
            'rule_score': rule_score * 100,
            'if_score': model_scores['isolation_forest'] * 100,
            'ae_score': model_scores['autoencoder'] * 100,
            'z_score': model_scores['z_score'] * 100,
        })
        
        # Add individual rule flags
        for col in rule_signals.columns:
            if col.startswith('rule_') and col != 'rule_based_score':
                detailed_signals[col] = rule_signals[col]
        
        return risk_scores, detailed_signals


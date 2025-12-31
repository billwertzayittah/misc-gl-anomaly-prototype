"""
Explainability Module

Generates human-readable explanations for flagged transactions.
"""

import pandas as pd
import numpy as np
from typing import List, Dict


class ExplanationGenerator:
    """Generates explanations for anomaly flags."""
    
    def __init__(self):
        self.rule_descriptions = {
            'rule_manual_misc': 'Manual journal entry posted to Miscellaneous account',
            'rule_rare_cost_center_high_amount': 'High-value transaction to rare or new cost center',
            'rule_vague_description': 'Transaction has vague or generic description',
            'rule_near_threshold': 'Transaction amount is just below common approval threshold',
            'rule_one_off': 'One-off transaction pattern (Misc account + rare cost center + vague description)',
            'rule_manual_missing_cc': 'Manual entry with missing or unclassified cost center',
            'rule_high_amount_user_journal': 'High-value transaction entered via user journal (not system-generated)',
        }
    
    def generate_explanation(
        self, 
        row: pd.Series, 
        detailed_signals: pd.Series,
        risk_score: float
    ) -> str:
        """
        Generate human-readable explanation for a flagged transaction.
        
        Args:
            row: Transaction row from processed DataFrame
            detailed_signals: Detailed signals row
            risk_score: Final risk score
        
        Returns:
            Explanation string
        """
        factors = []
        
        # Check rule-based factors
        for rule_col, description in self.rule_descriptions.items():
            if rule_col in detailed_signals.index and detailed_signals[rule_col] > 0:
                factors.append(description)
        
        # Check model scores
        if detailed_signals.get('if_score', 0) > 70:
            factors.append('Isolation Forest detected unusual pattern compared to historical transactions')
        
        if detailed_signals.get('ae_score', 0) > 70:
            factors.append('Autoencoder reconstruction error indicates deviation from normal patterns')
        
        if detailed_signals.get('z_score', 0) > 70:
            factors.append('Statistical analysis shows significant deviation from expected values')
        
        # Add contextual details
        if row.get('is_misc_account', 0) == 1:
            factors.append('Transaction classified as Miscellaneous (last-resort classification)')
        
        if row.get('is_manual_journal', 0) == 1:
            factors.append('Manual journal entry (higher manipulation risk than system-generated)')
        
        if row.get('is_rare_cost_center', 0) == 1:
            factors.append('Cost center is rarely used or newly created')
        
        if row.get('has_vague_description', 0) == 1:
            factors.append(f'Description is vague: "{row.get("description", "N/A")}"')
        
        if row.get('near_threshold', 0) == 1:
            amount = row.get('amount', 0)
            factors.append(f'Amount (${amount:,.2f}) is just below common approval threshold')
        
        # If no specific factors found, provide generic explanation
        if len(factors) == 0:
            factors.append('Multiple anomaly detection models flagged this transaction as unusual')
        
        # Select top 3-5 factors
        top_factors = factors[:5]
        
        # Build explanation
        explanation_parts = [
            f"Risk Score: {risk_score:.1f}/100. ",
            "Top contributing factors: ",
            "; ".join(top_factors) + "."
        ]
        
        return "".join(explanation_parts)
    
    def generate_explanations_batch(
        self,
        df: pd.DataFrame,
        detailed_signals: pd.DataFrame,
        risk_scores: np.ndarray
    ) -> pd.Series:
        """
        Generate explanations for a batch of transactions.
        
        Args:
            df: Processed DataFrame
            detailed_signals: Detailed signals DataFrame
            risk_scores: Risk scores array
        
        Returns:
            Series of explanation strings
        """
        explanations = []
        
        for idx in df.index:
            row = df.loc[idx]
            signals_row = detailed_signals.loc[idx]
            score = risk_scores[df.index.get_loc(idx)]
            
            explanation = self.generate_explanation(row, signals_row, score)
            explanations.append(explanation)
        
        return pd.Series(explanations, index=df.index)



#!/usr/bin/env python3
"""
Complete Pipeline Runner - Runs the full anomaly detection pipeline
This is easier than running the notebook cell by cell.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from preprocessing import TransactionPreprocessor
from models import AnomalyDetector
from scoring import RiskScorer
from explainability import ExplanationGenerator

# Set random seed
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

print("=" * 70)
print("FINANCIAL ANOMALY DETECTION PIPELINE")
print("=" * 70)
print()

# Step 1: Load data
print("Step 1: Loading transaction data...")
data_path = Path('data/synthetic_transactions.csv')
if not data_path.exists():
    print(f"ERROR: Data file not found at {data_path}")
    print("Please run: python3 src/generate_data.py")
    sys.exit(1)

df_raw = pd.read_csv(data_path)
print(f"✓ Loaded {len(df_raw):,} transactions")
print(f"  Date range: {df_raw['transaction_date'].min()} to {df_raw['transaction_date'].max()}")
print()

# Step 2: Preprocess
print("Step 2: Preprocessing data (this may take 30-60 seconds)...")
preprocessor = TransactionPreprocessor(random_seed=RANDOM_SEED)
df_processed, X = preprocessor.fit_transform(df_raw)
print(f"✓ Preprocessing complete")
print(f"  Processed data shape: {df_processed.shape}")
print(f"  Feature array shape: {X.shape}")
print(f"  Features created: {len(preprocessor.feature_columns)}")
print()

# Step 3: Train models
print("Step 3: Training anomaly detection models (this may take 1-2 minutes)...")
print("  - Training Isolation Forest...")
print("  - Training Autoencoder (neural network)...")
print("  - Calculating Z-score statistics...")
detector = AnomalyDetector(random_seed=RANDOM_SEED)
detector.fit(X, contamination=0.1)
print("✓ Models trained successfully!")
print()

# Step 4: Calculate scores
print("Step 4: Calculating anomaly scores...")
model_scores = detector.predict_scores(X)
print(f"✓ Scores calculated")
print(f"  Isolation Forest: {model_scores['isolation_forest'].min():.3f} to {model_scores['isolation_forest'].max():.3f}")
print(f"  Autoencoder: {model_scores['autoencoder'].min():.3f} to {model_scores['autoencoder'].max():.3f}")
print(f"  Z-score: {model_scores['z_score'].min():.3f} to {model_scores['z_score'].max():.3f}")
print()

# Step 5: Calculate rule-based signals
print("Step 5: Calculating rule-based risk signals...")
scorer = RiskScorer()
rule_signals = scorer.calculate_rule_based_signals(df_processed)
print(f"✓ Rule-based signals calculated")
print(f"  Active rule flags: {rule_signals.drop('rule_based_score', axis=1).sum().sum():.0f}")
print()

# Step 6: Calculate final risk scores
print("Step 6: Calculating final risk scores...")
risk_scores, detailed_signals = scorer.calculate_final_risk_scores(
    model_scores, rule_signals, df_processed
)
print(f"✓ Risk scores calculated")
print(f"  Risk scores: min={risk_scores.min():.1f}, max={risk_scores.max():.1f}, mean={risk_scores.mean():.1f}")
print()

# Step 7: Generate explanations
print("Step 7: Generating explanations for flagged transactions...")
threshold = 50
flagged_mask = risk_scores >= threshold
flagged_count = flagged_mask.sum()

print(f"  Threshold: {threshold}")
print(f"  Flagged transactions: {flagged_count} ({flagged_count/len(df_processed)*100:.1f}%)")
print()

if flagged_count > 0:
    explainer = ExplanationGenerator()
    explanations = explainer.generate_explanations_batch(
        df_processed[flagged_mask],
        detailed_signals[flagged_mask],
        risk_scores[flagged_mask]
    )
    print("✓ Explanations generated")
    print()
    
    # Step 8: Create output
    print("Step 8: Creating output files...")
    df_output = df_processed[flagged_mask].copy()
    df_output['risk_score'] = risk_scores[flagged_mask]
    df_output['explanation'] = explanations.values
    
    # Select relevant columns
    output_columns = [
        'transaction_id',
        'transaction_date',
        'amount',
        'debit_credit_flag',
        'gl_account',
        'cost_center',
        'transaction_source',
        'journal_source',
        'description',
        'created_by',
        'risk_score',
        'explanation'
    ]
    
    df_output_final = df_output[output_columns].copy()
    
    # Create outputs directory
    outputs_dir = Path('outputs')
    outputs_dir.mkdir(exist_ok=True)
    
    # Save flagged transactions
    output_path = outputs_dir / 'flagged_misc_transactions.csv'
    df_output_final.to_csv(output_path, index=False)
    print(f"✓ Saved flagged transactions to: {output_path}")
    
    # Save detailed signals
    detailed_output_path = outputs_dir / 'detailed_signals.csv'
    detailed_signals_all = detailed_signals.copy()
    detailed_signals_all['transaction_id'] = df_processed['transaction_id'].values
    detailed_signals_all.to_csv(detailed_output_path, index=False)
    print(f"✓ Saved detailed signals to: {detailed_output_path}")
    print()
    
    # Step 9: Summary statistics
    print("=" * 70)
    print("SUMMARY OF FLAGGED TRANSACTIONS")
    print("=" * 70)
    print()
    print(f"Total Flagged: {len(df_output_final):,}")
    print()
    
    print("By GL Account Type:")
    misc_flagged = df_output_final['gl_account'].str.contains('9999', na=False).sum()
    normal_flagged = (~df_output_final['gl_account'].str.contains('9999', na=False)).sum()
    print(f"  Miscellaneous accounts: {misc_flagged} ({misc_flagged/len(df_output_final)*100:.1f}%)")
    print(f"  Normal accounts: {normal_flagged} ({normal_flagged/len(df_output_final)*100:.1f}%)")
    print()
    
    print("Risk Score Statistics:")
    print(f"  Mean: {df_output_final['risk_score'].mean():.1f}")
    print(f"  Median: {df_output_final['risk_score'].median():.1f}")
    print(f"  Min: {df_output_final['risk_score'].min():.1f}")
    print(f"  Max: {df_output_final['risk_score'].max():.1f}")
    print()
    
    print("Amount Statistics (Flagged Transactions):")
    print(f"  Mean: ${df_output_final['amount'].mean():,.2f}")
    print(f"  Median: ${df_output_final['amount'].median():,.2f}")
    print(f"  Total: ${df_output_final['amount'].sum():,.2f}")
    print()
    
    print("Top 5 Flagged Transactions (by Risk Score):")
    top_5 = df_output_final.nlargest(5, 'risk_score')
    for idx, row in top_5.iterrows():
        print(f"\n  {row['transaction_id']}: Risk Score {row['risk_score']:.1f}")
        print(f"    Amount: ${row['amount']:,.2f} | Account: {row['gl_account']}")
        print(f"    Reason: {row['explanation'][:100]}...")
    print()
    
    print("=" * 70)
    print("PIPELINE COMPLETE!")
    print("=" * 70)
    print()
    print(f"✓ Results saved to: {output_path}")
    print(f"✓ You can open this file in Excel to review flagged transactions")
    print(f"✓ Sort by 'risk_score' column (highest first) to see most risky transactions")
    print()
    
else:
    print("⚠ No transactions flagged above threshold of 50")
    print("  You may want to lower the threshold or check your data")
    print()


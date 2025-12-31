#!/usr/bin/env python3
"""
Simple test script to check if the anomaly detection system works.
This will help diagnose any issues.
"""

import sys
from pathlib import Path

print("=" * 60)
print("SYSTEM DIAGNOSTIC TEST")
print("=" * 60)
print()

# Test 1: Check Python version
print("1. Checking Python version...")
print(f"   Python version: {sys.version}")
print("   ✓ Python is available")
print()

# Test 2: Check if data file exists
print("2. Checking data file...")
data_path = Path('data/synthetic_transactions.csv')
if data_path.exists():
    print(f"   ✓ Data file exists: {data_path}")
    print(f"   File size: {data_path.stat().st_size / 1024 / 1024:.2f} MB")
else:
    print(f"   ✗ Data file NOT found: {data_path}")
    print("   You need to run: python3 src/generate_data.py")
    sys.exit(1)
print()

# Test 3: Try importing required packages
print("3. Checking Python packages...")
try:
    import pandas as pd
    print("   ✓ pandas imported")
except ImportError as e:
    print(f"   ✗ pandas NOT installed: {e}")
    sys.exit(1)

try:
    import numpy as np
    print("   ✓ numpy imported")
except ImportError as e:
    print(f"   ✗ numpy NOT installed: {e}")
    sys.exit(1)

try:
    import sklearn
    print("   ✓ scikit-learn imported")
except ImportError as e:
    print(f"   ✗ scikit-learn NOT installed: {e}")
    sys.exit(1)

try:
    import torch
    print("   ✓ torch (PyTorch) imported")
except ImportError as e:
    print(f"   ✗ torch NOT installed: {e}")
    sys.exit(1)

try:
    import matplotlib
    print("   ✓ matplotlib imported")
except ImportError as e:
    print(f"   ✗ matplotlib NOT installed: {e}")
    sys.exit(1)
print()

# Test 4: Try loading data
print("4. Testing data loading...")
try:
    df = pd.read_csv(data_path)
    print(f"   ✓ Data loaded successfully")
    print(f"   Number of transactions: {len(df):,}")
    print(f"   Columns: {list(df.columns)}")
except Exception as e:
    print(f"   ✗ Error loading data: {e}")
    sys.exit(1)
print()

# Test 5: Try importing source modules
print("5. Testing source code modules...")
sys.path.insert(0, str(Path('src')))
try:
    from preprocessing import TransactionPreprocessor
    print("   ✓ preprocessing module imported")
except Exception as e:
    print(f"   ✗ Error importing preprocessing: {e}")
    sys.exit(1)

try:
    from models import AnomalyDetector
    print("   ✓ models module imported")
except Exception as e:
    print(f"   ✗ Error importing models: {e}")
    sys.exit(1)

try:
    from scoring import RiskScorer
    print("   ✓ scoring module imported")
except Exception as e:
    print(f"   ✗ Error importing scoring: {e}")
    sys.exit(1)

try:
    from explainability import ExplanationGenerator
    print("   ✓ explainability module imported")
except Exception as e:
    print(f"   ✗ Error importing explainability: {e}")
    sys.exit(1)
print()

# Test 6: Try preprocessing a small sample
print("6. Testing preprocessing (small sample)...")
try:
    sample_df = df.head(100).copy()
    preprocessor = TransactionPreprocessor(random_seed=42)
    df_processed, X = preprocessor.fit_transform(sample_df)
    print(f"   ✓ Preprocessing successful")
    print(f"   Processed shape: {df_processed.shape}")
    print(f"   Feature array shape: {X.shape}")
except Exception as e:
    print(f"   ✗ Error in preprocessing: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
print()

# Test 7: Try training models (small sample)
print("7. Testing model training (small sample)...")
try:
    detector = AnomalyDetector(random_seed=42)
    detector.fit(X, contamination=0.1)
    print("   ✓ Models trained successfully")
except Exception as e:
    print(f"   ✗ Error training models: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
print()

# Test 8: Try getting scores
print("8. Testing score prediction...")
try:
    scores = detector.predict_scores(X)
    print("   ✓ Score prediction successful")
    print(f"   Isolation Forest scores: {scores['isolation_forest'].min():.3f} to {scores['isolation_forest'].max():.3f}")
    print(f"   Autoencoder scores: {scores['autoencoder'].min():.3f} to {scores['autoencoder'].max():.3f}")
    print(f"   Z-score scores: {scores['z_score'].min():.3f} to {scores['z_score'].max():.3f}")
except Exception as e:
    print(f"   ✗ Error getting scores: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
print()

print("=" * 60)
print("ALL TESTS PASSED! ✓")
print("=" * 60)
print()
print("Your system appears to be working correctly.")
print("You can now run the notebook: jupyter notebook notebooks/anomaly_detection.ipynb")
print()


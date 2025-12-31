#!/bin/bash
# Quick start script for the anomaly detection pipeline

set -e

echo "=========================================="
echo "Financial Anomaly Detection Pipeline"
echo "=========================================="
echo ""

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Error: python3 not found. Please install Python 3.8 or higher."
    exit 1
fi

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -q -r requirements.txt

# Generate data if it doesn't exist
if [ ! -f "data/synthetic_transactions.csv" ]; then
    echo "Generating synthetic transaction data..."
    python3 src/generate_data.py
else
    echo "Data file already exists. Skipping data generation."
fi

# Create outputs directory if it doesn't exist
mkdir -p outputs

echo ""
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Run EDA: jupyter notebook notebooks/EDA.ipynb"
echo "2. Run detection: jupyter notebook notebooks/anomaly_detection.ipynb"
echo "3. Start API: uvicorn api.main:app --host 0.0.0.0 --port 8000"
echo ""



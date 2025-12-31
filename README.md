[![Open Notebook](https://img.shields.io/badge/Open%20Notebook-blue?logo=github)](notebooks/anomaly_detection.ipynb)

View the full pipeline with charts, evaluation, and flagged results:  
👉 [anomaly_detection.ipynb](notebooks/anomaly_detection.ipynb)

---

# Financial Anomaly Detection System# Financial Anomaly Detection System

A generalized, unsupervised financial anomaly detection system for accounting transactions derived from ERP systems (Oracle E-Business Suite style).

## ⚠️ IMPORTANT DISCLAIMERS

### Data Handling
- **This system uses ONLY synthetic data.** No real company data is used, reproduced, or inferred.
- All transaction data is generated synthetically for demonstration purposes.
- The system is designed to be company-agnostic and anonymized.

### Purpose & Limitations
- **This is NOT fraud detection.** This system identifies accounting risk and anomalies to assist internal review, audit preparation, and accounting quality assurance.
- **This system does NOT:**
  - Label outputs as "fraud"
  - Auto-correct entries
  - Generate ERP write-backs
  - Make automated decisions
- **Human review remains mandatory** for all flagged transactions.

### Ethical Use
This system is designed for:
- Internal accounting quality assurance
- Audit preparation assistance
- Risk identification and prioritization
- Educational and research purposes

## Overview

The system detects unusual, poorly classified, or high-risk transactions with special attention to:
- "Miscellaneous" postings
- Weak or vague descriptions
- Manual journal entries
- Transactions with missing or rare cost centers
- Amounts near approval thresholds

### Key Features

1. **Unsupervised Learning Models:**
   - Isolation Forest
   - Autoencoder (Neural Network)
   - Statistical Z-score analysis

2. **Rule-Based Risk Signals:**
   - Manual journal + Miscellaneous account
   - New/rare cost center + high amount
   - Weak or generic descriptions
   - Amounts just below approval thresholds
   - One-off transaction patterns

3. **Explainability:**
   - Every flagged transaction includes:
     - Risk score (0-100)
     - Top 3-5 contributing factors in plain accounting language
   - No black-box outputs

4. **Reproducibility:**
   - Fixed random seeds
   - Deterministic outputs
   - Full audit trail

## Project Structure

```
.
├── data/
│   └── synthetic_transactions.csv          # Synthetic transaction data
├── notebooks/
│   ├── EDA.ipynb                           # Exploratory data analysis
│   └── anomaly_detection.ipynb              # Main detection pipeline
├── src/
│   ├── generate_data.py                    # Synthetic data generator
│   ├── preprocessing.py                    # Data preprocessing and feature engineering
│   ├── models.py                           # Anomaly detection models
│   ├── scoring.py                          # Risk scoring and rule-based signals
│   └── explainability.py                   # Explanation generation
├── api/
│   └── main.py                             # FastAPI endpoint
├── outputs/
│   ├── flagged_misc_transactions.csv       # Flagged transactions with explanations
│   └── detailed_signals.csv                # Detailed scoring signals
├── requirements.txt                        # Python dependencies
└── README.md                               # This file
```

## Setup

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Clone or download this repository**

2. **Create a virtual environment (recommended):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Step 1: Generate Synthetic Data

```bash
python3 src/generate_data.py
```

This creates `data/synthetic_transactions.csv` with 10,000 synthetic transactions.

### Step 2: Run Exploratory Data Analysis (Optional)

```bash
jupyter notebook notebooks/EDA.ipynb
```

### Step 3: Run Anomaly Detection Pipeline

```bash
jupyter notebook notebooks/anomaly_detection.ipynb
```

Or run the notebook programmatically:
```bash
jupyter nbconvert --to notebook --execute notebooks/anomaly_detection.ipynb --output anomaly_detection_executed.ipynb
```

This will:
1. Load and preprocess the data
2. Train the anomaly detection models
3. Calculate risk scores
4. Generate explanations
5. Save flagged transactions to `outputs/flagged_misc_transactions.csv`

### Step 4: Start the API Server (Optional)

```bash
cd api
python3 main.py
```

Or using uvicorn directly:
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

#### API Endpoints

- `GET /` - API information
- `GET /health` - Health check
- `POST /score` - Score a single transaction

#### Example API Request

```bash
curl -X POST "http://localhost:8000/score" \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "TXN-000001",
    "transaction_date": "2024-01-15",
    "amount": 50000.00,
    "debit_credit_flag": "D",
    "gl_account": "9999-001",
    "cost_center": "CC-999",
    "transaction_source": "Manual_Journal",
    "journal_source": "User",
    "description": "adjustment",
    "batch_id": "BATCH-1234",
    "created_by": "JDOE",
    "created_at": "2024-01-15 10:30:00"
  }'
```

## Model Architecture

### Preprocessing

The preprocessing module extracts features including:
- Temporal features (year, month, day of week, month-end, quarter-end)
- Amount transformations (log, sqrt)
- GL account and cost center features
- Transaction source risk encoding
- Description quality metrics
- Threshold proximity indicators

### Anomaly Detection Models

1. **Isolation Forest** (30% weight)
   - Detects outliers by isolating them in feature space
   - Effective for high-dimensional data

2. **Autoencoder** (30% weight)
   - Neural network that learns to reconstruct normal patterns
   - High reconstruction error indicates anomalies

3. **Z-score Analysis** (20% weight)
   - Statistical deviation from expected values
   - Contextual, not global

### Rule-Based Signals (20% weight)

Seven rule-based risk signals:
1. Manual journal + Miscellaneous account
2. Rare cost center + High amount
3. Vague description
4. Amount near approval threshold
5. One-off transaction pattern
6. Manual entry + Missing cost center
7. High amount + User journal source

### Final Risk Score

Final risk score (0-100) = Weighted combination of:
- Model scores (80%)
- Rule-based signals (20%)

## Evaluation

The system is evaluated using Precision@100:
- Top 100 transactions by risk score are analyzed
- Target: ≥ 60% contain high-risk patterns
- Evaluation metrics logged in the notebook

## Output Format

### Flagged Transactions CSV

Columns:
- `transaction_id`: Unique transaction identifier
- `transaction_date`: Transaction date
- `amount`: Transaction amount
- `debit_credit_flag`: D or C
- `gl_account`: GL account code
- `cost_center`: Cost center code
- `transaction_source`: Source of transaction
- `journal_source`: Journal entry source
- `description`: Transaction description
- `created_by`: User who created the transaction
- `risk_score`: Risk score (0-100)
- `explanation`: Human-readable explanation

### Example Explanation

```
Risk Score: 75.3/100. Top contributing factors: Manual journal entry posted to Miscellaneous account; Transaction has vague or generic description; Description is vague: "adjustment"; Transaction classified as Miscellaneous (last-resort classification).
```

## Reproducibility

- Random seed: 42 (set in all modules)
- Deterministic model training
- Fixed data generation parameters
- All random operations use the same seed

## Security & Ethics

### Data Privacy
- No real company data is used
- All data is synthetic and anonymized
- No PII or sensitive information

### System Limitations
- This is a risk identification tool, not a decision-making system
- All flagged transactions require human review
- The system does not make automated corrections
- False positives are expected and acceptable

### Audit Trail
- All model parameters are logged
- Random seeds are documented
- Feature engineering steps are transparent
- Explanations are human-readable

## Troubleshooting

### Common Issues

1. **Import errors:**
   - Ensure you're running from the project root directory
   - Check that all dependencies are installed: `pip install -r requirements.txt`

2. **Data not found:**
   - Run `python3 src/generate_data.py` first to generate synthetic data

3. **API startup fails:**
   - Ensure data file exists at `data/synthetic_transactions.csv`
   - Check that models can be loaded (run notebook first)

4. **Low precision scores:**
   - This is expected with synthetic data
   - Adjust threshold in notebook if needed
   - Review rule weights in `scoring.py`

## Contributing

This is a prototype system. For production use:
1. Validate on real (anonymized) data
2. Adjust model parameters based on domain expertise
3. Add domain-specific rules
4. Implement proper logging and monitoring
5. Add unit tests
6. Set up CI/CD pipeline

## License

This project is provided as-is for educational and research purposes.

## Contact

For questions or issues, please refer to the project documentation or create an issue in the repository.

---

**Remember:** This system is designed to assist human reviewers, not replace them. Always review flagged transactions with appropriate accounting expertise.



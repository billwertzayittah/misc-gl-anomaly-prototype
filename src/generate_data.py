"""
Synthetic ERP Transaction Data Generator

Generates realistic transaction data inspired by Oracle E-Business Suite structure.
All data is synthetic and anonymized.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from typing import List, Tuple

# Set random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED) 


def generate_synthetic_transactions(n_transactions: int = 10000, 
                                   start_date: str = "2023-01-01",
                                   end_date: str = "2024-12-31") -> pd.DataFrame:
    """
    Generate synthetic ERP transaction data.
    
    Args:
        n_transactions: Number of transactions to generate
        start_date: Start date for transactions
        end_date: End date for transactions
    
    Returns:
        DataFrame with synthetic transaction data
    """
    
    # Date range
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    date_range = (end - start).days
    
    # GL Accounts (mix of normal and miscellaneous)
    normal_accounts = [
        "4000-001",  # Rent Expense
        "5000-001",  # Salaries Expense
        "5100-001",  # Utilities Expense
        "5200-001",  # Office Supplies
        "5300-001",  # Professional Services
        "5400-001",  # Travel Expense
        "5500-001",  # Marketing Expense
        "6000-001",  # Cost of Goods Sold
        "7000-001",  # Revenue
        "8000-001",  # Interest Income
    ]
    
    misc_accounts = [
        "9999-001",  # Miscellaneous Expense
        "9999-002",  # Other Expenses
        "9999-003",  # Unclassified
    ]
    
    all_accounts = normal_accounts + misc_accounts
    
    # Cost Centers
    stable_cost_centers = ["CC-100", "CC-200", "CC-300", "CC-400", "CC-500"]
    rare_cost_centers = ["CC-999", "CC-XXX", "UNKNOWN", "000", ""]
    all_cost_centers = stable_cost_centers + rare_cost_centers
    
    # Transaction Sources
    transaction_sources = ["Payables", "Payments", "Payroll", "Manual", "Manual_Journal", "System"]
    
    # Journal Sources
    journal_sources = ["Auto", "System", "User", "Spreadsheet Upload"]
    
    # Users
    users = ["SYSTEM", "JDOE", "ASMITH", "BJONES", "ADMIN", "FINANCE01"]
    
    # Descriptions (mix of good and vague)
    good_descriptions = [
        "Monthly rent payment - Office building",
        "Employee salary - January 2024",
        "Electricity bill - Q1 2024",
        "Office supplies - Stationery",
        "Legal consultation fees",
        "Business travel - Conference attendance",
        "Marketing campaign - Digital ads",
        "Inventory purchase - Raw materials",
        "Customer invoice payment",
        "Interest income - Savings account",
    ]
    
    vague_descriptions = [
        "adjustment",
        "correction",
        "misc",
        "other",
        "various",
        "sundry",
        "general",
        "unclassified",
        "to be determined",
        "review needed",
    ]
    
    all_descriptions = good_descriptions + vague_descriptions
    
    transactions = []
    
    # Generate transactions
    for i in range(n_transactions):
        transaction_id = f"TXN-{i+1:06d}"
        
        # Transaction date (with some seasonality)
        days_offset = np.random.randint(0, date_range)
        transaction_date = start + timedelta(days=days_offset)
        
        # Amount (log-normal distribution, with some very high outliers)
        if np.random.random() < 0.05:  # 5% chance of high-value transaction
            amount = np.random.lognormal(mean=8, sigma=1.5)
        else:
            amount = np.random.lognormal(mean=5, sigma=1.2)
        amount = round(amount, 2)
        
        # Debit/Credit flag
        debit_credit_flag = np.random.choice(["D", "C"], p=[0.6, 0.4])
        
        # GL Account (bias towards normal accounts, but some misc)
        if np.random.random() < 0.15:  # 15% chance of misc account
            gl_account = np.random.choice(misc_accounts)
        else:
            gl_account = np.random.choice(normal_accounts)
        
        # Cost Center (mostly stable, some rare)
        if np.random.random() < 0.10:  # 10% chance of rare/missing cost center
            cost_center = np.random.choice(rare_cost_centers)
        else:
            cost_center = np.random.choice(stable_cost_centers)
        
        # Transaction Source
        if gl_account in misc_accounts:
            # Misc accounts more likely to be manual
            transaction_source = np.random.choice(
                ["Manual", "Manual_Journal", "Payables", "System"],
                p=[0.4, 0.3, 0.2, 0.1]
            )
        else:
            transaction_source = np.random.choice(transaction_sources, p=[0.3, 0.2, 0.2, 0.1, 0.1, 0.1])
        
        # Journal Source
        if transaction_source in ["Manual", "Manual_Journal"]:
            journal_source = np.random.choice(["User", "Spreadsheet Upload"], p=[0.7, 0.3])
        else:
            journal_source = np.random.choice(["Auto", "System"], p=[0.5, 0.5])
        
        # Description (vague descriptions more likely with misc accounts)
        if gl_account in misc_accounts and np.random.random() < 0.6:
            description = np.random.choice(vague_descriptions)
        else:
            description = np.random.choice(all_descriptions)
        
        # Add some noise to descriptions (typos, inconsistent casing)
        if np.random.random() < 0.1:
            description = description.upper()
        elif np.random.random() < 0.1:
            description = description.lower()
        
        # Batch ID
        batch_id = f"BATCH-{np.random.randint(1000, 9999)}"
        
        # Created by
        if transaction_source in ["Manual", "Manual_Journal"]:
            created_by = np.random.choice(["JDOE", "ASMITH", "BJONES", "FINANCE01"], p=[0.3, 0.3, 0.2, 0.2])
        else:
            created_by = np.random.choice(["SYSTEM", "ADMIN"], p=[0.8, 0.2])
        
        # Created at (slightly after transaction date)
        hours_offset = np.random.randint(0, 48)
        created_at = transaction_date + timedelta(hours=hours_offset)
        
        transactions.append({
            "transaction_id": transaction_id,
            "transaction_date": transaction_date.strftime("%Y-%m-%d"),
            "amount": amount,
            "debit_credit_flag": debit_credit_flag,
            "gl_account": gl_account,
            "cost_center": cost_center if cost_center else None,
            "transaction_source": transaction_source,
            "journal_source": journal_source,
            "description": description,
            "batch_id": batch_id,
            "created_by": created_by,
            "created_at": created_at.strftime("%Y-%m-%d %H:%M:%S"),
        })
    
    df = pd.DataFrame(transactions)
    
    # Inject some deliberate anomalies
    n_anomalies = int(n_transactions * 0.05)  # 5% anomalies
    anomaly_indices = np.random.choice(df.index, size=n_anomalies, replace=False)
    
    for idx in anomaly_indices:
        # Anomaly type 1: Manual journal + Misc + High amount
        if np.random.random() < 0.3:
            df.at[idx, "transaction_source"] = "Manual_Journal"
            df.at[idx, "gl_account"] = np.random.choice(misc_accounts)
            df.at[idx, "amount"] = np.random.lognormal(mean=9, sigma=1.0)
            df.at[idx, "description"] = np.random.choice(vague_descriptions)
        
        # Anomaly type 2: New cost center + High amount
        elif np.random.random() < 0.3:
            df.at[idx, "cost_center"] = "CC-NEW-" + str(np.random.randint(1000, 9999))
            df.at[idx, "amount"] = np.random.lognormal(mean=8.5, sigma=1.0)
        
        # Anomaly type 3: Amount just below common thresholds
        elif np.random.random() < 0.2:
            threshold = np.random.choice([10000, 50000, 100000])
            df.at[idx, "amount"] = threshold * 0.95
        
        # Anomaly type 4: One-off transaction pattern
        elif np.random.random() < 0.2:
            df.at[idx, "gl_account"] = np.random.choice(misc_accounts)
            df.at[idx, "cost_center"] = np.random.choice(rare_cost_centers)
            df.at[idx, "description"] = np.random.choice(vague_descriptions)
    
    return df


if __name__ == "__main__":
    print("Generating synthetic transaction data...")
    df = generate_synthetic_transactions(n_transactions=10000)
    
    output_path = "data/synthetic_transactions.csv"
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} transactions")
    print(f"Saved to {output_path}")
    print(f"\nData shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nColumn info:")
    print(df.info())



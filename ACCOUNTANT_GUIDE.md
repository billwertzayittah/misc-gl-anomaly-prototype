# Financial Anomaly Detection System - Guide for Accountants

## What This System Does (In Simple Terms)

Think of this system as a **smart assistant** that looks through your accounting transactions and flags ones that look unusual or risky. It's like having an experienced auditor review every transaction and highlight the ones that need a closer look.

### What It's NOT:
- ❌ It does NOT say "this is fraud" - it only says "this looks unusual"
- ❌ It does NOT automatically fix anything
- ❌ It does NOT make decisions for you
- ✅ It DOES help you prioritize which transactions to review first

## How It Works (Simple Explanation)

### Step 1: Learning What's Normal
The system looks at all your transactions and learns patterns:
- What amounts are typical?
- Which accounts are used most often?
- What descriptions are normal?
- When do transactions usually happen?

### Step 2: Finding the Odd Ones
It uses three different "detective methods" to find unusual transactions:

1. **Isolation Forest** (30% weight)
   - Like finding the one person in a crowd who stands out
   - Looks for transactions that are different from everything else

2. **Autoencoder** (30% weight)
   - Like a pattern recognition system
   - Learns what "normal" looks like, then flags things that don't fit the pattern

3. **Z-Score Analysis** (20% weight)
   - Like statistical quality control
   - Flags transactions that are statistically unusual

4. **Rule-Based Checks** (20% weight)
   - Like having a checklist of red flags
   - Checks for things like:
     - Manual journal entries to "Miscellaneous" accounts
     - Vague descriptions like "adjustment" or "correction"
     - Amounts just below approval thresholds (like $9,999 when threshold is $10,000)
     - Rare or new cost centers with high amounts

### Step 3: Scoring Risk
Each transaction gets a **Risk Score from 0 to 100**:
- **0-30**: Low risk - probably fine
- **30-50**: Medium risk - worth a quick look
- **50-70**: High risk - should review
- **70-100**: Very high risk - definitely review

### Step 4: Explaining Why
For each flagged transaction, the system tells you **in plain English** why it's risky:
- "Manual journal entry posted to Miscellaneous account"
- "Transaction has vague description: 'adjustment'"
- "Amount ($9,950) is just below approval threshold"

## What You Get as Output

After running the system, you'll get a CSV file (`flagged_misc_transactions.csv`) with:
- Transaction ID
- Date and amount
- GL account and cost center
- **Risk score** (0-100)
- **Explanation** (why it's flagged)

You can sort by risk score to review the highest-risk transactions first.

## How to Use This System

### Option 1: Run the Notebook (Recommended for First Time)

1. Open Jupyter Notebook:
   ```bash
   jupyter notebook notebooks/anomaly_detection.ipynb
   ```

2. Run each cell one by one (click the cell, then press Shift+Enter)

3. The notebook will:
   - Load your transaction data
   - Train the models
   - Calculate risk scores
   - Generate explanations
   - Save results to `outputs/flagged_misc_transactions.csv`

### Option 2: Use the API (For Real-Time Scoring)

If you want to score transactions as they come in:

1. Start the API server:
   ```bash
   uvicorn api.main:app --host 0.0.0.0 --port 8000
   ```

2. Send transaction data to the API (this requires technical setup)

## Understanding the Results

### Risk Score Interpretation

**0-30 (Low Risk)**
- These transactions look normal
- Probably don't need review unless you're doing a full audit

**30-50 (Medium Risk)**
- Some unusual characteristics
- Quick review recommended

**50-70 (High Risk)**
- Multiple red flags
- Should definitely review
- May need supporting documentation

**70-100 (Very High Risk)**
- Strong indicators of unusual activity
- Priority review required
- May need investigation

### Common Red Flags the System Finds

1. **Manual Journal + Miscellaneous Account**
   - Someone manually entered a transaction to a "catch-all" account
   - Risk: Transactions might be misclassified

2. **Vague Descriptions**
   - Descriptions like "adjustment", "correction", "misc"
   - Risk: Hard to verify what the transaction is for

3. **Amounts Near Thresholds**
   - Amounts like $9,999 when approval threshold is $10,000
   - Risk: Possible attempt to avoid approval process

4. **Rare Cost Centers**
   - New or rarely-used cost centers with high amounts
   - Risk: May be misclassified or unauthorized

5. **Missing Information**
   - Manual entries with missing cost centers
   - Risk: Incomplete documentation

## Visualizing Results (For Accountants)

### Excel/Spreadsheet Analysis

1. Open `outputs/flagged_misc_transactions.csv` in Excel
2. Sort by Risk Score (highest first)
3. Create a pivot table:
   - Rows: GL Account
   - Values: Count of transactions, Sum of amounts
   - Filter: Risk Score >= 50

4. Create charts:
   - Bar chart: Number of flagged transactions by GL Account
   - Pie chart: Distribution of risk scores
   - Line chart: Flagged transactions over time

### Key Metrics to Track

- **Total Flagged**: How many transactions need review
- **Total Amount Flagged**: Dollar value of flagged transactions
- **By GL Account**: Which accounts have most flags
- **By Risk Level**: How many are high/medium/low risk
- **By Month**: Trends over time

## Troubleshooting

### "The notebook seems stuck"
- Some cells take time to run (especially model training)
- Wait 1-2 minutes for cells to complete
- Check the `[*]` indicator - if it shows a number like `[3]`, it's running

### "I get an error about missing packages"
- Run: `pip install -r requirements.txt`
- Make sure you're in the virtual environment

### "No output file is created"
- Check that the `outputs/` folder exists
- Make sure all notebook cells ran successfully
- Look for error messages in red

### "The risk scores seem too high/low"
- The threshold is set at 50 by default
- You can adjust it in the notebook (Cell 8)
- Lower threshold = more transactions flagged
- Higher threshold = only most risky transactions flagged

## What to Do With Flagged Transactions

1. **Review the Explanation**
   - Read why the transaction was flagged
   - Check if the reason makes sense

2. **Gather Supporting Documentation**
   - Get invoices, approvals, or other documents
   - Verify the transaction is legitimate

3. **Check with the Person Who Created It**
   - Ask for clarification on vague descriptions
   - Verify cost center assignments

4. **Document Your Review**
   - Keep notes on why transactions were approved or rejected
   - This helps improve the system over time

5. **Update the System** (if needed)
   - If many false positives, you may need to adjust rules
   - This requires technical help

## Important Reminders

- ⚠️ **This is a tool, not a replacement for judgment**
- ⚠️ **Always verify flagged transactions**
- ⚠️ **False positives are normal** - not every flagged transaction is a problem
- ⚠️ **False negatives are possible** - some problems might not be flagged
- ✅ **Use it to prioritize your review work**
- ✅ **Combine with your accounting knowledge**

## Getting Help

If something isn't working:
1. Run the diagnostic test: `python3 test_system.py`
2. Check the README.md for technical details
3. Look for error messages in the notebook output

---

**Remember**: This system helps you find needles in haystacks, but you still need to examine each needle to see if it's actually a problem!


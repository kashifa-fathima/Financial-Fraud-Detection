import pandas as pd
import os
DATA_PATH = "data/fraud_detection.csv"
print("=" * 50)
print("FINANCIAL FRAUD DETECTION - DATA ANALYSIS")
print("=" * 50)
total_rows = 0
fraud_count = 0
legitimate_count = 0
missing_values = None
duplicate_count = 0
for chunk in pd.read_csv(DATA_PATH, chunksize=500000):
    total_rows += len(chunk)
    fraud_count += (chunk["isFraud"] == 1).sum()
    legitimate_count += (chunk["isFraud"] == 0).sum()
    if missing_values is None:
        missing_values = chunk.isnull().sum()
    else:
        missing_values += chunk.isnull().sum()
    duplicate_count += chunk.duplicated().sum()
print("\nDATASET SUMMARY")
print("Total Transactions:", total_rows)
print("Total Fraud Transactions:", fraud_count)
print("Total Legitimate Transactions:", legitimate_count)
print("Fraud Percentage:",
      round((fraud_count / total_rows) * 100, 4), "%")
print("\nMISSING VALUES")
print(missing_values)
print("\nDUPLICATE RECORDS:", duplicate_count)
print("\nDATA PREPROCESSING CHECK COMPLETED!")
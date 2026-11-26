import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Dataset path
DATA_PATH = "data/fraud_detection.csv"

# Create output folder
os.makedirs("outputs", exist_ok=True)

print("Starting Exploratory Data Analysis...")

# Store analysis results
fraud_counts = {0: 0, 1: 0}
type_counts = {}
fraud_by_type = {}
amount_by_fraud = {}
fraud_by_step = {}

# Read dataset in chunks
for chunk in pd.read_csv(
    DATA_PATH,
    chunksize=500000,
    usecols=["step", "type", "amount", "isFraud"]
):

    # Fraud distribution
    counts = chunk["isFraud"].value_counts()

    for label, count in counts.items():
        fraud_counts[label] += count

    # Transaction type distribution
    for transaction_type, count in chunk["type"].value_counts().items():
        type_counts[transaction_type] = (
            type_counts.get(transaction_type, 0) + count
        )

    # Fraud by transaction type
    grouped = chunk.groupby("type")["isFraud"].agg(["sum", "count"])

    for transaction_type, row in grouped.iterrows():

        if transaction_type not in fraud_by_type:
            fraud_by_type[transaction_type] = [0, 0]

        fraud_by_type[transaction_type][0] += row["sum"]
        fraud_by_type[transaction_type][1] += row["count"]

    # Average transaction amount by fraud status
    grouped_amount = chunk.groupby("isFraud")["amount"].agg(
        ["sum", "count"]
    )

    for label, row in grouped_amount.iterrows():

        if label not in amount_by_fraud:
            amount_by_fraud[label] = [0, 0]

        amount_by_fraud[label][0] += row["sum"]
        amount_by_fraud[label][1] += row["count"]

    # Fraud by time step
    grouped_step = chunk.groupby("step")["isFraud"].sum()

    for step, count in grouped_step.items():
        fraud_by_step[step] = (
            fraud_by_step.get(step, 0) + count
        )


print("\nEDA SUMMARY")

print("Legitimate Transactions:", fraud_counts[0])
print("Fraudulent Transactions:", fraud_counts[1])

print("\nTransaction Types:")
print(type_counts)

print("\nFraud by Transaction Type:")

for transaction_type, values in fraud_by_type.items():
    print(transaction_type, values[0])

# Calculate average amounts
average_amount = {
    label: values[0] / values[1]
    for label, values in amount_by_fraud.items()
}

print("\nAverage Transaction Amount:")
print(average_amount)

# Set plotting style
sns.set_style("whitegrid")

# Chart 1: Fraud distribution
plt.figure(figsize=(7, 5))

plt.bar(
    ["Legitimate", "Fraudulent"],
    [fraud_counts[0], fraud_counts[1]]
)

plt.title("Fraud vs Legitimate Transactions")
plt.ylabel("Number of Transactions")

plt.savefig("outputs/fraud_distribution.png")
plt.close()

# Chart 2: Transaction types
plt.figure(figsize=(8, 5))

plt.bar(
    type_counts.keys(),
    type_counts.values()
)

plt.title("Transaction Type Distribution")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=30)

plt.tight_layout()
plt.savefig("outputs/transaction_types.png")
plt.close()

# Chart 3: Fraud by transaction type
plt.figure(figsize=(8, 5))

plt.bar(
    fraud_by_type.keys(),
    [values[0] for values in fraud_by_type.values()]
)

plt.title("Fraudulent Transactions by Type")
plt.xlabel("Transaction Type")
plt.ylabel("Fraud Count")
plt.xticks(rotation=30)

plt.tight_layout()
plt.savefig("outputs/fraud_by_type.png")
plt.close()

# Chart 4: Average transaction amount
plt.figure(figsize=(7, 5))

plt.bar(
    ["Legitimate", "Fraudulent"],
    [average_amount[0], average_amount[1]]
)

plt.title("Average Transaction Amount by Fraud Status")
plt.ylabel("Average Amount")

plt.tight_layout()
plt.savefig("outputs/average_amount.png")
plt.close()

# Chart 5: Fraud over time steps
plt.figure(figsize=(10, 5))

steps = sorted(fraud_by_step.keys())

plt.plot(
    steps,
    [fraud_by_step[s] for s in steps]
)

plt.title("Fraudulent Transactions Over Time")
plt.xlabel("Time Step")
plt.ylabel("Fraud Count")

plt.tight_layout()
plt.savefig("outputs/fraud_over_time.png")
plt.close()

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Charts saved inside outputs folder.")

import json

dashboard_summary = {
    "total_transactions": int(fraud_counts[0] + fraud_counts[1]),
    "fraud_transactions": int(fraud_counts[1]),
    "legitimate_transactions": int(fraud_counts[0]),
    "fraud_percentage": float(
        fraud_counts[1] / (fraud_counts[0] + fraud_counts[1]) * 100
    ),
    "type_counts": {
        str(k): int(v) for k, v in type_counts.items()
    },
    "fraud_by_type": {
        str(k): int(v[0]) for k, v in fraud_by_type.items()
    },
    "average_amount": {
        str(k): float(v) for k, v in average_amount.items()
    },
    "fraud_by_step": {
        str(k): int(v) for k, v in fraud_by_step.items()
    }
}

with open("outputs/dashboard_summary.json", "w") as file:
    json.dump(dashboard_summary, file, indent=4)

print("Dashboard summary saved successfully!")
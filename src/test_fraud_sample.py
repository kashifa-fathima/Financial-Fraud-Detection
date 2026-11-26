import pandas as pd

for chunk in pd.read_csv("data/fraud_detection.csv", chunksize=500000):
    fraud_sample = chunk[chunk["isFraud"] == 1]

    if not fraud_sample.empty:
        print("\nACTUAL FRAUD TRANSACTION:")
        print(fraud_sample.iloc[0][[
            "step",
            "type",
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest"
        ]])
        break
# Financial Fraud Detection System

## Project Overview
Financial Fraud Detection is a machine learning project designed to identify potentially fraudulent financial transactions using transaction data.

The project uses machine learning algorithms to classify transactions as legitimate or fraudulent and provides an interactive Streamlit dashboard for visualising results and testing predictions.

## Objectives
- Analyse financial transaction data.
- Identify patterns associated with fraudulent transactions.
- Train and compare machine learning models.
- Detect potentially fraudulent transactions.
- Visualise model performance through an interactive dashboard.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Plotly
- Streamlit
- Joblib

## Dataset
The project uses the PaySim synthetic financial transaction dataset.

Dataset statistics:
- Total transactions: 6,362,620
- Fraudulent transactions: 8,213
- Legitimate transactions: 6,354,407
- Fraud percentage: 0.1291%

## Machine Learning Algorithms
1. Logistic Regression
2. Random Forest Classifier

Random Forest was selected as the final model based on its higher Precision-Recall AUC score.

## Model Performance

| Metric | Random Forest |
|---|---:|
| Accuracy | 99.59% |
| Precision | 23.54% |
| Recall | 97.02% |
| F1-score | 37.89% |
| ROC-AUC | 99.90% |
| PR-AUC | 91.22% |

Note: The dataset is highly imbalanced. Although the model achieves high recall, its precision indicates that some legitimate transactions are incorrectly flagged as fraudulent.

## Dashboard Features
- Transaction overview
- Fraud analysis by transaction type
- Average transaction amount analysis
- Model comparison
- Confusion matrix
- Classification report
- Interactive fraud prediction

## Project Structure

```text
Financial Fraud Detection/
│
├── data/
│   └── fraud_detection.csv
│
├── models/
│   └── fraud_detection_model.pkl
│
├── outputs/
│   ├── fraud_distribution.png
│   ├── transaction_types.png
│   ├── fraud_by_type.png
│   ├── average_amount.png
│   ├── fraud_over_time.png
│   ├── model_comparison.csv
│   ├── confusion_matrix.csv
│   └── classification_report.csv
│
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── train_model.py
│   ├── test_fraud_sample.py
│   └── app.py
│
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

```bash
python src/train_model.py
```

### 4. Launch the dashboard

```bash
streamlit run src/app.py
```

## Future Improvements
- Improve fraud prediction precision.
- Experiment with additional machine learning algorithms.
- Optimise classification thresholds.
- Add real-time transaction monitoring.
- Explore deployment options.

## Conclusion
This project demonstrates how machine learning can help identify suspicious financial transactions and support fraud monitoring through data analysis and visualisation.
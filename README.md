# Credit Card Fraud Detection
Live Demo : https://creditcardfrauddetectionnnnn.streamlit.app/
## Problem Statement
Credit card fraud can cause financial losses for both customers and financial institutions. This project uses machine learning to identify potentially fraudulent transactions.

## Dataset
The dataset contains transaction information such as transaction amount, merchant category, transaction hour, foreign transaction status, location mismatch, device trust score, transaction velocity, and cardholder age.
The target variable is `is_fraud`.
- 0 = Normal transaction
- 1 = Fraudulent transaction

## Approach
The project follows these steps:
1. Data cleaning
2. Exploratory Data Analysis
3. Feature engineering
4. Train/test split
5. Data preprocessing
6. Model training
7. Model comparison
8. Feature importance analysis
9. Model deployment

## Feature Engineering
Two new features were created:
- `amount_log`
- `high_risk_amount`

## Models
Three machine learning models were tested:
- Logistic Regression
- Random Forest
- XGBoost

## Model Comparison
| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | Add result | Add result | Add result | Add result |
| Random Forest | Add result | Add result | Add result | Add result |
| XGBoost | Add result | Add result | Add result | Add result |

## Important Features
Random Forest feature importance was used to identify the features that contribute most to fraud detection.

## Why Accuracy Is Not Enough
The dataset contains more normal transactions than fraudulent transactions. Because of this imbalance, a model could have high accuracy while still missing many fraudulent transactions. Precision, recall, and F1 score are therefore also used to evaluate the models.
## Business Value
This system can help financial institutions identify suspicious transactions and prioritize them for further investigation. It can potentially reduce financial losses and improve transaction security.

## How to Run

Install the required libraries:
```bash
pip install -r requirements.txt

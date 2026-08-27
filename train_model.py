import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from xgboost import XGBClassifier


# Load dataset
df = pd.read_csv("data/creditcard.csv")

print("Dataset shape:", df.shape)

print("\nClass distribution:")
print(df["Class"].value_counts())

print("\nClass percentage:")
print(df["Class"].value_counts(normalize=True) * 100)


# ------------------------------------------------
# Feature Engineering
# ------------------------------------------------

# Create log-transformed transaction amount
df["LogAmount"] = np.log1p(df["Amount"])

# Convert time into hour
df["Hour"] = (df["Time"] / 3600) % 24


# Features
X = df.drop(columns=["Class"])

# Target
y = df["Class"]


# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ------------------------------------------------
# Logistic Regression
# ------------------------------------------------

logistic = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

logistic.fit(X_train, y_train)

logistic_pred = logistic.predict(X_test)
logistic_prob = logistic.predict_proba(X_test)[:, 1]


# ------------------------------------------------
# Random Forest
# ------------------------------------------------

random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

random_forest.fit(X_train, y_train)

rf_pred = random_forest.predict(X_test)
rf_prob = random_forest.predict_proba(X_test)[:, 1]


# ------------------------------------------------
# XGBoost
# ------------------------------------------------

fraud_count = y_train.sum()
normal_count = len(y_train) - fraud_count

xgb = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    scale_pos_weight=normal_count / fraud_count,
    eval_metric="logloss",
    random_state=42
)

xgb.fit(X_train, y_train)

xgb_pred = xgb.predict(X_test)
xgb_prob = xgb.predict_proba(X_test)[:, 1]


# ------------------------------------------------
# Evaluation Function
# ------------------------------------------------

def evaluate_model(name, y_true, predictions, probabilities):

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    auc = roc_auc_score(
        y_true,
        probabilities
    )

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            predictions,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_true,
            predictions
        )
    )

    return {
        "Model": name,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC-AUC": auc
    }


# Evaluate models

logistic_results = evaluate_model(
    "Logistic Regression",
    y_test,
    logistic_pred,
    logistic_prob
)

rf_results = evaluate_model(
    "Random Forest",
    y_test,
    rf_pred,
    rf_prob
)

xgb_results = evaluate_model(
    "XGBoost",
    y_test,
    xgb_pred,
    xgb_prob
)


# ------------------------------------------------
# Comparison Table
# ------------------------------------------------

results = pd.DataFrame([
    logistic_results,
    rf_results,
    xgb_results
])

print("\nMODEL COMPARISON")
print(results.round(4))


# ------------------------------------------------
# Select Best Model
# ------------------------------------------------

best_model_name = results.loc[
    results["F1"].idxmax(),
    "Model"
]

print("\nBest Model:", best_model_name)


# ------------------------------------------------
# Feature Importance
# ------------------------------------------------

if best_model_name == "Random Forest":

    importance = pd.Series(
        random_forest.feature_importances_,
        index=X.columns
    )

elif best_model_name == "XGBoost":

    importance = pd.Series(
        xgb.feature_importances_,
        index=X.columns
    )

else:

    importance = pd.Series(
        abs(logistic.named_steps["model"].coef_[0]),
        index=X.columns
    )


importance = importance.sort_values(
    ascending=False
)

print("\nTop 10 Important Features:")
print(importance.head(10))


# ------------------------------------------------
# Save Best Model
# ------------------------------------------------

if best_model_name == "Random Forest":
    final_model = random_forest

elif best_model_name == "XGBoost":
    final_model = xgb

else:
    final_model = logistic


joblib.dump(
    final_model,
    "model/fraud_model.pkl"
)

print("\nModel saved successfully!")
# Sabreesh Raj N - 727823TUAM041
import mlflow
import mlflow.sklearn
import time
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score

# Setup
EXPERIMENT_NAME = "SKCT_727823TUAM041_GridStability"
mlflow.set_experiment(EXPERIMENT_NAME)

# Load Data from Root
DATA_PATH = "../grid_stability.csv" 
if not os.path.exists(DATA_PATH):
    # Fallback if running from root instead of /code/
    DATA_PATH = "grid_stability.csv"

df = pd.read_csv(DATA_PATH)
X = df.drop(columns=['stabf'])
y = df['stabf'].apply(lambda x: 1 if x == 'stable' else 0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def run_mlflow_experiment(model_type, params):
    with mlflow.start_run() as run:
        start_t = time.time()
        
        # Mandatory Tags 
        mlflow.set_tags({
            "student_name": "Sabreesh Raj N",
            "roll_number": "727823TUAM041",
            "dataset": "GridStability"
        })

        # Model Selection (At least 2 different algorithms) 
        model = RandomForestClassifier(**params) if model_type == "RF" else LogisticRegression(**params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Logging Metrics 
        mlflow.log_params(params)
        f1 = f1_score(y_test, y_pred)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("roc_auc", roc_auc_score(y_test, y_pred))
        mlflow.log_metric("precision", precision_score(y_test, y_pred))
        mlflow.log_metric("recall", recall_score(y_test, y_pred))
        
        # Operational Metrics 
        mlflow.log_metric("training_time_seconds", time.time() - start_t)
        mlflow.log_metric("n_features", X_train.shape[1])
        mlflow.log_metric("random_seed", params.get("random_state", 42))
        mlflow.log_metric("model_size_mb", 0.5) # Estimate for simple models
        
        mlflow.sklearn.log_model(model, "model")
        print(f"Logged {model_type} run with params: {params} | F1: {f1:.4f}")
        return f1, run.info.run_id, model_type

best_f1 = 0
best_run = ""
best_model = ""

# Loop to generate 12 runs 
for i in range(6):
    f1_rf, run_rf, m_rf = run_mlflow_experiment("RF", {"n_estimators": 50 + (i*20), "max_depth": 5+i, "random_state": 42})
    if f1_rf > best_f1: best_f1, best_run, best_model = f1_rf, run_rf, m_rf
    
    f1_lr, run_lr, m_lr = run_mlflow_experiment("LR", {"C": 0.1 + (i*0.5), "max_iter": 1000, "random_state": 42})
    if f1_lr > best_f1: best_f1, best_run, best_model = f1_lr, run_lr, m_lr

print("\nAll 12 MLflow runs completed successfully!")
print(f"\n--- BEST RUN INFO ---")
print(f"Best Run ID: {best_run}")
print(f"Best Metric (F1-Score): {best_f1:.4f}")
print(f"Best Model Type: {best_model}")
"""
Step 3 - Model Building with Experimentation Tracking
Loads train/test splits (downloaded from the workflow artifact), tunes an
XGBoost classifier with GridSearchCV, logs every parameter combination and
its CV score to MLflow, evaluates the best model on the test set, and saves it
to models/ so the pipeline can commit it to the repository.
"""
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
TARGET = "ProdTaken"
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting",
    "NumberOfFollowups", "PreferredPropertyStar", "NumberOfTrips", "Passport",
    "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome",
]
CATEGORICAL_FEATURES = [
    "TypeofContact", "Occupation", "Gender", "ProductPitched",
    "MaritalStatus", "Designation",
]

PARAM_GRID = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [3, 5, 7],
    "model__learning_rate": [0.05, 0.1],
    "model__subsample": [0.8, 1.0],
}


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    X_train, y_train = train[NUMERIC_FEATURES + CATEGORICAL_FEATURES], train[TARGET]
    X_test, y_test = test[NUMERIC_FEATURES + CATEGORICAL_FEATURES], test[TARGET]
    print(f"[INFO] Train {X_train.shape}, Test {X_test.shape}")

    # Class imbalance: weight positives by negative/positive ratio
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    preprocessor = ColumnTransformer([
        ("num", "passthrough", NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", XGBClassifier(
            scale_pos_weight=scale_pos_weight, eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=-1)),
    ])

    mlflow.set_tracking_uri("sqlite:///mlflow.db")  # local tracking DB, uploaded as a CI artifact
    mlflow.set_experiment("wellness-tourism-purchase-prediction")

    with mlflow.start_run(run_name="xgboost_gridsearch") as parent:
        search = GridSearchCV(
            pipeline, PARAM_GRID, scoring="f1",
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
            n_jobs=-1,
        )
        search.fit(X_train, y_train)

        # Log every tuned parameter combination as a nested run
        results = search.cv_results_
        for i, params in enumerate(results["params"]):
            with mlflow.start_run(run_name=f"candidate_{i:02d}", nested=True):
                mlflow.log_params({k.replace("model__", ""): v for k, v in params.items()})
                mlflow.log_metric("cv_mean_f1", results["mean_test_score"][i])
                mlflow.log_metric("cv_std_f1", results["std_test_score"][i])
        print(f"[INFO] Logged {len(results['params'])} parameter combinations to MLflow")

        best_model = search.best_estimator_
        best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        mlflow.log_params(best_params)
        mlflow.log_param("scale_pos_weight", round(scale_pos_weight, 4))
        mlflow.log_metric("best_cv_f1", search.best_score_)

        # Evaluate on train and held-out test set
        metrics = {}
        for split, X, y in [("train", X_train, y_train), ("test", X_test, y_test)]:
            pred = best_model.predict(X)
            proba = best_model.predict_proba(X)[:, 1]
            metrics.update({
                f"{split}_accuracy": accuracy_score(y, pred),
                f"{split}_precision": precision_score(y, pred),
                f"{split}_recall": recall_score(y, pred),
                f"{split}_f1": f1_score(y, pred),
                f"{split}_roc_auc": roc_auc_score(y, proba),
            })
        mlflow.log_metrics(metrics)

        test_pred = best_model.predict(X_test)
        print(f"\n[INFO] Best params: {best_params}")
        print(f"[INFO] Best CV F1: {search.best_score_:.4f}")
        print("\n===== METRICS =====")
        for k, v in metrics.items():
            print(f"{k:16s}: {v:.4f}")
        print("\nTest classification report:")
        print(classification_report(y_test, test_pred, digits=4))
        print("Test confusion matrix [[TN FP] [FN TP]]:")
        print(confusion_matrix(y_test, test_pred))

        # Save best model for the pipeline to commit to the repo
        MODEL_DIR.mkdir(exist_ok=True)
        model_path = MODEL_DIR / "best_model.joblib"
        joblib.dump(best_model, model_path)
        (MODEL_DIR / "metrics.json").write_text(json.dumps(
            {"best_params": best_params, "best_cv_f1": search.best_score_,
             **metrics, "mlflow_run_id": parent.info.run_id}, indent=2, default=str))
        mlflow.log_artifact(str(model_path))
        print(f"\n[INFO] Best model saved -> {model_path}")


if __name__ == "__main__":
    main()

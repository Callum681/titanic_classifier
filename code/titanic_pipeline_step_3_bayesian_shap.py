"""
Titanic ML pipeline - Step 3: Bayesian hyperparameter optimization & SHAP explanations (LightGBM)

This script extends Step 2:
 - loads train/test data
 - uses Optuna for Bayesian hyperparameter search on LightGBM
 - evaluates with cross-validation and holdout set
 - computes and saves SHAP explanations + feature importances
 - saves tuned pipeline for later use

Author: ChatGPT
"""
from __future__ import annotations
from pathlib import Path
import logging
import os
import joblib
import json

import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

import optuna
import shap
import matplotlib.pyplot as plt

from lightgbm import LGBMClassifier

# import pipeline builder from step2
try:
    from titanic_pipeline_step2_pipeline import ProjectConfig, PipelineBuilder, Trainer, make_submission
except ImportError:
    # fallback minimal definitions if running standalone
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.base import BaseEstimator, TransformerMixin

    class ProjectConfig:
        data_dir: Path = Path("data")
        train_file: str = "train.csv"
        test_file: str = "test.csv"
        output_dir: Path = Path("output")
        random_state: int = 42

    class PipelineBuilder:
        def __init__(self, cfg: ProjectConfig):
            self.cfg = cfg
        def build(self):
            return Pipeline([('clf', LGBMClassifier(random_state=42))])

    class Trainer:
        pass


# ---------- Bayesian optimization with Optuna ----------
def objective(trial, X, y, cfg: ProjectConfig):
    builder = PipelineBuilder(cfg)
    pipeline = builder.build()

    params = {
        'clf__learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'clf__n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'clf__max_depth': trial.suggest_int('max_depth', -1, 12),
        'clf__num_leaves': trial.suggest_int('num_leaves', 15, 255),
        'clf__subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'clf__colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'clf__reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
        'clf__reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
    }

    pipeline.set_params(**params)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg.random_state)
    scores = []
    for tr_idx, val_idx in cv.split(X, y):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
        pipeline.fit(X_tr, y_tr)
        preds_proba = pipeline.predict_proba(X_val)[:, 1]
        score = roc_auc_score(y_val, preds_proba)
        scores.append(score)

    return np.mean(scores)


# ---------- Evaluation utility ----------
def evaluate(model, X, y, out_dir: Path, prefix: str = "holdout"):
    preds_proba = model.predict_proba(X)[:, 1]
    preds = (preds_proba >= 0.5).astype(int)
    metrics = {
        'accuracy': accuracy_score(y, preds),
        'precision': precision_score(y, preds),
        'recall': recall_score(y, preds),
        'f1': f1_score(y, preds),
        'roc_auc': roc_auc_score(y, preds_proba),
        'confusion_matrix': confusion_matrix(y, preds).tolist(),
        'classification_report': classification_report(y, preds, output_dict=True),
    }
    out_path = out_dir / f"{prefix}_metrics.json"
    with open(out_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    logging.info("Saved %s metrics to %s", prefix, out_path)
    return metrics


# ---------- SHAP explanations ----------
def compute_shap(model, X: pd.DataFrame, out_dir: Path):
    explainer = shap.TreeExplainer(model.named_steps['clf'])
    sample = shap.sample(X, 200, random_state=0)
    shap_values = explainer(sample)

    plt.figure()
    shap.summary_plot(shap_values, sample, show=False)
    plt.tight_layout()
    plt.savefig(out_dir / 'shap_summary.png')
    plt.close()

    plt.figure()
    shap.plots.bar(shap_values, show=False)
    plt.tight_layout()
    plt.savefig(out_dir / 'shap_bar.png')
    plt.close()
    logging.info("Saved SHAP plots")


# ---------- Main ----------
def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    cfg = ProjectConfig()
    os.makedirs(cfg.output_dir, exist_ok=True)

    train = pd.read_csv(cfg.data_dir / cfg.train_file)
    test = pd.read_csv(cfg.data_dir / cfg.test_file)
    X = train.drop(columns=['Survived'])
    y = train['Survived']

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=cfg.random_state
    )

    # Optuna optimization
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda trial: objective(trial, X_train, y_train, cfg), n_trials=30)
    logging.info("Best trial: %s", study.best_trial.params)

    # Train final pipeline
    builder = PipelineBuilder(cfg)
    pipeline = builder.build()
    pipeline.set_params(**{f"clf__{k}": v for k, v in study.best_trial.params.items()})
    pipeline.fit(X_train, y_train)

    # Save pipeline
    joblib.dump(pipeline, cfg.output_dir / 'pipeline_optuna_tuned.joblib')

    # Evaluate on holdout
    evaluate(pipeline, X_val, y_val, cfg.output_dir, prefix="holdout")

    # Refit on full train
    pipeline.fit(X, y)
    joblib.dump(pipeline, cfg.output_dir / 'pipeline_optuna_refit.joblib')

    # Evaluate on full train for sanity
    evaluate(pipeline, X, y, cfg.output_dir, prefix="train_full")

    # SHAP explanations
    try:
        compute_shap(pipeline, X, cfg.output_dir)
    except Exception as e:
        logging.warning("SHAP failed: %s", e)

    # Feature importances
    try:
        importances = pipeline.named_steps['clf'].feature_importances_
        fi = pd.DataFrame({'feature': range(len(importances)), 'importance': importances})
        fi.to_csv(cfg.output_dir / 'feature_importances.csv', index=False)
        fi.sort_values('importance', ascending=False).plot.bar(x='feature', y='importance')
        plt.tight_layout()
        plt.savefig(cfg.output_dir / 'feature_importances.png')
        plt.close()
        logging.info("Saved feature importances")
    except Exception as e:
        logging.warning("Feature importances failed: %s", e)

    # Kaggle submission
    try:
        make_submission(pipeline, test, cfg)
    except Exception as e:
        logging.warning("Submission step failed: %s", e)

    logging.info("Step 3 complete")


if __name__ == '__main__':
    main()

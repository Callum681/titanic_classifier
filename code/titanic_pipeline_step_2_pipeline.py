"""
Titanic ML pipeline - Step 2: Feature engineering, pipeline builder, trainer & evaluator

This file is object-oriented and intended to be run after step1's data loader.
Place `train.csv` and `test.csv` into `data/` and run:

    python titanic_pipeline_step2_pipeline.py

It will:
 - engineer useful Titanic features (Title, Deck, FamilySize, IsAlone, Age/Fare imputation, Embarked fill)
 - build a scikit-learn ColumnTransformer + Pipeline
 - train a LightGBMClassifier with GridSearchCV using Stratified CV
 - evaluate on a validation split (accuracy, precision, recall, f1, roc_auc, confusion matrix)
 - save the best model and pipeline to `output/` and write a Kaggle submission CSV `submission.csv` using the test set

Note: requires lightgbm, scikit-learn, pandas, numpy, joblib, matplotlib

Author: ChatGPT
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import logging
import os
import re
from typing import Optional

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
import joblib
from lightgbm import LGBMClassifier


# ---------- Configuration ----------
@dataclass
class ProjectConfig:
    data_dir: Path = Path("data")
    train_file: str = "train.csv"
    test_file: str = "test.csv"
    output_dir: Path = Path("output")
    random_state: int = 42


# ---------- Feature engineering transformer ----------
class TitanicFeatureEngineer(BaseEstimator, TransformerMixin):
    TITLE_REPLACEMENTS = {
        'Mlle': 'Miss',
        'Ms': 'Miss',
        'Mme': 'Mrs',
    }

    def __init__(self, drop_original: bool = True):
        self.drop_original = drop_original

    def fit(self, X: pd.DataFrame, y=None):
        X = X.copy()
        self._seen_titles = self._extract_title_series(X['Name']) if 'Name' in X else pd.Series([], dtype=object)
        self._seen_titles = sorted(set(self._seen_titles.dropna().unique()))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if 'Name' in X.columns:
            X['Title'] = self._extract_title_series(X['Name']).map(self._standardize_title)
        else:
            X['Title'] = 'Unknown'

        if 'Cabin' in X.columns:
            X['Deck'] = X['Cabin'].astype(str).str[0].replace('n', 'U').replace('N', 'U')
            X.loc[X['Cabin'].isnull(), 'Deck'] = 'U'
        else:
            X['Deck'] = 'U'

        for col in ['SibSp', 'Parch']:
            if col not in X.columns:
                X[col] = 0
        X['FamilySize'] = X['SibSp'].fillna(0) + X['Parch'].fillna(0) + 1
        X['IsAlone'] = (X['FamilySize'] == 1).astype(int)

        if 'Fare' in X.columns:
            X['Fare_log'] = np.log1p(X['Fare'].fillna(0.0))

        if 'Embarked' not in X.columns:
            X['Embarked'] = 'S'

        if self.drop_original:
            to_drop = [c for c in ['Name', 'Cabin'] if c in X.columns]
            X = X.drop(columns=to_drop)

        return X

    @staticmethod
    def _extract_title_series(name_series: pd.Series) -> pd.Series:
        def get_title(name: str) -> Optional[str]:
            if pd.isnull(name):
                return None
            m = re.search(r",\s*([^.,]+)\.", name)
            if m:
                return m.group(1).strip()
            return None
        return name_series.map(get_title)

    def _standardize_title(self, title: Optional[str]) -> str:
        if pd.isnull(title):
            return 'Unknown'
        t = self.TITLE_REPLACEMENTS.get(title, title)
        if t not in ['Mr', 'Miss', 'Mrs', 'Master', 'Dr', 'Rev', 'Col', 'Major', 'Mlle', 'Ms', 'Mme']:
            return 'Rare'
        return t


# ---------- Pipeline Builder ----------
class PipelineBuilder:
    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg

    def build(self) -> Pipeline:
        numeric_features = ['Age', 'Fare_log', 'FamilySize']
        categorical_features = ['Pclass', 'Sex', 'Embarked', 'Title', 'Deck', 'IsAlone']

        numeric_transformer = Pipeline(
            steps=[
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler()),
            ]
        )

        categorical_transformer = Pipeline(
            steps=[
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore')),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features),
            ],
            remainder='drop',
            sparse_threshold=0,
        )

        clf = LGBMClassifier(random_state=self.cfg.random_state, n_jobs=-1)

        pipeline = Pipeline(
            steps=[
                ('features', TitanicFeatureEngineer(drop_original=True)),
                ('preproc', preprocessor),
                ('clf', clf),
            ]
        )

        return pipeline


# ---------- Trainer & Evaluator ----------
class Trainer:
    def __init__(self, cfg: ProjectConfig, pipeline: Pipeline):
        self.cfg = cfg
        self.pipeline = pipeline
        os.makedirs(self.cfg.output_dir, exist_ok=True)

    def fit_with_cv(self, X: pd.DataFrame, y: pd.Series) -> GridSearchCV:
        param_grid = {
            'clf__learning_rate': [0.05, 0.1],
            'clf__n_estimators': [100, 200, 400],
            'clf__max_depth': [3, 6, -1],
            'clf__num_leaves': [31, 63],
        }

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.cfg.random_state)
        grid = GridSearchCV(
            self.pipeline,
            param_grid=param_grid,
            cv=cv,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=2,
            refit=True,
        )

        grid.fit(X, y)
        joblib.dump(grid, self.cfg.output_dir / 'grid_search.joblib')
        logging.info('Grid search complete. Best params: %s', grid.best_params_)
        return grid

    def evaluate(self, model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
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

        metric_path = self.cfg.output_dir / 'eval_metrics.json'
        import json
        with open(metric_path, 'w') as f:
            json.dump(metrics, f, indent=2)

        logging.info('Saved evaluation metrics to %s', metric_path)
        return metrics

    def save_model(self, model: Pipeline, name: str = 'final_pipeline.joblib') -> Path:
        out = self.cfg.output_dir / name
        joblib.dump(model, out)
        logging.info('Saved model pipeline to %s', out)
        return out


# ---------- Utility: prepare submission ----------
def make_submission(model: Pipeline, test_df: pd.DataFrame, cfg: ProjectConfig) -> Path:
    test_input = test_df.copy()
    ids = test_input['PassengerId']
    preds_proba = model.predict_proba(test_input)[:, 1]
    preds = (preds_proba >= 0.5).astype(int)
    sub = pd.DataFrame({'PassengerId': ids, 'Survived': preds})
    out_path = cfg.output_dir / 'submission.csv'
    sub.to_csv(out_path, index=False)
    logging.info('Wrote submission to %s', out_path)
    return out_path


# ---------- CLI ----------
def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    cfg = ProjectConfig()

    train_path = cfg.data_dir / cfg.train_file
    test_path = cfg.data_dir / cfg.test_file
    if not train_path.exists():
        raise FileNotFoundError(f"Train file not found at {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Test file not found at {test_path}")

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    X = train.drop(columns=['Survived'])
    y = train['Survived']

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=cfg.random_state
    )

    builder = PipelineBuilder(cfg)
    pipeline = builder.build()

    trainer = Trainer(cfg, pipeline)
    grid = trainer.fit_with_cv(X_train, y_train)

    best = grid.best_estimator_
    metrics = trainer.evaluate(best, X_val, y_val)
    logging.info('Validation metrics: %s', {k: metrics[k] for k in ['accuracy','roc_auc','f1']})

    logging.info('Refitting best estimator on full training set...')
    best.fit(X, y)
    trainer.save_model(best, name='final_pipeline.joblib')

    make_submission(best, test, cfg)

    logging.info('Step 2 complete: feature engineering, training, evaluation, and submission saved in %s', cfg.output_dir)


if __name__ == '__main__':
    main()

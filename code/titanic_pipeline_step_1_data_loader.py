"""
Titanic ML pipeline - Step 1: Project skeleton + Data loader + quick EDA

How to use
---------
1. Put Kaggle's `train.csv` and `test.csv` into a folder called `data/` next to this script.
2. Run: python titanic_pipeline_step1_data_loader.py
3. Outputs (in `output/`): basic printed reports and a few saved CSV/plots snapshots.

This file is intentionally object-oriented and designed to be extended in later steps
(Feature engineering, pipeline, model training, evaluation).

Author: ChatGPT (generated)
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import logging
import sys
import os
from typing import Tuple

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ---------- Configuration dataclass ----------
@dataclass
class ProjectConfig:
    data_dir: Path = Path("data")
    train_file: str = "train.csv"
    test_file: str = "test.csv"
    output_dir: Path = Path("output")
    random_state: int = 42


# ---------- Data loader class ----------
class TitanicDataLoader:
    """Simple OO wrapper to load Titanic CSVs and produce quick EDA snapshots.

    Responsibilities:
    - locate files using ProjectConfig
    - load train/test into pandas DataFrames
    - provide convenience helpers (missing-value summary, save snapshots, quick plots)
    """

    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.train_path = cfg.data_dir / cfg.train_file
        self.test_path = cfg.data_dir / cfg.test_file
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        logging.debug("TitanicDataLoader created with config: %s", cfg)

    def load(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load CSVs and return (train, test).

        Raises
        ------
        FileNotFoundError if files are missing.
        """
        if not self.train_path.exists():
            raise FileNotFoundError(f"Cannot find train file at {self.train_path}")
        if not self.test_path.exists():
            raise FileNotFoundError(f"Cannot find test file at {self.test_path}")

        train = pd.read_csv(self.train_path)
        test = pd.read_csv(self.test_path)
        logging.info("Loaded train shape %s, test shape %s", train.shape, test.shape)
        return train, test

    def missing_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a dataframe summarising missingness and dtypes for each column."""
        s = pd.DataFrame({
            "missing_count": df.isnull().sum(),
            "missing_pct": df.isnull().mean() * 100,
            "dtype": df.dtypes,
        })
        return s.sort_values("missing_pct", ascending=False)

    def save_snapshot(self, df: pd.DataFrame, name: str) -> Path:
        path = self.cfg.output_dir / name
        df.to_csv(path, index=False)
        logging.info("Saved snapshot to %s", path)
        return path

    def quick_hist(self, df: pd.DataFrame, column: str, by: str = None):
        """Save a histogram for a numeric column (optionally grouped by `by`)."""
        out = self.cfg.output_dir / f"hist_{column}.png"
        plt.figure(figsize=(6, 4))
        if by is not None and by in df.columns:
            groups = df.groupby(by)
            for name, group in groups:
                group[column].dropna().plot(kind="hist", alpha=0.5, label=str(name))
            plt.legend(title=by)
        else:
            df[column].dropna().plot(kind="hist")
        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.tight_layout()
        plt.savefig(out)
        plt.close()
        logging.info("Saved histogram to %s", out)
        return out

    def quick_report(self, train: pd.DataFrame, test: pd.DataFrame) -> None:
        """Print and save a compact EDA report for train and test sets."""
        # Basic shapes
        report_lines = []
        report_lines.append(f"TRAIN shape: {train.shape}")
        report_lines.append(f"TEST  shape: {test.shape}")

        # Target balance
        if "Survived" in train.columns:
            vc = train["Survived"].value_counts().to_dict()
            report_lines.append(f"Target counts (Survived): {vc}")
            report_lines.append(
                f"Target proportion (Survived=1): {train['Survived'].mean():.3f}"
            )

        # Missingness
        train_missing = self.missing_summary(train)
        test_missing = self.missing_summary(test)

        report_lines.append("\nTop missing (train):")
        report_lines += [f"  {idx}: {row.missing_count} ({row.missing_pct:.1f}%)" for idx, row in train_missing.head(10).iterrows()]

        report_lines.append("\nTop missing (test):")
        report_lines += [f"  {idx}: {row.missing_count} ({row.missing_pct:.1f}%)" for idx, row in test_missing.head(10).iterrows()]

        # Save textual report
        out_txt = self.cfg.output_dir / "eda_report.txt"
        with open(out_txt, "w") as f:
            f.write("\n".join(report_lines))

        logging.info("Wrote EDA report to %s", out_txt)

        # Save missing tables as CSVs
        self.save_snapshot(train_missing.reset_index().rename(columns={"index": "column"}), "train_missing_summary.csv")
        self.save_snapshot(test_missing.reset_index().rename(columns={"index": "column"}), "test_missing_summary.csv")

        # Quick numeric histograms useful for Titanic
        if "Age" in train.columns:
            self.quick_hist(train, "Age", by="Survived" if "Survived" in train.columns else None)
        if "Fare" in train.columns:
            self.quick_hist(train, "Fare", by="Survived" if "Survived" in train.columns else None)

        logging.info("Quick report generation complete. See %s", self.cfg.output_dir)


# ---------- CLI entrypoint ----------

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    cfg = ProjectConfig()
    loader = TitanicDataLoader(cfg)

    try:
        train, test = loader.load()
    except FileNotFoundError as e:
        logging.error(e)
        logging.error("Make sure you have train.csv and test.csv in the `data/` folder.")
        sys.exit(2)

    # Display a quick view + save a small snapshot to output/
    logging.info("Showing head of training data:\n%s", train.head(3).to_string())
    loader.save_snapshot(train.head(50), "train_head50.csv")
    loader.save_snapshot(test.head(50), "test_head50.csv")

    # Run the quick report which writes text/CSVs/plots to output/
    loader.quick_report(train, test)

    logging.info("Step 1 complete: data loaded and quick EDA saved to '%s'", cfg.output_dir)
    logging.info("Next suggested step: feature engineering and building a scikit-learn Pipeline with a gradient-boosted classifier.")


if __name__ == "__main__":
    main()

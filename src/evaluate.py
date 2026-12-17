"""Run the project's repeated stratified cross-validation experiment."""

import argparse
import json
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


TARGET = "at_risk"
FEATURES = [
    "assessment_submission_rate",
    "assessment_mean_score",
    "vle_total_clicks",
    "vle_active_days",
    "vle_distinct_resources",
    "forum_clicks",
]
METRICS = ["precision", "recall", "f1", "roc_auc"]


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the engineered features and validate the binary target."""
    if not path.exists():
        raise FileNotFoundError(f"Feature table not found: {path}. Run src/features.py first.")

    data = pd.read_csv(path)
    missing = sorted(set(FEATURES + [TARGET]) - set(data.columns))
    if missing:
        raise ValueError("Feature table is missing columns: " + ", ".join(missing))

    x = data[FEATURES].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(data[TARGET], errors="coerce")
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError("at_risk must contain only the binary values 0 and 1")
    return x, y.astype(int)


def build_models(seed: int) -> dict:
    """Create the five classifiers named in the project description."""
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        ),
        "support_vector_machine": SVC(kernel="rbf", C=1.0, random_state=seed),
        "naive_bayes": GaussianNB(),
    }


def build_pipeline(model, seed: int) -> Pipeline:
    """Fit imputation, scaling, and SMOTE inside each training fold."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=seed, k_neighbors=5)),
        ("classifier", model),
    ])


def run_cross_validation(
    x: pd.DataFrame,
    y: pd.Series,
    trials: int,
    folds: int,
    seed: int,
) -> pd.DataFrame:
    """Collect precision, recall, F1, and ROC-AUC for every model-fold pair."""
    rows = []
    total = trials * folds * len(build_models(seed))
    completed = 0

    for trial in range(trials):
        trial_seed = seed + trial
        splitter = StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=trial_seed,
        )
        print(f"Trial {trial + 1}/{trials}")

        for fold, (train_index, validation_index) in enumerate(splitter.split(x, y), 1):
            x_train, x_validation = x.iloc[train_index], x.iloc[validation_index]
            y_train, y_validation = y.iloc[train_index], y.iloc[validation_index]

            for name, model in build_models(trial_seed).items():
                pipeline = build_pipeline(model, trial_seed)
                pipeline.fit(x_train, y_train)
                prediction = pipeline.predict(x_validation)
                classifier = pipeline.named_steps["classifier"]
                scores = (
                    pipeline.decision_function(x_validation)
                    if isinstance(classifier, SVC)
                    else pipeline.predict_proba(x_validation)[:, 1]
                )
                rows.append({
                    "trial": trial + 1,
                    "fold": fold,
                    "model": name,
                    "precision": precision_score(y_validation, prediction, zero_division=0),
                    "recall": recall_score(y_validation, prediction, zero_division=0),
                    "f1": f1_score(y_validation, prediction, zero_division=0),
                    "roc_auc": roc_auc_score(y_validation, scores),
                })
                completed += 1
                print(f"  {completed}/{total} model-fold fits", end="\r")

    print()
    return pd.DataFrame(rows)


def summarize(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    """Calculate the requested mean and sample standard deviation per model."""
    summary = fold_metrics.groupby("model")[METRICS].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index().sort_values("roc_auc_mean", ascending=False)


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=project / "data/processed/features.csv")
    parser.add_argument("--output", type=Path, default=project / "results")
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.trials < 1 or args.folds < 2:
        parser.error("--trials must be positive and --folds must be at least 2")

    x, y = load_data(args.input)
    fold_metrics = run_cross_validation(x, y, args.trials, args.folds, args.seed)
    summary = summarize(fold_metrics)
    args.output.mkdir(parents=True, exist_ok=True)

    fold_metrics.to_csv(args.output / "cv_fold_metrics.csv", index=False)
    summary.to_csv(args.output / "cv_metric_summary.csv", index=False)
    metadata = {
        "target_column": TARGET,
        "feature_columns": FEATURES,
        "cross_validation": "stratified",
        "trials": args.trials,
        "folds": args.folds,
        "base_seed": args.seed,
        "trial_seeds": [args.seed + trial for trial in range(args.trials)],
        "smote_scope": "training_fold_only",
        "validation_fold_oversampled": False,
        "metric_std_ddof": 1,
        "models": list(build_models(args.seed)),
        "random_forest_estimators": 100,
        "xgboost_estimators": 100,
        "svm_auc_score": "decision_function",
        "svm_probability_calibration": False,
        "metric_columns": METRICS,
    }
    with (args.output / "cross_validation_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("\nCross-validation mean and standard deviation:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

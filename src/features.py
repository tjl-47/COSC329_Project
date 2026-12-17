"""
Build a compact, early-prediction feature table for OULAD students.

Only information available on or before each student-course midterm cutoff
is included. This prevents final grades, late-course activity, and assessment
results after the cutoff from leaking into the model.
"""

import argparse
from pathlib import Path

import pandas as pd


KEY_COLUMNS = ["code_module", "code_presentation", "id_student"]


def load_oulad_table(data_path: Path, file_name: str) -> pd.DataFrame:
    """Load one required OULAD CSV file."""
    file_path = data_path / file_name
    if not file_path.exists():
        raise FileNotFoundError(f"Required OULAD file was not found: {file_path}")
    return pd.read_csv(file_path)


def build_assessment_features(
    labels: pd.DataFrame,
    student_assessment: pd.DataFrame,
    assessments: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create pre-cutoff assessment features.

    Features:
    - assessments_due: non-exam assessments scheduled on or before cutoff
    - assessment_submission_rate: submitted, non-banked due assessments / due
    - assessment_mean_score: mean submitted score for due assessments
    """
    cutoffs = labels[KEY_COLUMNS + ["midterm_cutoff_day"]]

    # Attach each assessment's course and presentation to the student submissions.
    submitted = student_assessment.merge(
        assessments[KEY_COLUMNS[:2] + ["id_assessment", "assessment_type", "date"]],
        on="id_assessment",
        how="left",
        validate="many_to_one",
    )

    submitted = submitted.merge(
        cutoffs,
        on=KEY_COLUMNS,
        how="inner",
        validate="many_to_one",
    )

    # Exclude exams: at the midterm, final exam marks would be future information.
    submitted = submitted[
        submitted["assessment_type"].isin(["TMA", "CMA"])
    ].copy()

    # Count assessments that were due before the simulated cutoff.
    due_assessments = assessments.merge(
        labels[KEY_COLUMNS[:2] + ["midterm_cutoff_day"]].drop_duplicates(),
        on=KEY_COLUMNS[:2],
        how="inner",
    )
    due_assessments = due_assessments[
        due_assessments["assessment_type"].isin(["TMA", "CMA"])
        & due_assessments["date"].notna()
        & (due_assessments["date"] <= due_assessments["midterm_cutoff_day"])
    ]
    due_counts = (
        due_assessments.groupby(KEY_COLUMNS[:2], as_index=False)
        .size()
        .rename(columns={"size": "assessments_due"})
    )
    due_counts = cutoffs[KEY_COLUMNS[:2]].drop_duplicates().merge(
        due_counts,
        on=KEY_COLUMNS[:2],
        how="left",
    )
    due_counts["assessments_due"] = due_counts["assessments_due"].fillna(0).astype(int)

    # A banked assessment is not evidence of submission in the current attempt.
    submitted_pre_cutoff = submitted[
        (submitted["date"] <= submitted["midterm_cutoff_day"])
        & (submitted["date_submitted"] <= submitted["midterm_cutoff_day"])
        & (submitted["is_banked"] == 0)
        & submitted["score"].notna()
    ].copy()

    submitted_counts = (
        submitted_pre_cutoff.groupby(KEY_COLUMNS, as_index=False)
        .agg(
            assessments_submitted=("id_assessment", "nunique"),
            assessment_mean_score=("score", "mean"),
        )
    )

    features = cutoffs.merge(due_counts, on=KEY_COLUMNS[:2], how="left")
    features = features.merge(submitted_counts, on=KEY_COLUMNS, how="left")
    features["assessments_submitted"] = (
        features["assessments_submitted"].fillna(0).astype(int)
    )
    features["assessment_submission_rate"] = (
        features["assessments_submitted"] / features["assessments_due"]
    ).where(features["assessments_due"] > 0, 0.0)

    # For a missing score, keep the score column numeric and use zero as a
    # neutral baseline because submission rate separately shows missing work.
    features["assessment_mean_score"] = (
        features["assessment_mean_score"].fillna(0.0).clip(0.0, 100.0)
    )

    return features[
        KEY_COLUMNS
        + [
            "assessment_submission_rate",
            "assessment_mean_score",
            "assessments_due",
            "assessments_submitted",
        ]
    ]


def build_vle_features(
    labels: pd.DataFrame,
    student_vle: pd.DataFrame,
    vle: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate pre-cutoff VLE clicks into four compact engagement features.

    - vle_total_clicks: overall interaction volume
    - vle_active_days: distribution across days rather than a burst of clicks
    - vle_distinct_resources: variety of learning resources used
    - forum_clicks: explicit discussion-forum engagement
    """
    cutoffs = labels[KEY_COLUMNS + ["midterm_cutoff_day"]]

    activity = student_vle.merge(
        cutoffs,
        on=KEY_COLUMNS,
        how="inner",
        validate="many_to_one",
    )
    activity = activity[
        activity["date"] <= activity["midterm_cutoff_day"]
    ].copy()

    activity = activity.merge(
        vle[["id_site", "code_module", "code_presentation", "activity_type"]],
        on=["id_site", "code_module", "code_presentation"],
        how="left",
        validate="many_to_one",
    )

    summary = activity.groupby(KEY_COLUMNS, as_index=False).agg(
        vle_total_clicks=("sum_click", "sum"),
        vle_active_days=("date", "nunique"),
        vle_distinct_resources=("id_site", "nunique"),
    )

    # OULAD represents the discussion forum activity type as "forumng".
    forum_activity = activity[activity["activity_type"] == "forumng"]
    forum_summary = (
        forum_activity.groupby(KEY_COLUMNS, as_index=False)
        .agg(forum_clicks=("sum_click", "sum"))
    )

    features = cutoffs[KEY_COLUMNS].drop_duplicates().merge(
        summary,
        on=KEY_COLUMNS,
        how="left",
    )
    features = features.merge(forum_summary, on=KEY_COLUMNS, how="left")

    feature_columns = [
        "vle_total_clicks",
        "vle_active_days",
        "vle_distinct_resources",
        "forum_clicks",
    ]
    features[feature_columns] = (
        features[feature_columns].fillna(0).apply(pd.to_numeric)
    )

    return features[KEY_COLUMNS + feature_columns]


def build_feature_table(
    labels: pd.DataFrame,
    student_assessment: pd.DataFrame,
    assessments: pd.DataFrame,
    student_vle: pd.DataFrame,
    vle: pd.DataFrame,
) -> pd.DataFrame:
    """Combine labels with assessment and VLE features."""
    assessment_features = build_assessment_features(
        labels,
        student_assessment,
        assessments,
    )
    vle_features = build_vle_features(labels, student_vle, vle)

    feature_table = labels[KEY_COLUMNS + ["at_risk", "final_result"]].merge(
        assessment_features,
        on=KEY_COLUMNS,
        how="left",
        validate="one_to_one",
    )
    feature_table = feature_table.merge(
        vle_features,
        on=KEY_COLUMNS,
        how="left",
        validate="one_to_one",
    )

    feature_columns = [
        "assessment_submission_rate",
        "assessment_mean_score",
        "vle_total_clicks",
        "vle_active_days",
        "vle_distinct_resources",
        "forum_clicks",
    ]
    feature_table[feature_columns] = (
        feature_table[feature_columns].fillna(0)
    )

    duplicate_keys = feature_table.duplicated(subset=KEY_COLUMNS)
    if duplicate_keys.any():
        raise ValueError("Feature table contains duplicate student-course records")

    # Raw assessment counts are useful while calculating submission rate, but
    # are redundant in the final model because submission rate encodes them
    # relative to the course schedule.
    return feature_table[
        KEY_COLUMNS
        + [
            "at_risk",
            "final_result",
            "assessment_submission_rate",
            "assessment_mean_score",
            "vle_total_clicks",
            "vle_active_days",
            "vle_distinct_resources",
            "forum_clicks",
        ]
    ]


def print_feature_summary(feature_table: pd.DataFrame) -> None:
    """Print a compact summary for validation and reporting."""
    feature_columns = [
        "assessment_submission_rate",
        "assessment_mean_score",
        "vle_total_clicks",
        "vle_active_days",
        "vle_distinct_resources",
        "forum_clicks",
    ]

    print("\nFeature table:")
    print(f"Shape: {feature_table.shape[0]:,} rows x {feature_table.shape[1]} columns")
    print("\nFeature ranges:")
    print(feature_table[feature_columns].describe().round(2).to_string())
    print("\nMissing values:")
    print(feature_table.isna().sum().loc[lambda values: values > 0].to_string()
          if feature_table.isna().sum().sum() > 0 else "None")


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(
        description="Engineer early-prediction features for OULAD student-course records."
    )
    parser.add_argument(
        "data_path",
        nargs="?",
        type=Path,
        default=project_dir / "data" / "raw",
        help="Folder containing the OULAD CSV files.",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=project_dir / "data" / "processed" / "at_risk_labels.csv",
        help="CSV containing labels and midterm cutoff values.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_dir / "data" / "processed" / "features.csv",
        help="Destination for the feature table.",
    )
    args = parser.parse_args()

    data_path = args.data_path.resolve()
    labels_path = args.labels.resolve()
    output_path = args.output.resolve()

    if not labels_path.exists():
        raise FileNotFoundError(
            f"Labels file was not found: {labels_path}. Run src/labeling.py first."
        )

    labels = pd.read_csv(labels_path)
    student_assessment = load_oulad_table(data_path, "studentAssessment.csv")
    assessments = load_oulad_table(data_path, "assessments.csv")
    student_vle = load_oulad_table(data_path, "studentVle.csv")
    vle = load_oulad_table(data_path, "vle.csv")

    feature_table = build_feature_table(
        labels,
        student_assessment,
        assessments,
        student_vle,
        vle,
    )

    print_feature_summary(feature_table)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_table.to_csv(output_path, index=False)
    print(f"\nFeature table saved to: {output_path}")


if __name__ == "__main__":
    main()

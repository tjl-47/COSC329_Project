"""
Create binary at-risk labels and add a simulated midterm cutoff for OULAD
student-course records.

Label definition:
- 1 (at-risk): final_result is "Fail" or "Withdrawn"
- 0 (not at-risk): final_result is "Pass" or "Distinction"

The midterm cutoff is the midpoint of each module presentation. This is
calculated from module_presentation_length instead of using one fixed day,
because OULAD presentations can have different lengths.
"""

import argparse
from pathlib import Path

import pandas as pd


AT_RISK_RESULTS = {"Fail", "Withdrawn"}
NOT_AT_RISK_RESULTS = {"Pass", "Distinction"}
KEY_COLUMNS = ["code_module", "code_presentation", "id_student"]


def load_oulad_table(data_path: Path, file_name: str) -> pd.DataFrame:
    """Load one OULAD CSV file and report a clear error if it is missing."""
    file_path = data_path / file_name

    if not file_path.exists():
        raise FileNotFoundError(f"Required OULAD file was not found: {file_path}")

    return pd.read_csv(file_path)


def create_at_risk_labels(student_info: pd.DataFrame) -> pd.DataFrame:
    """
    Convert final course outcomes into a binary at-risk classification target.

    The target column is named "at_risk":
    - 1 means Fail or Withdrawn
    - 0 means Pass or Distinction
    """
    required = KEY_COLUMNS + ["final_result"]
    missing = sorted(set(required) - set(student_info.columns))
    if missing:
        raise ValueError("studentInfo.csv is missing columns: " + ", ".join(missing))

    # Keep only fields used downstream, plus the original outcome for auditing.
    labels = student_info[required].copy()
    labels["final_result"] = labels["final_result"].astype("string").str.strip()

    # Unknown final outcomes should be fixed before they are silently converted
    # into labels. This prevents the target variable from containing hidden errors.
    valid_results = AT_RISK_RESULTS | NOT_AT_RISK_RESULTS
    unknown_results = sorted(
        set(labels["final_result"].dropna().unique()) - valid_results
    )
    if unknown_results:
        raise ValueError(
            "Unexpected final_result values found: "
            + ", ".join(unknown_results)
        )

    missing_results = labels["final_result"].isna().sum()
    if missing_results:
        raise ValueError(
            f"{missing_results} student-course records have a missing final_result"
        )

    # Map outcomes directly to the binary target. The original outcome remains
    # in the output so the result is auditable.
    labels["at_risk"] = labels["final_result"].isin(AT_RISK_RESULTS).astype(int)
    return labels


def add_midterm_cutoffs(
    labels: pd.DataFrame,
    courses: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate the simulated midterm cutoff for each module presentation.

    Each cutoff is half of that presentation's module_presentation_length.
    Using presentation-specific cutoffs reflects the fact that B and J
    presentations can have different lengths.
    """
    required_courses = {
        "code_module",
        "code_presentation",
        "module_presentation_length",
    }
    missing_courses = required_courses - set(courses.columns)
    if missing_courses:
        raise ValueError(
            "courses.csv is missing columns: " + ", ".join(sorted(missing_courses))
        )

    course_length = courses[
        ["code_module", "code_presentation", "module_presentation_length"]
    ].copy()

    # Duplicate presentation metadata would make one student row expand during
    # the merge, so reject it instead of producing silently duplicated data.
    duplicate_keys = course_length.duplicated(
        subset=["code_module", "code_presentation"],
        keep=False,
    )
    if duplicate_keys.any():
        duplicate_examples = course_length.loc[
            duplicate_keys,
            ["code_module", "code_presentation"],
        ].drop_duplicates().head().to_dict("records")
        raise ValueError(
            f"Duplicate module/presentation lengths found: {duplicate_examples}"
        )

    labeled = labels.merge(
        course_length,
        on=["code_module", "code_presentation"],
        how="left",
        validate="many_to_one",
    )

    missing_lengths = labeled["module_presentation_length"].isna().sum()
    if missing_lengths:
        raise ValueError(
            f"{missing_lengths} student-course records have no presentation length"
        )

    if (labeled["module_presentation_length"] <= 0).any():
        raise ValueError("Module presentation lengths must be positive")

    # Integer division gives a whole-day cutoff. For example, a 268-day course
    # has a midterm cutoff at day 134.
    labeled["midterm_cutoff_day"] = (
        labeled["module_presentation_length"] // 2
    ).astype(int)

    return labeled


def print_label_summary(labels: pd.DataFrame) -> None:
    """Print target counts and proportions for a quick class-balance check."""
    counts = labels["at_risk"].value_counts().sort_index()
    percentages = labels["at_risk"].value_counts(normalize=True).sort_index() * 100

    summary = pd.DataFrame({
        "count": counts,
        "percent": percentages.round(2),
    })
    summary.index = summary.index.map({
        0: "Not at risk",
        1: "At risk",
    })

    print("\nBinary at-risk label summary:")
    print(summary.to_string())

    print("\nMidterm cutoff summary:")
    print(
        labels["midterm_cutoff_day"]
        .describe(percentiles=[0.25, 0.5, 0.75])
        .round(2)
        .to_string()
    )


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(
        description="Define binary at-risk labels and midterm cutoffs."
    )
    parser.add_argument(
        "data_path",
        nargs="?",
        type=Path,
        default=project_dir / "data" / "raw",
        help="Folder containing the OULAD CSV files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_dir / "data" / "processed" / "at_risk_labels.csv",
        help="Destination CSV for labeled student-course records.",
    )
    args = parser.parse_args()

    data_path = args.data_path.resolve()
    output_path = args.output.resolve()

    student_info = load_oulad_table(data_path, "studentInfo.csv")
    courses = load_oulad_table(data_path, "courses.csv")

    labels = create_at_risk_labels(student_info)
    labels = add_midterm_cutoffs(labels, courses)

    print_label_summary(labels)

    # Create the processed directory if it does not exist yet.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(output_path, index=False)
    print(f"\nLabeled records saved to: {output_path}")


if __name__ == "__main__":
    main()

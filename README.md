# OULAD at-risk prediction

Predict whether an Open University Learning Analytics Dataset (OULAD)
student-course record ends in failure or withdrawal, using assessments and
virtual learning environment (VLE) activity available by a simulated midterm.
The project follows the requirements in [project_desc.txt](project_desc.txt).

## Project status

**Status: Complete.** Dataset exploration, feature engineering, all five
required classifiers, training-fold-only SMOTE, 25-trial 10-fold evaluation,
four requested metrics, and results interpretation are implemented. The
current full-run artifacts are present under `results/`.

**Bug status:** No open implementation bugs were identified in this audit. A
two-fold smoke evaluation passed. Known methodological limitations are listed
in [results/analysis_report.md](results/analysis_report.md), including that
folds are split by student-course record rather than grouped by student.

## Planned features and implementation

| Requirement | Implementation | Evidence or output |
|---|---|---|
| Explore students, courses, assessments, and learning activity | `database_exploration.py` | `database_exploration.txt` |
| Define at-risk outcomes and a simulated midterm cutoff | `src/labeling.py` | `data/processed/at_risk_labels.csv` |
| Engineer early assessment, VLE, and forum features; document tradeoffs | `src/features.py` | `data/processed/features.csv` and `data/processed/feature_documentation.txt` |
| Compare logistic regression, random forest, XGBoost, SVM, and naive Bayes | `src/evaluate.py` | `results/cv_fold_metrics.csv` |
| Apply SMOTE only to training folds; report precision, recall, F1, and ROC-AUC | `src/evaluate.py` | `results/cv_metric_summary.csv` and `results/cross_validation_metadata.json` |
| Interpret results and explain limitations | `results/analysis_report.md` | Cross-validation results and discussion |

The feature table contains six model inputs: assessment submission rate,
assessment mean score, total VLE clicks, active days, distinct resources, and
forum clicks. Feature definitions and tradeoffs are documented in
`data/processed/feature_documentation.txt`.

## Files

```text
project_desc.txt                  Original project requirements
README.md                         Status, feature map, and run/test instructions
.gitignore                        Keeps local OULAD data out of Git
database_exploration.py           OULAD table exploration
database_exploration.txt          Generated local exploration report
src/labeling.py                   Binary labels and course-specific cutoff
src/features.py                   Six early-prediction features
src/evaluate.py                   Models, SMOTE, cross-validation, metrics
tests/test_evaluate.py            Loader validation and model-fold smoke tests
data/raw/                         Local OULAD CSV inputs (not committed)
data/processed/                   Local generated CSVs; tracked feature notes
results/                          Fold results, summary, metadata, interpretation
requirements.txt                  Python dependencies
```

## Reproduce the full project

Install the dependencies and run from the project directory:

```powershell
pip install -r requirements.txt
python database_exploration.py
python src/labeling.py
python src/features.py
python src/evaluate.py
```

Place these source files in `data/raw/`: `studentInfo.csv`, `courses.csv`,
`assessments.csv`, `studentAssessment.csv`, `studentVle.csv`, and `vle.csv`.
Raw input files and generated row-level CSVs are intentionally ignored by Git
and remain on your machine; they are not uploaded to the repository.
The evaluator defaults to 25 shuffled trials of stratified 10-fold
cross-validation, with trial seeds 42 through 66. Imputation, scaling, and
SMOTE are fitted within each training fold; validation folds are not
oversampled.

## Tests and evidence

Run the automated tests from the project directory:

```powershell
python -m unittest discover -s tests -v
```

The loader test checks a valid binary label and rejects an invalid label. The
cross-validation test uses deterministic synthetic data with 60 records and
six inputs; it checks all five models over two folds, ten fold rows, four
numeric metrics in [0, 1], and five summary rows. Both tests passed during the
current audit.

For a smoke run on project data, use the processed feature table generated
from the six OULAD source tables:

```powershell
python src/evaluate.py --trials 1 --folds 2 --output results/smoke_check
```

**Acceptance criteria:** 10 fold-level rows (5 models x 2 folds), two rows per
model, populated precision/recall/F1/ROC-AUC values, and five summary rows.
This real-data smoke check passed during the current audit. The input had
32,593 student-course records; its temporary output folder was removed after
inspection.

The data-preparation steps also completed successfully during this audit:
exploration wrote its report; labeling produced 32,593 records (15,385 not at
risk and 17,208 at risk); feature generation produced 32,593 records with six
model inputs and no missing feature values.

The saved full experiment was also checked for 1,250 fold rows (25 trials x 10
folds x 5 models), 250 rows per model, five summary rows, and matching
metadata. The full experiment was not rerun during this audit. Its detailed
metrics are in `results/cv_fold_metrics.csv` and
`results/cv_metric_summary.csv`.

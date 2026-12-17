Ty Louis
90535493
COSC 329
Term Project

PROJECT PURPOSE

Predict whether an Open University Learning Analytics Dataset (OULAD)
student-course record ends in failure or withdrawal, using assessments and
virtual learning environment (VLE) activity available by a simulated midterm.
The project follows the requirements in [project_desc.txt](project_desc.txt).

KNOWN BUGS

No known bugs currently.

PLANNED FEATURES AND IMPLEMENTATION

| Requirement | Implementation | Evidence or output |
|---|---|---|
| Explore students, courses, assessments, and learning activity | database_exploration.py | database_exploration.txt |
| Define at-risk outcomes and a simulated midterm cutoff | src/labeling.py | data/processed/at_risk_labels.csv |
| Engineer early assessment, VLE, and forum features; document tradeoffs | src/features.py | data/processed/features.csv and data/processed/feature_documentation.txt |
| Compare logistic regression, random forest, XGBoost, SVM, and naive Bayes | src/evaluate.py | results/cv_fold_metrics.csv |
| Apply SMOTE only to training folds; report precision, recall, F1, and ROC-AUC | src/evaluate.py | results/cv_metric_summary.csv and results/cross_validation_metadata.json |
| Interpret results and explain limitations | results/analysis_report.md | Cross-validation results and discussion |

The feature table contains six model inputs: assessment submission rate,
assessment mean score, total VLE clicks, active days, distinct resources, and
forum clicks. Feature definitions and tradeoffs are documented in
data/processed/feature_documentation.txt.

FILES

text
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


RUN INSTRUCTIONS

Install the dependencies and run from the project directory:

powershell
pip install -r requirements.txt
python database_exploration.py
python src/labeling.py
python src/features.py
python src/evaluate.py


Place these source files in data/raw/: studentInfo.csv, courses.csv,
assessments.csv, studentAssessment.csv, studentVle.csv, and vle.csv.
Raw input files and generated row-level CSVs are intentionally ignored by Git
and remain on your machine; they are not uploaded to the repository.
The evaluator defaults to 25 shuffled trials of stratified 10-fold
cross-validation, with trial seeds 42 through 66. Imputation, scaling, and
SMOTE are fitted within each training fold; validation folds are not
oversampled.
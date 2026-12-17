# OULAD At-Risk Prediction: Cross-Validation Results

## Experiment

Five classifiers were evaluated using the six engineered, pre-midterm features.
The evaluation used 25 independent shuffled trials of stratified 10-fold
cross-validation: 250 folds and 1,250 total model-fold fits.

For every fold, median imputation, standard scaling, and SMOTE were fitted only
on the training partition. Validation rows were not resampled. SMOTE balanced
the training-fold classes; the validation folds retained the original class
distribution.

The evaluation used a random forest with 100 trees and XGBoost with 100
estimators to make the repeated experiment tractable. SVM ROC-AUC was computed
from its decision scores, avoiding unnecessary internal probability
calibration. Metrics use the default classification threshold for model
predictions.

## Outcome Balance

The data contain 17,208 at-risk records (52.8%) and 15,385 not-at-risk records
(47.2%). This is close to balanced, with at-risk records slightly more common,
which differs from the project brief's expectation that most students pass.
The positive class combines failures and withdrawals, which may explain the
difference. The requested SMOTE step was retained and applied only to each
training fold, although these proportions do not show a severe minority class.
A useful follow-up is to compare the same cross-validation design with and
without SMOTE.

## Cross-Validation Metrics

Values below are the mean and sample standard deviation across 250 fold
evaluations per model. The standard deviation describes observed fold
variability; it is not a confidence interval.

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| XGBoost | 0.9179 +/- 0.0066 | 0.7995 +/- 0.0101 | 0.8546 +/- 0.0066 | 0.9284 +/- 0.0043 |
| Random forest | 0.8997 +/- 0.0068 | 0.8136 +/- 0.0097 | 0.8544 +/- 0.0063 | 0.9246 +/- 0.0044 |
| Logistic regression | 0.9135 +/- 0.0066 | 0.7837 +/- 0.0106 | 0.8436 +/- 0.0069 | 0.9222 +/- 0.0046 |
| Support vector machine | 0.9218 +/- 0.0065 | 0.7808 +/- 0.0104 | 0.8454 +/- 0.0068 | 0.9060 +/- 0.0055 |
| Gaussian naive Bayes | 0.8181 +/- 0.0083 | 0.8243 +/- 0.0096 | 0.8212 +/- 0.0067 | 0.8907 +/- 0.0057 |

Full precision results are in [cv_metric_summary.csv](cv_metric_summary.csv);
fold-level observations are in [cv_fold_metrics.csv](cv_fold_metrics.csv).

## Interpretation

- **XGBoost** had the highest mean ROC-AUC and F1, with precision also highest
  or near highest. It provides the strongest overall balance in these runs.
- **Random forest** had the highest recall among the tree-based models and a
  mean F1 essentially tied with XGBoost. Its slightly lower precision means it
  would flag more students who ultimately pass or complete with distinction.
- **Logistic regression** achieved strong ROC-AUC and precision, but lower
  recall than the tree models. Its simpler decision structure can make it a
  useful, interpretable baseline.
- **SVM** had the highest precision but relatively low recall and the lowest
  ROC-AUC. It makes fewer false at-risk predictions among those it flags, but
  misses more students who are at risk.
- **Naive Bayes** had the highest recall, but lower precision and ROC-AUC. This
  may be useful when missing an at-risk student is especially costly, provided
  the additional false alerts can be managed.

Here, the positive class is **at risk**. A false negative is an at-risk student
predicted not at risk, potentially missing an opportunity for support. A false
positive is a student predicted at risk who ultimately passes or earns a
distinction, potentially prompting an unnecessary intervention. The preferred
model and decision threshold should reflect the relative cost of these errors.
The recall values show that the classifiers identify a substantial share of
at-risk records rather than predicting only the majority outcome. The
precision-recall differences represent the tradeoff between missed students
and extra alerts.

## Limitations and Next Steps

- Cross-validation is stratified by student-course record, not grouped by
  student. OULAD students with multiple course records could therefore appear
  in both training and validation partitions. A grouped evaluation by student
  would test generalization to entirely unseen students.
- SMOTE generates synthetic points in the numerical feature space; these
  points need not correspond to realistic student activity histories.
- The final outcome includes withdrawals, which can occur at different times.
  The binary label does not distinguish failure from withdrawal.
- The selected features are aggregate activity counts and scores. They do not
  measure the quality of forum contributions or time spent learning.
- Model thresholds were not tuned. The default threshold may not be optimal
  where recall or precision has a specific operational priority.
- The 25 trials use different shuffled partitions, but repeated CV scores are
  statistically dependent because the same dataset is reused. Standard
  deviations describe variation, not independent-sample uncertainty.
- A final decision threshold, possible grouped validation, and intervention
  cost analysis should be considered before deploying predictions.

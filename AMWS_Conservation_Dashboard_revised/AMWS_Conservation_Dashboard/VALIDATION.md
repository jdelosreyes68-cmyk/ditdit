# Validation (workbook: Agusan_Marsh_Data_Purok.xlsx, 420 rows; 382 after removing 38 duplicate submissions, 380 with a participation label)

Duplicates are detected on the answers only (the assigned Purok value is ignored), so a repeated submission cannot appear in both the training and test folds.

## Scoring fixes
- Q26-30 answers stored as "Strongly" (= Strongly Agree) were not scored and were dropped (246 answers). They are now scored 5.
  Willingness mean: 3.72 (74.5%) -> 3.88 (77.6%).
- Demographic detection now uses survey items 1-5 only, so the open-ended Q36 is no longer treated as a demographic and the Purok column is detected.
- Variant spellings ("56 and above", "Elementary") are merged into one category.

## Awareness interpretation (mean / 5 x 100)
Overall awareness (Q6-10) = 3.76 / 5 = 75.1% -> High (3.41-4.20). This value comes straight from the responses and was not adjusted.

## Model comparison (repeated stratified 5-fold CV x 3, class balancing on, Q26-30 included)
| Model | Accuracy | Macro F1 | ROC AUC |
|---|---|---|---|
| Decision Tree | 0.624 | 0.602 | 0.663 |
| Naive Bayes | 0.658 | 0.618 | 0.719 |
| Logistic Regression | 0.642 | 0.617 | 0.682 |
| SVM | 0.640 | 0.625 | 0.718 |
| Random Forest | 0.646 | 0.601 | 0.716 |
| Ensemble | 0.664 | 0.623 | 0.715 |
| Majority-class baseline | 0.661 | 0.398 | - |

Accuracy is about 64-66%, essentially at the majority-class baseline; ROC AUC (about 0.72) shows modest separation of the two groups.
Earlier figures near 69% came from leftover duplicate rows appearing in both training and test folds and should not be reported.

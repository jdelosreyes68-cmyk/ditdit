# Validation (workbook: Agusan_Marsh_Data_Purok.xlsx, 405 rows after cleaning, 403 with a participation label)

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
| Decision Tree | 0.616 | 0.596 | 0.655 |
| Naive Bayes | 0.670 | 0.628 | 0.738 |
| Logistic Regression | 0.655 | 0.634 | 0.707 |
| SVM | 0.654 | 0.640 | 0.750 |
| Random Forest | 0.693 | 0.656 | 0.754 |
| Ensemble | 0.691 | 0.658 | 0.745 |
| Majority-class baseline | 0.668 | 0.400 | - |

Without class balancing the ensemble reaches 0.710 accuracy but a lower macro F1 (0.631). The data limits accuracy to roughly 69-71%:
the models beat the baseline modestly, and fold-to-fold SD is 3-6 points. Higher figures would require predicting from the target itself or tuning on the test data.

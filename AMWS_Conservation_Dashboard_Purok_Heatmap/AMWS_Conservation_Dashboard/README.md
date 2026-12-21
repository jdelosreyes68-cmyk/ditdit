# AMWS Conservation Analytics Dashboard

Modular Streamlit dashboard for survey analytics on conservation behavior near Agusan Marsh Wildlife Sanctuary.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Upload the survey workbook or CSV using the sidebar. Analytical pages are separated under `views/`; shared data/scoring helpers are under `utils/`.

## Purok analysis and prediction
- **Purok Heatmap** page: mean Awareness, Attitude, Behavior, Willingness and Future participation scores per purok, a readiness ranking, and the awareness level (Very Low to Very High) for each purok.
- **Participation Prediction** page: Decision Tree, Naive Bayes, Logistic Regression, SVM, Random Forest and an ensemble, compared with repeated stratified 5-fold cross-validation against a majority-class baseline.
- `sample/Agusan_Marsh_Data_Purok.xlsx` is the workbook with item 5 converted to Purok 1-10. See `VALIDATION.md` for measured results.

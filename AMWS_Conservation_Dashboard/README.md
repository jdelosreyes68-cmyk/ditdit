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
- **Purok Heatmap** page: a map of Barangay San Marcos where darker green means higher participation readiness, plus the purok ranking and awareness level per purok. Purok positions are approximate; edit `PUROK_COORDS` in `utils/purok.py`.
- **Participation Prediction** page: Decision Tree, Naive Bayes, Logistic Regression, SVM, Random Forest and an ensemble, compared with repeated stratified 5-fold cross-validation against a majority-class baseline.
- `sample/Agusan_Marsh_Data_Purok.xlsx` is the workbook with item 5 converted to Purok 1-10. See `VALIDATION.md` for measured results.

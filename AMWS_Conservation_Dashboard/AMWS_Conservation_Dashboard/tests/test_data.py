import pandas as pd
from utils.scoring import LIKERT, likert_num, awareness_level, mean_percent


def test_scoring_import():
    assert LIKERT["Agree"] == 4
    assert LIKERT["Strongly Agree"] == 5


def test_strongly_is_scored():
    # The form stores 'Strongly Agree' as 'Strongly' for Q26-30; it must not be dropped.
    assert likert_num(pd.Series(["Strongly", "Agree", "Neutral"])).tolist() == [5, 4, 3]


def test_awareness_levels():
    assert awareness_level(3.76) == "High"
    assert awareness_level(4.2) == "High" and awareness_level(4.21) == "Very High"
    assert awareness_level(3.4) == "Moderate" and awareness_level(3.41) == "High"
    assert awareness_level(2.0) == "Low"
    assert round(mean_percent(3.757), 1) == 75.1


def test_purok_table_limits():
    import pytest
    pytest.importorskip("openpyxl")
    from pathlib import Path
    wb = Path(__file__).resolve().parent.parent / "sample" / "Agusan_Marsh_Data_Purok.xlsx"
    if not wb.exists():
        pytest.skip("sample workbook not bundled")
    from utils.data import clean_survey_data, build_context
    from utils.purok import purok_table
    raw = pd.read_excel(wb, sheet_name="Form Responses 1")
    df, _ = clean_survey_data(raw)
    t = purok_table(build_context(df))
    assert len(t) <= 7 and all(1 <= int(p.split()[1]) <= 7 for p in t.index)

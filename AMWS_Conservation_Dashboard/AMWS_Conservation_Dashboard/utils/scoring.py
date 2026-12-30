"""Scoring helpers: Likert mapping, participation target and awareness interpretation."""
import pandas as pd

# "Strongly" is how the form stores "Strongly Agree" for the willingness items (Q26-30).
# It was previously unmapped, so those answers were silently dropped from every score.
LIKERT = {
    "Strongly Disagree": 1, "Disagree": 2, "Neutral": 3, "Agree": 4, "Strongly Agree": 5, "Strongly": 5,
    "Never": 1, "Rarely": 2, "Sometimes": 3, "Often": 4, "Always": 5,
    "Very Likely": 5, "Likely": 4, "Neutral / Unsure": 3, "Unlikely": 2, "Very Unlikely": 1,
}

# Standard 5-point interpretation scale (equal-width bands of 0.80).
LEVEL_BANDS = [
    (1.00, 1.80, "Very Low"),
    (1.80, 2.60, "Low"),
    (2.60, 3.40, "Moderate"),
    (3.40, 4.20, "High"),
    (4.20, 5.00, "Very High"),
]


def normalize_answer(v):
    if pd.isna(v):
        return v
    return str(v).strip()


def likert_num(s):
    return s.map(lambda v: LIKERT.get(normalize_answer(v)) if not pd.isna(v) else float("nan"))


def target_class(v):
    if pd.isna(v):
        return float("nan")
    s = str(v).lower().strip()
    if "very likely" in s or s == "likely" or ("likely" in s and "unlikely" not in s):
        return "Likely to participate"
    if "unlikely" in s or "not likely" in s or "neutral" in s or "unsure" in s:
        return "Unlikely / uncertain"
    return float("nan")


def awareness_level(mean_score):
    """Interpret a 1-5 mean as Very Low ... Very High. Upper limits are inclusive (3.40 is Moderate, 3.41 is High)."""
    if mean_score is None or pd.isna(mean_score):
        return "No data"
    x = round(float(mean_score), 2)
    for lo, hi, label in LEVEL_BANDS:
        if (x >= lo if lo == 1.00 else x > lo) and x <= round(hi, 2):
            return label
    return "No data"


def mean_percent(mean_score):
    """Mean as a share of the maximum score (mean / 5 * 100), the form used in the report."""
    if mean_score is None or pd.isna(mean_score):
        return float("nan")
    return mean_score / 5 * 100


LEVEL_MEANING = {
    "Very Low": "Respondents show almost no awareness of the sanctuary, its laws or its programs.",
    "Low": "Awareness is limited; most respondents are unfamiliar with the sanctuary status, laws or programs.",
    "Moderate": "Awareness is partial; respondents know the basics but gaps remain on laws and programs.",
    "High": "Respondents are generally aware of the sanctuary, its ecological value, laws and programs.",
    "Very High": "Respondents are strongly aware; awareness is not a barrier to participation.",
    "No data": "No valid responses.",
}

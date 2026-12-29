"""Purok-level scoring used by the heatmap and the participation ranking."""
import re
import numpy as np
import pandas as pd
from .scoring import awareness_level, mean_percent

DOMAINS = ["Awareness", "Attitude", "Behavior", "Willingness", "Future participation"]
MIN_RELIABLE_N = 20  # puroks with fewer respondents are flagged as small samples


def purok_number(label):
    m = re.search(r"(\d+)", str(label))
    return int(m.group(1)) if m else 10**6


def respondent_scores(ctx):
    """Per-respondent domain scores on the original 1-5 scale (negative items already reverse scored)."""
    n = ctx["numeric"]; df = ctx["df"]
    def avg(cols):
        cols = [c for c in cols if c in n.columns]
        return n[cols].mean(axis=1) if cols else pd.Series(np.nan, index=n.index)
    out = pd.DataFrame({
        "Awareness": avg(ctx["q6_10"]),
        "Attitude": avg(ctx["q11_15"] + ctx["q16_18"]),
        "Behavior": avg(ctx["q19_25"]),
        "Willingness": avg(ctx["q26_30"]),
        "Future participation": df["_Likelihood score"],
    }, index=n.index)
    out["Readiness"] = out[DOMAINS].mean(axis=1, skipna=True)
    return out


def purok_table(ctx):
    """One row per purok: respondents, domain mean scores (1-5), readiness score, % likely to participate."""
    col = ctx.get("purok_col")
    if not col:
        return None
    df = ctx["df"]; sc = respondent_scores(ctx)
    data = sc.copy(); data["Purok"] = df[col]; data["Likely"] = (df["_Participation Target"] == "Likely to participate").astype(float)
    data.loc[df["_Participation Target"].isna(), "Likely"] = np.nan
    lv = data["Awareness"].map(awareness_level)
    data["Below"] = lv.isin(["Very Low", "Low", "Moderate"]).astype(float)
    data.loc[lv == "No data", "Below"] = np.nan
    data = data[data["Purok"].astype(str).str.contains("purok", case=False, na=False)]
    if data.empty:
        return None
    g = data.groupby("Purok")
    t = g[DOMAINS + ["Readiness"]].mean()
    t.insert(0, "Respondents", g.size())
    t["Likely to participate (%)"] = g["Likely"].mean() * 100
    t["Below High (n)"] = g["Below"].sum().astype(int)
    t["Below High (%)"] = g["Below"].mean() * 100
    t = t.loc[sorted(t.index, key=purok_number)]
    t["Readiness (%)"] = t["Readiness"].map(mean_percent)
    t["Awareness (%)"] = t["Awareness"].map(mean_percent)
    t["Awareness level"] = t["Awareness"].map(awareness_level)
    t["Readiness level"] = t["Readiness"].map(awareness_level)
    t["Rank"] = t["Readiness"].rank(ascending=False, method="min").astype(int)
    t["Small sample"] = t["Respondents"] < MIN_RELIABLE_N
    return t


# Purok positions in Barangay San Marcos (latitude, longitude), as provided by the researcher.
PUROK_COORDS = {
    "Purok 1": (8.201611, 125.947639),  # 8°12'05.8"N 125°56'51.5"E
    "Purok 2": (8.207749, 125.929599),
    "Purok 3": (8.218585, 125.916582),
    "Purok 4": (8.227118, 125.927358),
    "Purok 5": (8.230585, 125.908340),
    "Purok 6": (8.253738, 125.900836),
    "Purok 7": (8.262803, 125.904919),
}
_LIGHT, _DARK = (229, 245, 224), (0, 68, 27)


def purok_map_data(t, value="Readiness"):
    """Map rows: one circle per purok, darker green = higher score."""
    v = t[value]; shade = (v.rank() - 1) / max(len(v) - 1, 1)  # rank-based so one outlier does not wash out the rest
    rows = []
    for p, r in t.iterrows():
        if p not in PUROK_COORDS:
            continue
        w = shade[p]
        rgb = [int(_LIGHT[i] + (_DARK[i] - _LIGHT[i]) * w) for i in range(3)]
        rows.append({"purok": p, "lat": PUROK_COORDS[p][0], "lon": PUROK_COORDS[p][1], "color": rgb + [225],
                     "text_color": [255, 255, 255, 255] if w > 0.45 else [20, 50, 30, 255],
                     "score": f"{r[value]:.2f} / 5 ({r[value] / 5 * 100:.1f}%)", "n": int(r["Respondents"])})
    return pd.DataFrame(rows)

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
from utils.purok import purok_table, respondent_scores, DOMAINS, MIN_RELIABLE_N
from utils.scoring import awareness_level, mean_percent, LEVEL_MEANING, LEVEL_BANDS


def render(ctx):
    st.subheader("Purok Heatmap: Who Is Most Ready to Support Conservation")
    t = purok_table(ctx)
    if t is None:
        st.warning("No purok column was found. Upload the workbook whose item 5 lists Purok 1-10 (Barangay San Marcos).")
        return
    st.caption("Barangay San Marcos, Bunawan, Agusan del Sur. Scores use the original 1-5 scale; negative attitude items (Q16-18) are reverse scored. "
               "Readiness is the average of Awareness, Attitude, Behavior, Willingness and Future participation (Q31).")

    order = st.radio("Order puroks by", ["Readiness rank (highest first)", "Purok number"], horizontal=True)
    show = t.sort_values("Readiness", ascending=False) if order.startswith("Readiness") else t
    cols = DOMAINS + ["Readiness"]
    top = t["Readiness"].idxmax()
    reliable = t[~t["Small sample"]]
    top_reliable = reliable["Readiness"].idxmax() if len(reliable) else None

    a, b, c = st.columns(3)
    a.metric("Highest readiness", f"{top}", f"{t.loc[top, 'Readiness']:.2f} / 5 ({t.loc[top, 'Readiness (%)']:.1f}%)")
    if top_reliable:
        b.metric(f"Highest with {MIN_RELIABLE_N}+ respondents", f"{top_reliable}", f"{t.loc[top_reliable, 'Readiness']:.2f} / 5 ({t.loc[top_reliable, 'Readiness (%)']:.1f}%)")
    c.metric("Respondents with purok", int(t["Respondents"].sum()))
    if t.loc[top, "Small sample"]:
        st.info(f"{top} has only {int(t.loc[top, 'Respondents'])} respondents, so its score is less stable than the others. "
                f"{top_reliable or 'The next purok'} is the highest purok with at least {MIN_RELIABLE_N} respondents.")

    fig, ax = plt.subplots(figsize=(9, 0.55 * len(show) + 2))
    vmin = max(1.0, float(show[cols].min().min()) - 0.1)
    sns.heatmap(show[cols], annot=True, fmt=".2f", cmap="YlGn", vmin=vmin, vmax=5, linewidths=1, linecolor="white",
                cbar_kws={"label": "Mean score (1-5)"}, ax=ax)
    ylabels = [f"{p}  (n={int(show.loc[p, 'Respondents'])}{'*' if show.loc[p, 'Small sample'] else ''})" for p in show.index]
    ax.set_yticklabels(ylabels, rotation=0); ax.set_xlabel(""); ax.set_ylabel("")
    ax.set_title("Mean scores by purok")
    plt.xticks(rotation=20, ha="right")
    ti = list(show.index).index(top)
    ax.add_patch(Rectangle((0, ti), len(cols), 1, fill=False, edgecolor="#174D38", lw=3))
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.caption(f"Outlined row = highest readiness. * = fewer than {MIN_RELIABLE_N} respondents (interpret with care).")

    st.markdown("### Ranking: who will most likely provide conservation support")
    rank = t.sort_values("Readiness", ascending=False)[["Rank", "Respondents", "Readiness", "Readiness (%)", "Readiness level", "Likely to participate (%)", "Small sample"]]
    st.dataframe(rank.round(2), use_container_width=True)

    st.markdown("### Interpretation of awareness level by purok")
    interp = t[["Respondents", "Awareness", "Awareness (%)", "Awareness level"]].copy()
    interp["What it means"] = interp["Awareness level"].map(LEVEL_MEANING)
    st.dataframe(interp.round(2), use_container_width=True)
    scale = pd.DataFrame([{"Mean score": f"{lo:.2f} - {min(hi, 5.0):.2f}", "Level": lab} for lo, hi, lab in LEVEL_BANDS])
    with st.expander("Interpretation scale"):
        st.dataframe(scale, hide_index=True, use_container_width=True)
        st.caption("Percent = mean score / 5 x 100. For example 3.76 / 5 = 75%, which falls in the High band.")

    st.download_button("Download purok scores (CSV)", t.round(3).to_csv().encode(), "amws_purok_scores.csv", "text/csv")
    st.warning("Purok values in the current workbook were assigned from each respondent's original distance group (see the Purok Notes sheet), "
               "not collected directly. Treat purok-level differences as indicative until real purok data is collected.")

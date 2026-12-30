import streamlit as st
import pandas as pd
from utils.scoring import awareness_level, mean_percent, LEVEL_MEANING


def render(ctx):
    n = ctx["numeric"]
    st.subheader("Conservation Knowledge, Attitudes & Behavior")
    st.markdown("### Interpretation of level of awareness")
    rows = []
    for group, title in [(ctx["q6_10"], "Awareness (Q6-10)"), (ctx["q11_15"] + ctx["q16_18"], "Attitude (Q11-18)"),
                         (ctx["q19_25"], "Behavior (Q19-25)"), (ctx["q26_30"], "Willingness (Q26-30)")]:
        if group:
            m = n[group].stack().mean()
            rows.append({"Domain": title, "Mean (1-5)": round(m, 2), "Score (%)": round(mean_percent(m), 1), "Level": awareness_level(m), "Meaning": LEVEL_MEANING[awareness_level(m)]})
    if rows:
        aw = rows[0]
        st.success(f"Overall awareness: {aw['Mean (1-5)']:.2f} / 5 = {aw['Score (%)']:.1f}% - {aw['Level']} awareness. {aw['Meaning']}")
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption("Scale: 1.00-1.80 Very Low, 1.81-2.60 Low, 2.61-3.40 Moderate, 3.41-4.20 High, 4.21-5.00 Very High. Score (%) = mean / 5 x 100.")
    for group, title in [(ctx["q6_10"], "Knowledge and awareness (Q6-10)"), (ctx["q11_15"], "Positive conservation attitudes (Q11-15)"),
                         (ctx["q16_18"], "Negative attitude statements (Q16-18, reverse scored)"), (ctx["q19_25"], "Ecological behaviors (Q19-25)"),
                         (ctx["q26_30"], "Willingness to engage (Q26-30)")]:
        st.markdown("#### " + title)
        if group:
            scores = n[group].mean().sort_values(ascending=False)
            st.bar_chart(scores, color="#2F7654")
            st.dataframe(scores.rename("Mean score").to_frame().join(n[group].count().rename("Valid responses")), use_container_width=True)
        else:
            st.caption("Question group not detected.")

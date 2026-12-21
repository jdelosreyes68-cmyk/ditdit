import streamlit as st
from utils.purok import purok_table, respondent_scores
from utils.scoring import awareness_level, mean_percent


def render(ctx):
    df = ctx["df"]
    st.subheader("Survey Overview")
    a, b, c, d = st.columns(4)
    a.metric("Survey records", len(df)); b.metric("Columns", df.shape[1]); c.metric("Duplicate rows", int(df.duplicated().sum())); d.metric("Missing cells", int(df.isna().sum().sum()))
    st.markdown("### Objective-aligned indicators")
    sc = respondent_scores(ctx)
    aw = sc["Awareness"].mean()
    e, f, g = st.columns(3)
    e.metric("Awareness score", f"{mean_percent(aw):.1f}%", f"{awareness_level(aw)} ({aw:.2f} / 5)", delta_color="off")
    if ctx["q31"]:
        f.metric("Likely to participate", f"{(df['_Participation Target'] == 'Likely to participate').sum() / max(int(df['_Participation Target'].notna().sum()), 1) * 100:.1f}%")
    t = purok_table(ctx)
    if t is not None:
        top = t["Readiness"].idxmax()
        g.metric("Highest-readiness purok", top, f"{t.loc[top, 'Readiness (%)']:.1f}%", delta_color="off")
    st.info("Open 'Purok Heatmap' for the purok ranking and 'Participation Prediction' for the model comparison.")
    st.dataframe(df.head(10), use_container_width=True)
    st.download_button("Download uploaded data as CSV", df.to_csv(index=False).encode(), "amws_uploaded_data.csv", "text/csv")

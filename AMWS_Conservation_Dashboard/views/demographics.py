import streamlit as st
def render(ctx):
 df=ctx["df"]; cols=ctx["demographics"]; st.subheader("Community Demographic Profile")
 if not cols: st.warning("No demographic columns were automatically identified. Check survey headers.")
 for c in cols:
  with st.expander(c): st.bar_chart(df[c].fillna("Missing").value_counts(),color="#174D38")
 if cols: st.dataframe(df[cols].describe(include="all").T,use_container_width=True)

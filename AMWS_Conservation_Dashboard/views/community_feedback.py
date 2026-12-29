import streamlit as st
def render(ctx):
 df=ctx["df"]; st.subheader("Community Feedback")
 cols=[c for c in df.columns if any(t in c.lower() for t in ["ideas or suggestions","problems observed","why do others not participate","suggestion","feedback"])]
 if cols:
  for c in cols:
   st.markdown("#### "+c); vals=df[c].dropna().astype(str); st.metric("Responses",len(vals)); st.dataframe(vals.value_counts().head(30).rename("Frequency").to_frame(),use_container_width=True); st.download_button("Download: "+c,vals.to_csv(index=False).encode(),"feedback_"+str(cols.index(c)+1)+".csv","text/csv")
 else: st.info("Open-ended response columns were not detected.")

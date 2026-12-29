import streamlit as st, pandas as pd
def render(ctx):
 df=ctx["df"]; n=ctx["numeric"]; report=ctx.get("clean_report",{}); st.subheader("Data Preparation & Quality")
 st.success("Cleaning is performed only after the Load & Clean Data button is clicked in the sidebar.")
 a,b,c,d=st.columns(4); a.metric("Rows retained",len(df)); b.metric("Duplicates removed",report.get("duplicate_rows_removed",0)); c.metric("Empty rows removed",report.get("empty_rows_removed",0)); d.metric("Missing cells retained",int(df.isna().sum().sum()))
 if report.get("consent_column"): st.info(f"Consent filter applied using: {report['consent_column']} · {report.get('consent_rows_removed',0)} rows excluded.")
 st.markdown("### Cleaning summary")
 st.dataframe(pd.DataFrame([{"Step":"Blank cells","Action":"Empty strings converted to missing values; missing responses retained"},{"Step":"Empty rows","Action":f"Removed {report.get('empty_rows_removed',0)} fully empty rows"},{"Step":"Duplicate rows","Action":f"Removed {report.get('duplicate_rows_removed',0)} exact duplicates"},{"Step":"Consent","Action":f"Filtered {report.get('consent_rows_removed',0)} records without affirmative consent" if report.get("consent_column") else "No consent column detected; no consent filter applied"}],columns=["Step","Action"]),hide_index=True,use_container_width=True)
 quality=pd.DataFrame({"Column":df.columns,"Missing":df.isna().sum().values,"Missing %":(df.isna().mean()*100).round(1).values,"Data type":df.dtypes.astype(str).values}); st.markdown("### Missing values and data types"); st.dataframe(quality,use_container_width=True)
 st.markdown("### Recognized numeric survey scores"); st.caption("Likert/agreement responses are mapped to numeric values. Negative attitude items Q16–18 are reverse scored where detected. No missing responses are imputed in this cleaning step.")
 st.dataframe(n.head(12),use_container_width=True); st.download_button("Download cleaned dataset (CSV)",df.to_csv(index=False).encode(),"amws_cleaned_data.csv","text/csv"); st.download_button("Download numeric survey scores",n.to_csv(index=False).encode(),"amws_numeric_scores.csv","text/csv")

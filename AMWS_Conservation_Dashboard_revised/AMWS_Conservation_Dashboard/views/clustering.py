import streamlit as st, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
def render(ctx):
 n=ctx["numeric"]; df=ctx["df"]; st.subheader("K-Means Behavioral Segmentation"); available=n.columns[n.notna().sum()>0].tolist()
 if len(available)<2: st.warning("At least two usable scored items are required."); return
 selected=st.multiselect("Select behavioral/attitude items",available,default=available); k=st.slider("Number of clusters (K)",2,8,3)
 if selected:
  X=n[selected].dropna()
  if len(X)<k: st.warning("Not enough complete rows for selected K."); return
  xs=StandardScaler().fit_transform(X); labels=KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(xs); out=df.loc[X.index].copy(); out["Cluster"]=labels
 st.metric("Rows used",len(X)); st.metric("Rows omitted",len(df)-len(X)); counts=out.Cluster.value_counts().sort_index(); st.bar_chart(counts,color="#174D38")
 profile=out.groupby("Cluster")[selected].mean(numeric_only=True).round(2); st.markdown("#### Cluster profiles (original 1–5 scores)"); st.dataframe(profile,use_container_width=True); st.dataframe(counts.rename("Members").to_frame(),use_container_width=True); st.download_button("Download cluster assignments",out.to_csv(index=False).encode(),"amws_cluster_assignments.csv","text/csv")
 st.caption("Use calculated profiles to interpret clusters; labels are not automatically assigned.")

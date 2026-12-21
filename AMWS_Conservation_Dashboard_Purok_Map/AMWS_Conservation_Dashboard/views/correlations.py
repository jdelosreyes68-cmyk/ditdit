import streamlit as st, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
def render(ctx):
 n=ctx["numeric"]; df=ctx["df"]; st.subheader("Spearman Associations & Random Forest Feature Importance"); cols=[c for c in n.columns if n[c].notna().sum()>2]
 if len(cols)>=2:
  corr=n[cols].corr(method="spearman"); st.markdown("#### Spearman correlation matrix"); fig,ax=plt.subplots(figsize=(10,7)); sns.heatmap(corr,annot=True,cmap="Greens",center=0,ax=ax); st.pyplot(fig); plt.close(fig)
 if ctx["q31"] and df["_Participation Target"].notna().sum()>10:
  target=df["_Participation Target"]; idx=target.dropna().index; candidates=[c for c in ctx["demographics"]+ctx["likert_cols"] if c not in ctx["q26_30"] and c!=ctx["q31"]]; selected=st.multiselect("Variables for importance analysis",candidates,default=candidates)
  if selected and target.loc[idx].nunique()>1:
   X=df.loc[idx,selected]; y=target.loc[idx]; cat=list(X.select_dtypes(include=["object","category"]).columns); num=list(X.select_dtypes(exclude=["object","category"]).columns); prep=ColumnTransformer([("num",SimpleImputer(strategy="median"),num),("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("ohe",OneHotEncoder(handle_unknown="ignore"))]),cat)]); pipe=Pipeline([("prep",prep),("rf",RandomForestClassifier(n_estimators=300,random_state=42,class_weight="balanced"))])
   try: pipe.fit(X,y); names=pipe.named_steps["prep"].get_feature_names_out(); imp=pipe.named_steps["rf"].feature_importances_; importance=pd.Series(imp,index=names).sort_values(ascending=False).head(20); st.bar_chart(importance,color="#2F7654"); st.dataframe(importance.rename("Importance").to_frame(),use_container_width=True)
   except Exception as e: st.warning(f"Importance calculation failed: {e}")
 else: st.info("Q31 target is required for target-related feature importance.")

from pathlib import Path
import streamlit as st
from utils.data import read_upload, clean_survey_data, build_context
from views import overview,data_preparation,demographics,knowledge_attitudes,purok_heatmap,clustering,prediction,correlations,community_feedback,policy_recommendations,model_evaluation
APP_DIR=Path(__file__).resolve().parent
st.set_page_config(page_title="AMWS | Conservation Analytics",page_icon="🌿",layout="wide")
css=APP_DIR/"assets"/"theme.css"
if css.exists(): st.markdown("<style>"+css.read_text(encoding="utf-8")+"</style>",unsafe_allow_html=True)
else: st.warning("Theme stylesheet not found: assets/theme.css")
with st.sidebar:
 st.markdown('<div class="sidebar-brand"><div><strong>AMWS ANALYTICS</strong><small>Research dashboard</small></div></div>',unsafe_allow_html=True)
 page=st.radio("Navigation",["Overview","Data Preparation","Demographic Profile","Knowledge & Attitudes","Purok Heatmap","Behavioral Clusters","Participation Prediction","Model Evaluation","Correlations & Drivers","Community Feedback","Decision-making & Policy Recommendations"],label_visibility="collapsed")
 st.divider(); uploaded=st.file_uploader("Upload survey dataset",type=["xlsx","xls","csv"],help="Upload your survey workbook or CSV. Then click Load & Clean Data.")
 if uploaded is not None:
  if st.button("🌿 Load & Clean Data",type="primary",key="load_clean_button"):
   try:
    raw=read_upload(uploaded); cleaned,report=clean_survey_data(raw)
    st.session_state["amws_cleaned_df"]=cleaned; st.session_state["amws_clean_report"]=report; st.session_state["amws_upload_name"]=uploaded.name
    st.success("Dataset loaded and cleaned.")
   except Exception as e: st.error(f"Could not load and clean dataset: {e}")
 st.caption("Upload first, then click Load & Clean Data to start analysis.")
st.markdown('<div class="hero"><div class="hero-kicker">COMMUNITY • DATA • CONSERVATION</div><h1>Agusan Marsh <span>Conservation Analytics</span></h1><p>Survey insights for community-centered conservation planning</p><div class="hero-location">San Marcos · Bunawan · Agusan del Sur</div></div>',unsafe_allow_html=True)
if uploaded is None or "amws_cleaned_df" not in st.session_state:
 st.markdown('<div class="empty-state"><h2>Your workspace is ready</h2><p>Upload your community survey workbook in the sidebar, then click <b>Load & Clean Data</b> to unlock research-aligned analysis.</p><div class="empty-note">No fabricated metrics or sample results are displayed.</div></div>',unsafe_allow_html=True)
 st.stop()
df=st.session_state["amws_cleaned_df"]; ctx=build_context(df); ctx["clean_report"]=st.session_state.get("amws_clean_report",{})
renderers={"Overview":overview.render,"Data Preparation":data_preparation.render,"Demographic Profile":demographics.render,"Knowledge & Attitudes":knowledge_attitudes.render,"Purok Heatmap":purok_heatmap.render,"Behavioral Clusters":clustering.render,"Participation Prediction":prediction.render,"Model Evaluation":model_evaluation.render,"Correlations & Drivers":correlations.render,"Community Feedback":community_feedback.render,"Decision-making & Policy Recommendations":policy_recommendations.render}
renderers[page](ctx)
st.sidebar.caption(f"Loaded dataset: {st.session_state.get('amws_upload_name','uploaded data')}")

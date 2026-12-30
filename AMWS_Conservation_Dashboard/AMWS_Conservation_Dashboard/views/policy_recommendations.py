import streamlit as st
def render(ctx):
 st.subheader("Decision-making & Policy Recommendations")
 st.markdown("This section translates verified survey and cluster outputs into planning considerations. Suggestions are not presented as established findings until supported by uploaded data.")
 st.markdown("### Planning priorities")
 st.markdown("""- **Awareness and education:** consider locally relevant, accessible conservation information where knowledge scores or feedback identify gaps.\n- **Participation opportunities:** design flexible activities and clear roles based on expressed willingness and barriers.\n- **Community partnerships:** coordinate with local leaders, sanctuary stakeholders and relevant agencies.\n- **Monitoring and evaluation:** establish measurable participation and awareness indicators before and after activities.\n- **Cluster-specific program design:** once clusters are calculated, map each segment's demonstrated strengths and gaps to suitable engagement approaches.""")
 st.markdown("### Community Conservation Program planning template")
 st.dataframe([{ "Behavioral segment":"Cluster label (from analysis)","Profile evidence":"Insert calculated cluster profile","Possible intervention":"Match activities to demonstrated needs","Monitoring indicator":"Attendance, activity completion, follow-up survey"},{"Behavioral segment":"Cluster label (from analysis)","Profile evidence":"Insert calculated cluster profile","Possible intervention":"Co-design with segment representatives","Monitoring indicator":"Participation and feedback"}],use_container_width=True)
 st.markdown("### Decision-making checklist")
 st.markdown("""1. Validate cluster profiles and model performance.\n2. Confirm priorities with community representatives.\n3. Identify feasible partner agencies, resources and schedule.\n4. Pilot interventions and define indicators.\n5. Review results and adapt the conservation plan.""")
 st.warning("These are planning prompts—not causal findings or official policy recommendations. Validate them with the community and local conservation authorities.")
 st.download_button("Download policy-planning template", "Cluster,Profile Evidence,Intervention,Partner,Indicator,Timeline\n", "amws_policy_planning_template.csv", "text/csv")

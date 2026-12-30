import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from utils.modeling import build_features, compare_models


def silhouette_meaning(s):
    """Kaufman & Rousseeuw (1990) guide."""
    if s <= 0.25:
        return "No substantial structure"
    if s <= 0.50:
        return "Weak structure"
    if s <= 0.70:
        return "Reasonable structure"
    return "Strong structure"


@st.cache_data(show_spinner="Evaluating clusters...")
def cluster_scores(X):
    xs = StandardScaler().fit_transform(X)
    rows, stability = [], None
    for k in range(2, 9):
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(xs)
        rows.append({"Clusters (K)": k, "Silhouette": silhouette_score(xs, labels),
                     "Davies-Bouldin": davies_bouldin_score(xs, labels)})
        if k == 3:
            stability = [adjusted_rand_score(labels, KMeans(n_clusters=3, random_state=i, n_init=10).fit_predict(xs)) for i in range(5)]
    return pd.DataFrame(rows).set_index("Clusters (K)"), stability


@st.cache_data(show_spinner="Cross-validating classification models...")
def classifier_scores(X, y, num_cols, cat_cols):
    return compare_models(X, y, num_cols, cat_cols, True)


def render(ctx):
    st.subheader("Model Evaluation")
    n, df = ctx["numeric"], ctx["df"]

    st.markdown("### 1. Clustering (K-means, 3 clusters)")
    X = n.loc[:, n.notna().any()].dropna()
    if X.shape[1] < 2 or len(X) < 10:
        st.warning("Not enough complete scored answers to evaluate clusters.")
    else:
        table, stability = cluster_scores(X)
        sil = table.loc[3, "Silhouette"]
        a, b, c = st.columns(3)
        a.metric("Silhouette score", f"{sil:.2f}", help="Ranges from -1 to 1. Higher means better separated clusters.")
        b.metric("Davies-Bouldin index", f"{table.loc[3, 'Davies-Bouldin']:.2f}", help="Lower is better.")
        c.metric("Respondents used", len(X))
        message = f"**{silhouette_meaning(sil)}** (Kaufman and Rousseeuw guide: 0.25 or less means no substantial structure)."
        if sil <= 0.25:
            st.warning(message + " Present the clusters as descriptive profiles, not distinct natural groups.")
        else:
            st.info(message)
        st.caption(f"Agreement of the 3-cluster result across five other random starts (adjusted Rand index, 1 = identical): "
                   f"{min(stability):.2f} to {max(stability):.2f}.")
        st.markdown("**Comparison across numbers of clusters**")
        st.dataframe(table.style.format("{:.3f}"), use_container_width=True)

    st.markdown("### 2. Participation classification (5-fold cross-validation, 3 repeats)")
    if not ctx.get("q31"):
        st.warning("Q31 participation-likelihood target not detected.")
        return
    y = df["_Participation Target"]
    labeled = y.notna()
    if y[labeled].nunique() < 2 or y[labeled].value_counts().min() < 10:
        st.info("Both classes need at least 10 labeled respondents.")
        return
    Xc, num_cols, cat_cols = build_features(ctx, True, [])
    res = classifier_scores(Xc[labeled], y[labeled], num_cols, cat_cols)
    models = res.drop(index="Majority-class baseline")
    base = res.loc["Majority-class baseline", "Accuracy"]
    a, b, c = st.columns(3)
    a.metric("Best accuracy", f"{models['Accuracy'].max():.1%}")
    b.metric("Baseline accuracy", f"{base:.1%}", help="Always predicting the most common class.")
    c.metric("Best ROC AUC", f"{models['ROC AUC'].max():.2f}")
    st.dataframe(res[["Accuracy", "Balanced accuracy", "Macro F1", "ROC AUC"]].style.format("{:.3f}", na_rep="-"),
                 use_container_width=True)
    gain = (models["Accuracy"].max() - base) * 100
    auc = models["ROC AUC"].max()
    verdict = ("Accuracy is close to the baseline, so do not rely on accuracy alone. " if gain < 5
               else f"The best accuracy is {gain:.1f} points above the baseline. ")
    verdict += ("The best ROC AUC shows acceptable discrimination (0.70 to below 0.80; Hosmer et al., 2013)." if 0.7 <= auc < 0.8
                else "The best ROC AUC shows poor discrimination (below 0.70)." if auc < 0.7
                else "The best ROC AUC shows excellent or better discrimination (0.80 or higher).")
    st.warning(verdict) if gain < 5 else st.info(verdict)
    st.caption("Predictors: all Likert items, including willingness (Q26-30); class balancing on; no demographics. "
               "Confusion matrices are on the Participation Prediction page.")

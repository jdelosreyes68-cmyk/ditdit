import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
from utils.modeling import build_features, compare_models, out_of_fold, POSITIVE


@st.cache_data(show_spinner="Comparing models with repeated 5-fold cross-validation...")
def _compare(X, y, num_cols, cat_cols, balance):
    return compare_models(X, y, num_cols, cat_cols, balance)


@st.cache_data(show_spinner=False)
def _oof(X, y, num_cols, cat_cols, name, balance):
    return out_of_fold(X, y, num_cols, cat_cols, name, balance)


def render(ctx):
    df = ctx["df"]
    st.subheader("Future Conservation Participation Classification")
    if not ctx.get("q31"):
        st.warning("Q31 participation-likelihood target not detected.")
        return
    target = "_Participation Target"
    labeled = df[target].notna()
    st.metric("Records with target labels", int(labeled.sum()))
    st.caption("Target: Likely / Very Likely = 'Likely to participate'; Neutral, Unlikely and Very Unlikely = 'Unlikely / uncertain'. "
               "Models are scored with repeated stratified 5-fold cross-validation, so every respondent is tested on a model that never saw them.")

    use_will = st.checkbox("Include willingness items (Q26-30) as predictors", value=True,
                           help="Q26-30 measure willingness to volunteer, plant trees, support initiatives and attend workshops. They are closely related to Q31, "
                                "so accuracy is higher with them. Untick to predict from awareness, attitudes and behavior only.")
    optional = [c for c in ctx["demographics"] if c != ctx["q31"]]
    demo = st.multiselect("Optional demographic predictors", optional, default=[])
    balance = st.checkbox("Balance classes", value=True, help="Weights the smaller 'Unlikely / uncertain' group more so the models do not just predict 'Likely' for everyone.")

    X, num_cols, cat_cols = build_features(ctx, use_will, demo)
    Xl, y = X[labeled], df.loc[labeled, target]
    if y.nunique() < 2 or y.value_counts().min() < 10:
        st.info("Both classes need at least 10 labeled respondents for cross-validation.")
        return

    table = _compare(Xl, y, num_cols, cat_cols, balance)
    models = table.drop(index="Majority-class baseline")
    best = models["Macro F1"].idxmax()
    base_acc = table.loc["Majority-class baseline", "Accuracy"]

    a, b, c, d = st.columns(4)
    a.metric("Best model", best)
    b.metric("Accuracy", f"{models.loc[best, 'Accuracy'] * 100:.1f}%", f"{(models.loc[best, 'Accuracy'] - base_acc) * 100:+.1f} pts vs baseline")
    c.metric("Balanced accuracy", f"{models.loc[best, 'Balanced accuracy'] * 100:.1f}%")
    d.metric("ROC AUC", f"{models.loc[best, 'ROC AUC']:.2f}")

    st.markdown("### Model comparison (cross-validated)")
    show = table[["Accuracy", "Balanced accuracy", "Macro F1", "ROC AUC"]].copy()
    st.dataframe((show * 1).round(3).style.format("{:.3f}", na_rep="-").highlight_max(axis=0, color="#cfe8d5"), use_container_width=True)
    st.bar_chart(table[["Accuracy", "Balanced accuracy", "Macro F1"]], color=["#174D38", "#5B9873", "#A3C6AE"])
    st.caption(f"The majority-class baseline predicts 'Likely to participate' for everyone and scores {base_acc * 100:.1f}% accuracy. "
               "Balanced accuracy and macro F1 show whether a model also finds the respondents who are unlikely or unsure, which accuracy alone hides. "
               "Accuracy is the mean of 15 test folds (5 folds x 3 repeats); fold-to-fold SD is about 3-6 points.")

    inspect = st.selectbox("Inspect model", list(models.index), index=list(models.index).index(best))
    y_true, p_pos, classes = _oof(Xl, y, num_cols, cat_cols, inspect, balance)
    other = [k for k in classes if k != POSITIVE][0]
    threshold = st.slider(f"Probability threshold for '{POSITIVE}'", .20, .80, .50, .05,
                          help="Exploratory only. Choosing the threshold on the same data you report is optimistic.")
    pred = [POSITIVE if p >= threshold else other for p in p_pos]
    labels = [POSITIVE, other]
    cm = confusion_matrix(y_true, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, ax=ax, cmap="Greens")
    ax.set_xlabel("Predicted class"); ax.set_ylabel("Actual class"); ax.set_title(f"{inspect}: Confusion Matrix (out-of-fold)")
    plt.xticks(rotation=20, ha="right"); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    rep = pd.DataFrame(classification_report(y_true, pred, labels=labels, zero_division=0, output_dict=True)).T
    st.markdown("### Per-class performance")
    st.dataframe(rep.round(3), use_container_width=True)
    st.code(classification_report(y_true, pred, labels=labels, zero_division=0))

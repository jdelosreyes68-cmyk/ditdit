"""Participation classification: model definitions and cross-validated comparison (no Streamlit dependency)."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

POSITIVE = "Likely to participate"
SEED = 42


def build_features(ctx, use_willingness=True, demographic_cols=()):
    """Numeric Likert scores (negative items reverse scored) plus optional categorical demographics."""
    n = ctx["numeric"]; df = ctx["df"]
    item_cols = ctx["q6_10"] + ctx["q11_15"] + ctx["q16_18"] + ctx["q19_25"] + (ctx["q26_30"] if use_willingness else [])
    X = pd.concat([n[item_cols], df[list(demographic_cols)].astype("object")], axis=1)
    return X, item_cols, list(demographic_cols)


def _prep(num_cols, cat_cols, scale):
    num_steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                          ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
    ])


def model_zoo(balance=True):
    cw = "balanced" if balance else None
    lr = lambda: LogisticRegression(max_iter=3000, C=0.3, class_weight=cw)
    svm = lambda: SVC(C=1.0, kernel="rbf", probability=True, class_weight=cw, random_state=SEED)
    rf = lambda: RandomForestClassifier(n_estimators=400, min_samples_leaf=3, max_features="sqrt",
                                        class_weight=("balanced_subsample" if balance else None), random_state=SEED, n_jobs=-1)
    return {
        "Decision Tree": (lambda: DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, class_weight=cw, random_state=SEED), False),
        "Naive Bayes": (lambda: GaussianNB(), False),
        "Logistic Regression": (lr, True),
        "Support Vector Machine": (svm, True),
        "Random Forest": (rf, False),
        "Ensemble (LR + SVM + RF)": (lambda: VotingClassifier([("lr", Pipeline([("s", StandardScaler()), ("m", lr())])),
                                                             ("svm", Pipeline([("s", StandardScaler()), ("m", svm())])),
                                                             ("rf", rf())], voting="soft"), False),
    }


def make_pipeline(name, num_cols, cat_cols, balance=True):
    factory, scale = model_zoo(balance)[name]
    return Pipeline([("prep", _prep(num_cols, cat_cols, scale)), ("model", factory())])


def compare_models(X, y, num_cols, cat_cols, balance=True, n_splits=5, n_repeats=3):
    """Repeated stratified CV. Returns (table of mean/std metrics, out-of-fold probability of the positive class per model)."""
    y = y.astype(str).values
    rows, oof = [], {}
    splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    splits = list(splitter.split(X, y))
    def score(estimator_factory):
        acc, bal, f1, auc = [], [], [], []
        for tr, te in splits:
            est = estimator_factory(); est.fit(X.iloc[tr], y[tr]); pred = est.predict(X.iloc[te])
            acc.append(accuracy_score(y[te], pred)); bal.append(balanced_accuracy_score(y[te], pred)); f1.append(f1_score(y[te], pred, average="macro"))
            if hasattr(est, "predict_proba"):
                pos = list(est.classes_).index(POSITIVE); auc.append(roc_auc_score(y[te] == POSITIVE, est.predict_proba(X.iloc[te])[:, pos]))
        return acc, bal, f1, auc
    def add(label, acc, bal, f1, auc):
        rows.append({"Model": label, "Accuracy": np.mean(acc), "Accuracy SD": np.std(acc), "Balanced accuracy": np.mean(bal),
                     "Macro F1": np.mean(f1), "ROC AUC": np.mean(auc) if auc else np.nan})
    for name in model_zoo(balance):
        add(name, *score(lambda name=name: make_pipeline(name, num_cols, cat_cols, balance)))
    base = lambda: Pipeline([("prep", _prep(num_cols, cat_cols, False)), ("model", DummyClassifier(strategy="most_frequent"))])
    acc, bal, f1, _ = score(base); add("Majority-class baseline", acc, bal, f1, [])
    table = pd.DataFrame(rows).set_index("Model")
    return table


def out_of_fold(X, y, num_cols, cat_cols, name, balance=True):
    """Out-of-fold predictions and positive-class probabilities for every labeled respondent (one prediction each, never trained on)."""
    y = y.astype(str).values
    pipe = make_pipeline(name, num_cols, cat_cols, balance)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")
    classes = sorted(set(y)); pos = classes.index(POSITIVE)
    return y, proba[:, pos], classes

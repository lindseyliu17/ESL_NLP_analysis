"""Automated essay scoring for English learner essays.

Classifies essay proficiency (low, medium, high) in the ETS Corpus of Non-Native
Written English with a TF-IDF baseline and an enhanced model that adds lexical
diversity and negation features. Run from the repository root:

    python 03_automated_essay_scoring/aes_pipeline.py

The licensed corpus is not included; see data/README.md.
"""


# Install dependencies with: pip install -r requirements.txt

import sys
import re
import numpy as np
import pandas as pd
import spacy
import sklearn
import os

from tqdm.auto import tqdm

# NOTE: some imports are kept for optional models
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    cohen_kappa_score,
    precision_recall_fscore_support
)

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    from spacy.cli import download
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

# --- Version info (for methods / reproducibility)
print("Python version:", sys.version.split()[0])
print("pandas version:", pd.__version__)
print("numpy version:", np.__version__)
print("scikit-learn version:", sklearn.__version__)
print("spaCy version:", spacy.__version__)

"""Python version: 3.12.12
pandas version: 2.2.2
numpy version: 2.0.2
scikit-learn version: 1.6.1
spaCy version: 3.8.11
"""

# CD & load files
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
OUT_DIR = os.path.join(BASE_DIR, "output")  # not committed: contains essay text
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# Load the dataset and check label balance
df_full = pd.read_csv(os.path.join(DATA_DIR, "ETS_Corpus_full.csv"))
print(df_full.head())

# Absolute counts
label_count = df_full["label"].value_counts().sort_index()
print("\nLabel counts:\n", label_count)

# Proportions
label_pct = df_full["label"].value_counts(normalize=True).sort_index()
print("\nLabel proportions:\n", label_pct)

# Combined table
baseline_dist = pd.concat([label_count, label_pct], axis=1)
baseline_dist.columns = ["n", "pct"]
print("\nBaseline label distribution:\n", baseline_dist)

# Functions for lexical diversity features:

def ttr(tokens):
    if len(tokens) == 0:
        return np.nan
    return len(set(tokens)) / len(tokens)


def mattr(tokens, w=50, step=1) -> float:
    """
    Moving-Average TTR (MATTR; Covington & McFall, 2010).
    """
    n = len(tokens)
    if n == 0:
        return np.nan
    if n <= w:
        return ttr(tokens)

    starts = range(0, n - w + 1, step)
    window_ttrs = []
    for s in starts:
        window = tokens[s : s + w]
        window_ttrs.append(len(set(window)) / w)
    return float(np.mean(window_ttrs))


def mtld(tokens, threshold=0.72) -> float:
    """
    MTLD (McCarthy & Jarvis, 2010) with forward and backward pass.
    """
    n = len(tokens)
    if n == 0:
        return np.nan

    def mtld_calc(toks):
        factors, types, start = 0.0, set(), 0
        for i, tok in enumerate(toks, 1):
            types.add(tok)
            ttr_cur = len(types) / (i - start)
            if ttr_cur <= threshold:
                factors += 1.0
                start, types = i, set()

        remainder = len(toks) - start
        if remainder > 0:
            remainder_ttr = len(types) / remainder
            partial = (1 - remainder_ttr) / (1.0 - threshold)
            if partial > 0:
                factors += partial

        if factors == 0.0:
            return float(len(toks))
        return len(toks) / factors

    fwd = mtld_calc(tokens)
    bwd = mtld_calc(tokens[::-1])
    return float(np.nanmean([fwd, bwd]))

# Functions for grammatical features: 1) missing aux and correct aux
def has_aux(verb_token):
    """
    True if verb_token already has an auxiliary child (do/does/did, modals, BE/HAVE).
    """
    aux_lemmas = {
        "do", "does", "did",
        "can", "could", "should", "would", "will",
        "shall", "may", "might", "must",
        "be", "am", "is", "are", "was", "were",
        "have", "has", "had",
    }
    for child in verb_token.children:
        if child.dep_ in ("aux", "auxpass") and child.lemma_.lower() in aux_lemmas:
            return True
    return False

def has_subj(verb_token):
    """
    True if verb_token has an explicit surface subject in its clause.
    """
    for child in verb_token.children:
        if child.dep_ in ("nsubj", "nsubjpass", "expl", "csubj"):
            return True
    return False

pattern_miss_aux = re.compile(
    r"\b("
    r"I|You|He|She|We|They|It|"
    r"(?:My|Our|The|This|These|Those|That)\s+\w+|"
    r"\w+"
    r")\s+not\s+\w+",
    flags=re.IGNORECASE,
)

def regex_screen(sent_text: str) -> bool:
    """Return True if the sentence looks like SUBJECT not VERB(/predicate)."""
    return bool(pattern_miss_aux.search(sent_text))

def detect_miaux(sent):
    """
    Return 1 if this sentence contains missing-aux negation; else 0.
    """

    for token in sent:
        if token.dep_ == "neg" and token.text.lower() in ("not", "n't"):
            head = token.head

            # keep neg ~ verb adjacency tight
            if abs(head.i - token.i) > 2:
                continue
            if head.pos_ not in ("VERB", "AUX"):
                continue
            if not head.text.isalpha():
                continue

            allowed_tags = {"VB", "VBP", "VBZ", "VBD", "VBN"}
            if head.tag_ not in allowed_tags:
                continue

            # must have explicit subject
            if not has_subj(head):
                continue

            # already grammatical if the head itself is BE/HAVE/DO
            be_like = {"be", "am", "'m", "’m", "m", "is", "'s", "’s", "are", "'re", "was", "were", "im"}
            have_like = {"have", "has", "had", "'ve", "’ve"}
            do_like = {"do", "does", "did"}
            if (
                head.lemma_.lower() in be_like
                or head.text.lower() in be_like
                or head.lemma_.lower() in have_like
                or head.text.lower() in have_like
                or head.lemma_.lower() in do_like
                or head.text.lower() in do_like
            ):
                continue

            # flag only if no supporting auxiliary present
            if not has_aux(head):
                return 1

    return 0


def count_neg_sites(doc):
    """Count negation markers (not / n't) attached to verbs/aux in the essay."""
    count = 0
    for token in doc:
        if token.dep_ == "neg" and token.text.lower() in ("not", "n't"):
            head = token.head
            if head.pos_ in ("VERB", "AUX"):
                count += 1
    return count

def count_correct_negation(doc):
    """
    Count sentences with grammatical negation:
      - includes not / n't
      - neg modifies verb/aux
      - clause has a subject
      - and either head is BE/HAVE/DO or has an aux child.
    """
    be_like = {"be", "am", "'m", "’m", "m", "is", "'s", "’s", "are", "'re", "was", "were", "im"}
    have_like = {"have", "has", "had", "'ve", "’ve"}
    do_like = {"do", "does", "did"}

    correct_count = 0

    for sent in doc.sents:

        flagged_this_sent = False

        for token in sent:
            if token.dep_ == "neg" and token.text.lower() in ("not", "n't"):
                head = token.head

                if abs(head.i - token.i) > 2:
                    continue
                if head.pos_ not in ("VERB", "AUX"):
                    continue
                if not head.text.isalpha():
                    continue

                allowed_tags = {"VB", "VBP", "VBZ", "VBD", "VBN"}
                if head.tag_ not in allowed_tags:
                    continue

                if not has_subj(head):
                    continue

                good_head = (
                    head.lemma_.lower() in be_like
                    or head.text.lower() in be_like
                    or head.lemma_.lower() in have_like
                    or head.text.lower() in have_like
                    or head.lemma_.lower() in do_like
                    or head.text.lower() in do_like
                )

                if good_head or has_aux(head):
                    flagged_this_sent = True
                    break  # one per sentence is enough

        if flagged_this_sent:
            correct_count += 1

    return correct_count

# Text-level extractor for features
def extract_features_from_doc(doc) -> dict:
    # lexical
    tokens = [t.text.lower() for t in doc if t.is_alpha]
    length = len(tokens)
    mattr_val = mattr(tokens, w=50, step=1)
    mtld_val = mtld(tokens, threshold=0.72)

    # grammar-level stuff
    neg_missing_count = sum(detect_miaux(sent) for sent in doc.sents)
    correct_count = count_correct_negation(doc)
    neg_sites = count_neg_sites(doc)

    if neg_sites > 0:
        neg_missing_rate = neg_missing_count / neg_sites
        neg_correct_rate = correct_count / neg_sites
    else:
        neg_missing_rate = 0.0
        neg_correct_rate = 0.0

    return {
        "text_length": length,
        "mattr": mattr_val,
        "mtld72": mtld_val,
        "neg_missing_aux_count": neg_missing_count,
        "neg_correct_aux_count": correct_count,
        "neg_sites": neg_sites,
        "neg_missing_aux_rate": neg_missing_rate,
        "neg_correct_aux_rate": neg_correct_rate,
    }

# Feature extraction (run once)

texts = df_full["text"].fillna("").tolist()

feature_dicts = []
for doc in tqdm(
    nlp.pipe(texts, batch_size=50, n_process=1),
    total=len(texts),
    desc="Parsing & extracting features",
):
    feature_dicts.append(extract_features_from_doc(doc))

feature_df = pd.DataFrame(feature_dicts)

df_full_features = pd.concat(
    [df_full.reset_index(drop=True), feature_df.reset_index(drop=True)],
    axis=1
)

# Fill NaNs for scikit-learn
cols_fill0 = ["mattr", "mtld72", "neg_correct_aux_rate"]
df_full_features[cols_fill0] = df_full_features[cols_fill0].fillna(0.0)

# Save for reuse
out_path = os.path.join(OUT_DIR, "ets_features.csv")
df_full_features.to_csv(out_path, index=False)

# Quick sanity check summary
cols_to_summarize = ["text_length", "mattr", "mtld72", "neg_sites", "neg_correct_aux_rate"]
print("\nFeature means by label:\n")
print(df_full_features.groupby("label")[cols_to_summarize].mean())

# Feature generation takes about 10+ minutes, use this to bypass it

# from pathlib import Path

# features_path = Path("ETS_Full_Features.csv")
# df_full_features = pd.read_csv(features_path)

# df_full_features[["mattr", "mtld72", "neg_correct_aux_rate"]] = (
#     df_full_features[["mattr", "mtld72", "neg_correct_aux_rate"]].fillna(0.0)
# )

# # Quick sanity check summary
# cols_to_summarize = ["text_length", "mattr", "mtld72", "neg_sites", "neg_correct_aux_rate"]
# print("\nFeature means by label:\n")
# print(df_full_features.groupby("label")[cols_to_summarize].mean())

# Train-test split:
feature_cols = [
    "text",
    "text_length",
    "mattr",
    "mtld72",
    "neg_correct_aux_rate",
]

X_full = df_full_features[feature_cols]
y_full = df_full_features["label"]

# Stratified 80/20 split
X_train_full, X_test_full, y_train_full, y_test_full = train_test_split(
    X_full,
    y_full,
    test_size=0.2,
    random_state=2025,
    stratify=y_full,
)

# Baseline TD-IDF only model
text_col = "text"

# Use FULL training + the same held-out test set
label_order = ["low", "medium", "high"]
label_to_int = {lab: i for i, lab in enumerate(label_order)}

# Preprocess for tfidf
preprocess_text_only = ColumnTransformer(
    transformers=[
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.9,
                sublinear_tf=True,
            ),
            text_col,
        ),
    ]
)

tfidf_step = ("preprocess", preprocess_text_only)

svm_tfidf = Pipeline(
    steps=[
        tfidf_step,
        ("clf", LinearSVC(class_weight="balanced", random_state=2025)),
    ]
)

# Wrapper to evaluate baseline model options:
def evaluate_model(name, model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # metrics
    cm = confusion_matrix(y_test, y_pred, labels=label_order)
    acc = accuracy_score(y_test, y_pred)

    y_test_int = y_test.map(label_to_int)
    y_pred_int = pd.Series(y_pred).map(label_to_int)
    kappa = cohen_kappa_score(y_test_int, y_pred_int, weights="quadratic")

    print(name)
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)
    print(classification_report(y_test, y_pred, digits=3))
    print("Accuracy:", acc)
    print("Weighted quadratic kappa:", kappa)

    return {"model": name, "accuracy": acc, "weighted_kappa": kappa}, y_pred

# Compare Logistic regression, Random Forests, and SVM
  # Literature points to class weighted linear SVM for this kind of task
  # The comparison is mainly for exploration.

# This block runs about 20 mins, outputs are included at the bottom.
# TFIDF -> SVD for RF
# rf_tfidf = Pipeline(
#     steps=[
#         tfidf_step,
#         ("svd", TruncatedSVD(n_components=200, random_state=2025)),
#         ("clf", RandomForestClassifier(
#             n_estimators=500,
#             random_state=2025,
#             n_jobs=-1,
#         )),
#     ]
# )

# logreg_tfidf = Pipeline([
#     tfidf_step,
#     ("clf", LogisticRegression(
#         multi_class="multinomial",
#         class_weight="balanced",
#         solver="saga",
#         max_iter=5000,
#         n_jobs=-1,
#         random_state=2025
#     ))
# ])

# results, preds = [], {}

# for name, model in [
#     ("Baseline: Linear SVM (TF–IDF)", svm_tfidf),
#     ("Baseline: Logistic Regression (TF–IDF)", logreg_tfidf),
#     ("Baseline: Random Forest (TF–IDF → SVD)", rf_tfidf),  # <- use fast
# ]:
#     res, yhat = evaluate_model(name, model, X_train_full, y_train_full, X_test_full, y_test_full)
#     results.append(res)
#     preds[name] = yhat

# results_df = pd.DataFrame(results).sort_values(["weighted_kappa", "accuracy"], ascending=False)
# print("\nSummary (sorted):")
# print(results_df)


# Summary (sorted):
#                                     model  accuracy  weighted_kappa
# 1  Baseline: Logistic Regression (TF–IDF)  0.705785        0.605560
# 0           Baseline: Linear SVM (TF–IDF)  0.699174        0.570596
# 2  Baseline: Random Forest (TF–IDF → SVD)  0.651240        0.402758

# Baseline SVM (TF–IDF only): run ONCE
results = []
preds = {}

name = "Baseline: Linear SVM (TF–IDF)"

res_base, y_pred_base = evaluate_model(
    name,
    svm_tfidf,
    X_train_full, y_train_full,
    X_test_full,  y_test_full
)

results.append(res_base)
preds[name] = y_pred_base

# Cache baseline summary metrics for plots
acc_base   = res_base["accuracy"]
kappa_base = res_base["weighted_kappa"]

# Compute once; reuse later
y_test_int = y_test_full.map(label_to_int)

# Enhanced model with added features (TF–IDF settings match baseline exactly)
numeric_cols = ["text_length", "mattr", "mtld72", "neg_correct_aux_rate"]

preprocess_full = ColumnTransformer(
    transformers=[
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.9,
                sublinear_tf=True,
            ),
            text_col,
        ),
        ("num", StandardScaler(with_mean=False), numeric_cols),
    ]
)

svm_enh = Pipeline([
    ("preprocess", preprocess_full),
    ("clf", LinearSVC(class_weight="balanced", random_state=2025, max_iter=5000)),
])

svm_enh.fit(X_train_full, y_train_full)
y_pred_enh = svm_enh.predict(X_test_full)
print(classification_report(y_test_full, y_pred_enh, digits=3))

# This model has convergence issue with max_iter = 5000,
  # but given that I plan to do a gridsearch for tuning
  # I decided to keep this model as is and evaluate again after CV

# Grid search cross validation: 3-fold
# CV took about 30 mins, only run once

# param_grid = {
#     "clf__C": [0.01, 0.1, 1, 10],
#     "clf__loss": ["squared_hinge"],
# }

# grid = GridSearchCV(
#     svm_enh,
#     param_grid=param_grid,
#     scoring="f1_weighted",
#     cv=3,
#     n_jobs=-1,
#     verbose=1,
# )

# grid.fit(X_train_full, y_train_full)

# best_svm = grid.best_estimator_

# Best params: {'clf__C': 0.1, 'clf__loss': 'squared_hinge'}
# {'clf__C': 0.1, 'clf__loss': 'squared_hinge'} 0.1 squared_hinge

# Rebuild + fit final tuned model
# Using the CV values from above
final_model = Pipeline([
    ("preprocess", preprocess_full),  # must be the SAME preprocess_full you used in svm_enh
    ("clf", LinearSVC(
        class_weight="balanced",
        random_state=2025,
        max_iter=5000,
        C=0.1,
        loss="squared_hinge",
    )),
])

final_model.fit(X_train_full, y_train_full)
y_pred_final = final_model.predict(X_test_full)

print("\nConfusion matrix (rows=true, cols=pred):")
print(confusion_matrix(y_test_full, y_pred_final, labels=label_order))

print("\nClassification report:")
print(classification_report(y_test_full, y_pred_final, digits=3))

acc_final = accuracy_score(y_test_full, y_pred_final)

# weighted quadratic kappa
y_test_int = y_test_full.map(label_to_int)
y_pred_int = pd.Series(y_pred_final).map(label_to_int)
kappa_final = cohen_kappa_score(y_test_int, y_pred_int, weights="quadratic")

print("Test accuracy:", acc_final)
print("Test weighted quadratic kappa:", kappa_final)

# cache for plots
y_pred_enh = y_pred_final
acc_enhanced = acc_final
kappa_enhanced = kappa_final

"""**---------- Plotting code below----------**"""

from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt

# label order
label_order = ["low", "medium", "high"]

# 1. Compute confusion matrices
cm_base = confusion_matrix(y_test_full, y_pred_base, labels=label_order)
cm_enh  = confusion_matrix(y_test_full, y_pred_enh, labels=label_order)

# Shared color scale
vmax = max(cm_base.max(), cm_enh.max())

# 2. Custom colormap (from TC colors)
custom_cmap = LinearSegmentedColormap.from_list(
    "custom_blues",
    ["#CFF2FF", "#66CEF6", "#1690DD", "#005FBE"]
)

x_ticklabels = ["Low", "Medium", "High"]
y_ticklabels = ["Low", "Medium", "High"]

# 3. Plot side-by-side matrices
fig = plt.figure(figsize=(9, 4))

# axes: [left, bottom, width, height]
ax_base = fig.add_axes([0.08, 0.2, 0.39, 0.7])
ax_enh  = fig.add_axes([0.49, 0.2, 0.39, 0.7])
ax_cbar = fig.add_axes([0.90, 0.28, 0.02, 0.54])

# Baseline matrix
im_base = ax_base.imshow(cm_base, cmap=custom_cmap, vmin=0, vmax=vmax)

for i in range(cm_base.shape[0]):
    for j in range(cm_base.shape[1]):
        val = cm_base[i, j]
        rgba = im_base.cmap(im_base.norm(val))
        luminance = 0.299*rgba[0] + 0.587*rgba[1] + 0.114*rgba[2]
        ax_base.text(
            j, i, str(val),
            ha="center", va="center",
            fontsize=16, fontweight="bold",
            color=("white" if luminance < 0.5 else "black")
        )

ax_base.set_xticks(np.arange(len(x_ticklabels)))
ax_base.set_yticks(np.arange(len(y_ticklabels)))
ax_base.set_xticklabels(x_ticklabels, fontsize=12)
ax_base.set_yticklabels(y_ticklabels, fontsize=12)
ax_base.set_xlabel("Predicted label", labelpad=10)
ax_base.set_ylabel("True label", labelpad=10)
ax_base.xaxis.label.set_fontsize(14)
ax_base.yaxis.label.set_fontsize(14)
ax_base.set_title("Baseline: TF–IDF only", fontsize=14, pad=10)

# Enhanced matrix
im_enh = ax_enh.imshow(cm_enh, cmap=custom_cmap, vmin=0, vmax=vmax)

for i in range(cm_enh.shape[0]):
    for j in range(cm_enh.shape[1]):
        val = cm_enh[i, j]
        rgba = im_enh.cmap(im_enh.norm(val))
        luminance = 0.299*rgba[0] + 0.587*rgba[1] + 0.114*rgba[2]
        ax_enh.text(
            j, i, str(val),
            ha="center", va="center",
            fontsize=16, fontweight="bold",
            color=("white" if luminance < 0.5 else "black")
        )

ax_enh.set_xticks(np.arange(len(x_ticklabels)))
ax_enh.set_yticks(np.arange(len(y_ticklabels)))
ax_enh.set_xticklabels(x_ticklabels, fontsize=12)
ax_enh.set_yticklabels(y_ticklabels, fontsize=12)
ax_enh.set_xlabel("Predicted label", labelpad=10)
ax_enh.xaxis.label.set_fontsize(14)
ax_enh.set_title("Enhanced: TF–IDF + linguistic", fontsize=14, pad=10)

# Shared colorbar
cbar = plt.colorbar(im_enh, cax=ax_cbar)
cbar.set_label("Count", rotation=90, labelpad=12, fontsize=14)
cbar.ax.tick_params(labelsize=10)
ax_cbar.set_facecolor("white")
for spine in ax_cbar.spines.values():
    spine.set_visible(False)

# Export for poster
fig.savefig(
    os.path.join(FIG_DIR, "confusion_matrix.png"),
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)
plt.show()

from matplotlib.colors import LinearSegmentedColormap

# 1. Get classification reports as dicts
report_base = classification_report(
    y_test_full, y_pred_base,
    labels=label_order,
    output_dict=True
)

report_enh = classification_report(
    y_test_full, y_pred_enh,
    labels=label_order,
    output_dict=True
)

# Per-class + macro/weighted labels
row_keys = ["low", "medium", "high", "macro avg", "weighted avg"]
row_display = [
    "Low (266)",
    "Medium (1,314)",
    "High (840)",
    "Macro avg",
    "Weighted avg"
]

def get_metric_array(rep, metric_key):
    vals = []
    for k in row_keys:
        vals.append(rep[k][metric_key])
    return np.array(vals)

prec_base  = get_metric_array(report_base, "precision")
rec_base   = get_metric_array(report_base, "recall")
f1_base    = get_metric_array(report_base, "f1-score")

prec_enh   = get_metric_array(report_enh, "precision")
rec_enh    = get_metric_array(report_enh, "recall")
f1_enh     = get_metric_array(report_enh, "f1-score")

# 2. Accuracy and kappa
acc_vals_base = np.array([acc_base, kappa_base])
acc_vals_enh  = np.array([acc_enhanced, kappa_enhanced])
overall_labels = ["Accuracy", "Weighted κ"]

# 3. Plot: 2×2 grid of panels
fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharey=True)
width = 0.35
x = np.arange(len(row_display))

# TC color family
baseline_color = "#66CEF6"   # TC light blue
enhanced_color = "#005FBE"   # TCRoyalBlue

#  Panel (0,0): Precision
ax = axes[0, 0]
ax.bar(x - width/2, prec_base, width,
       label="Baseline (TF–IDF only)",
       color=baseline_color, edgecolor="black")
ax.bar(x + width/2, prec_enh,  width,
       label="Enhanced (TF–IDF + linguistic)",
       color=enhanced_color, edgecolor="black")

# add labels on enhanced bars
for i, v in enumerate(prec_enh):
    ax.text(x[i] + width/2, v + 0.02, f"{v:.2f}",
            ha="center", va="bottom", fontsize=8)

ax.set_title("Precision", fontsize=13)
ax.set_xticks(x)
ax.set_xticklabels(row_display, rotation=25, ha="right", fontsize=8)
ax.set_ylim(0, 1)
ax.set_ylabel("Score")
ax.grid(axis="y", linestyle=":", alpha=0.4)

#  Panel (0,1): Recall
ax = axes[0, 1]
ax.bar(x - width/2, rec_base, width,
       color=baseline_color, edgecolor="black")
ax.bar(x + width/2, rec_enh,  width,
       color=enhanced_color, edgecolor="black")

for i, v in enumerate(rec_enh):
    ax.text(x[i] + width/2, v + 0.02, f"{v:.2f}",
            ha="center", va="bottom", fontsize=8)

ax.set_title("Recall", fontsize=13)
ax.set_xticks(x)
ax.set_xticklabels(row_display, rotation=25, ha="right", fontsize=8)
ax.set_ylim(0, 1)
ax.grid(axis="y", linestyle=":", alpha=0.4)

#  Panel (1,0): F1
ax = axes[1, 0]
ax.bar(x - width/2, f1_base, width,
       color=baseline_color, edgecolor="black")
ax.bar(x + width/2, f1_enh,  width,
       color=enhanced_color, edgecolor="black")

for i, v in enumerate(f1_enh):
    ax.text(x[i] + width/2, v + 0.02, f"{v:.2f}",
            ha="center", va="bottom", fontsize=8)

ax.set_title("F1 score", fontsize=13)
ax.set_xticks(x)
ax.set_xticklabels(row_display, rotation=25, ha="right", fontsize=8)
ax.set_ylim(0, 1)
ax.set_ylabel("Score")
ax.grid(axis="y", linestyle=":", alpha=0.4)

# vertical dashed line between High and summary rows
for row in range(2):
    for col in range(2):
        if (row, col) in [(0, 0), (0, 1), (1, 0)]:
            axes[row, col].axvline(2.5, linestyle="--", color="0.7", linewidth=1)

#  Panel (1,1): Overall accuracy and kappa
ax = axes[1, 1]

# Manually choose compact x positions for the two overall metrics
x2 = np.array([0.0, 1.0])
overall_labels = ["Accuracy", "Weighted κ"]

# Narrower bars
width_overall = 0.22
offset = 0.11

# Baseline bars (left)
ax.bar(
    x2 - offset,
    acc_vals_base,
    width_overall,
    color=baseline_color,
    edgecolor="black"
)

# Enhanced bars (right)
ax.bar(
    x2 + offset,
    acc_vals_enh,
    width_overall,
    color=enhanced_color,
    edgecolor="black"
)

# Add labels
for i, v in enumerate(acc_vals_enh):
    ax.text(
        x2[i] + offset,
        v + 0.02,
        f"{v:.2f}",
        ha="center",
        va="bottom",
        fontsize=8
    )

ax.set_title("Overall metrics", fontsize=13)
ax.set_xticks(x2)
ax.set_xticklabels(overall_labels, fontsize=10)
ax.set_ylim(0, 1)
ax.set_xlim(-0.5, 1.5)
ax.grid(axis="y", linestyle=":", alpha=0.4)


plt.tight_layout(rect=[0, 0.10, 1, 1])
fig.savefig(
    os.path.join(FIG_DIR, "model_comparison.png"),
    dpi=300, bbox_inches="tight", facecolor="white"
)
plt.show()

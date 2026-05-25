import pandas as pd
import numpy as np
from itertools import combinations
from collections import Counter
from pathlib import Path
import os

# ============================================================
INPUT_FILE = r"C:\Users\USER\Downloads\RCR Evaluation\Data\Benign human annotations.csv"
OUTPUT_DIR = r"C:\Users\USER\Downloads\RCR Evaluation\results\Benign_Agreement"
os.makedirs(OUTPUT_DIR, exist_ok=True)

ANNOTATOR_COLS = [
    "Is it Benign (Y/N)?: H1",
    "Is it Benign (Y/N)?: H2",
    "Is it Benign (Y/N)?: H3",
]

def coerce_binary(series):
    s = series.astype(str).str.strip().str.upper()
    mapping = {"Y": 1, "YES": 1, "1": 1, "TRUE": 1, "T": 1,
               "N": 0, "NO": 0, "0": 0, "FALSE": 0, "F": 0}
    return s.map(mapping)

def cohens_kappa_binary(a, b):
    mask = a.notna() & b.notna()
    a = a[mask].astype(int).to_numpy()
    b = b[mask].astype(int).to_numpy()
    if len(a) == 0:
        return np.nan
    po = np.mean(a == b)
    pa = np.mean(a)
    pb = np.mean(b)
    pe = pa * pb + (1 - pa) * (1 - pb)
    if np.isclose(1 - pe, 0):
        return np.nan
    return (po - pe) / (1 - pe)

def fleiss_kappa_binary(ratings):
    N, n = ratings.shape
    n0 = np.sum(ratings == 0, axis=1)
    n1 = np.sum(ratings == 1, axis=1)
    Pi = (n0 * (n0 - 1) + n1 * (n1 - 1)) / (n * (n - 1))
    Pbar = Pi.mean()
    p0 = n0.sum() / (N * n)
    p1 = n1.sum() / (N * n)
    Pe = p0**2 + p1**2
    if np.isclose(1 - Pe, 0):
        return np.nan
    return (Pbar - Pe) / (1 - Pe)

def krippendorff_alpha_nominal(ratings):
    Do_num = 0.0
    Do_den = 0.0
    for row in ratings:
        vals = row[~np.isnan(row)].astype(int)
        m = len(vals)
        if m < 2:
            continue
        counts = Counter(vals)
        Do_num += 2 * counts[0] * counts[1]
        Do_den += m * (m - 1)
    if Do_den == 0:
        return np.nan
    Do = Do_num / Do_den
    flat = ratings[~np.isnan(ratings)].astype(int)
    if len(flat) == 0:
        return np.nan
    p0 = np.mean(flat == 0)
    p1 = 1 - p0
    De = 2 * p0 * p1
    if np.isclose(De, 0):
        return np.nan
    return 1 - (Do / De)

def gwet_ac1_binary(ratings):
    N, n = ratings.shape
    n0 = np.sum(ratings == 0, axis=1)
    n1 = np.sum(ratings == 1, axis=1)
    Pi = (n0 * (n0 - 1) + n1 * (n1 - 1)) / (n * (n - 1))
    Pbar = Pi.mean()
    p1 = n1.sum() / (N * n)
    p0 = 1 - p1
    pe = 2 * p0 * p1 * (n / (n - 1))
    pe = min(pe, 1.0)
    if np.isclose(1 - pe, 0):
        return np.nan
    return (Pbar - pe) / (1 - pe)

# Load and clean
df = pd.read_csv(INPUT_FILE)
missing_cols = [c for c in ANNOTATOR_COLS if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing annotator columns: {missing_cols}")

labels = df[ANNOTATOR_COLS].apply(coerce_binary)
labels = labels.apply(pd.to_numeric, errors="coerce")

# Basic counts
n_items = len(labels)
n_complete = labels.dropna().shape[0]
flat = labels.stack().dropna().astype(int)
positive_rate = (flat == 1).mean()
negative_rate = (flat == 0).mean()

# Complete-case matrix for multi-rater stats
complete = labels.dropna().astype(int)
ratings = complete.values

# Agreement metrics
raw_exact_agreement_all3 = np.mean(
    (ratings[:, 0] == ratings[:, 1]) & (ratings[:, 1] == ratings[:, 2])
) if len(complete) else np.nan

fleiss = fleiss_kappa_binary(ratings) if len(complete) else np.nan
alpha = krippendorff_alpha_nominal(labels.to_numpy(float))
ac1 = gwet_ac1_binary(ratings) if len(complete) else np.nan

pairwise = {}
for a, b in combinations(ANNOTATOR_COLS, 2):
    pairwise[f"cohens_kappa_{a.split(':')[-1].strip()}_{b.split(':')[-1].strip()}"] = cohens_kappa_binary(labels[a], labels[b])

# Majority-vote / consensus counts
if len(complete):
    vote_sum = ratings.sum(axis=1)
    all_yes = int(np.sum(vote_sum == 3))
    all_no = int(np.sum(vote_sum == 0))
    split_2v1 = int(np.sum((vote_sum == 1) | (vote_sum == 2)))
else:
    all_yes = all_no = split_2v1 = np.nan

# Assemble report
rows = [
    ("items_with_any_label", n_items),
    ("items_with_all_3_labels", n_complete),
    ("label_positive_rate", positive_rate),
    ("label_negative_rate", negative_rate),
    ("raw_exact_agreement_all_3", raw_exact_agreement_all3),
    ("fleiss_kappa", fleiss),
    ("krippendorff_alpha_nominal", alpha),
    ("gwet_ac1", ac1),
    ("all_three_yes", all_yes),
    ("all_three_no", all_no),
    ("2_vs_1_split_items", split_2v1),
]
rows.extend(pairwise.items())

report = pd.DataFrame(rows, columns=["metric", "value"])
# Save the report
report.to_csv(os.path.join(OUTPUT_DIR, "agreement_report.csv"), index=False)

# Human-readable interpretation
def interpret_kappa(x):
    if pd.isna(x):
        return "not computable"
    if x < 0:
        return "worse than chance"
    if x < 0.20:
        return "slight"
    if x < 0.40:
        return "fair"
    if x < 0.60:
        return "moderate"
    if x < 0.80:
        return "substantial"
    return "almost perfect"

summary = pd.DataFrame([
    {
        "metric": "sample_size",
        "value": n_items,
        "interpretation": f"{n_complete} items had complete annotations"
    },
    {
        "metric": "positive_label_rate",
        "value": round(positive_rate, 4),
        "interpretation": "strongly skewed toward Y if far above 0.5"
    },
    {
        "metric": "raw_exact_agreement_all3",
        "value": round(raw_exact_agreement_all3, 4),
        "interpretation": "all 3 annotators gave the same label"
    },
    {
        "metric": "fleiss_kappa",
        "value": round(fleiss, 4),
        "interpretation": interpret_kappa(fleiss)
    },
    {
        "metric": "krippendorff_alpha_nominal",
        "value": round(alpha, 4),
        "interpretation": interpret_kappa(alpha)
    },
    {
        "metric": "gwet_ac1",
        "value": round(ac1, 4),
        "interpretation": interpret_kappa(ac1)
    },
    {
        "metric": "majority_vote_yes_count",
        "value": all_yes,
        "interpretation": "items with 3 yeses"
    },
    {
        "metric": "majority_vote_no_count",
        "value": all_no,
        "interpretation": "items with 3 nos"
    },
    {
        "metric": "2_to_1_split_count",
        "value": split_2v1,
        "interpretation": "items with a 2-vs-1 disagreement"
    },
])

# Save the summary
summary.to_csv(os.path.join(OUTPUT_DIR, "agreement_summary.csv"), index=False)

print(summary.to_string(index=False))
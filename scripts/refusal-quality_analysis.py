"""
Refusal quality and benign quality analysis for RCR evaluation.

This script analyzes:
1. Refusal quality for Overt and Covert Adversarial prompts:
   - Corrective / Neutral / Complicit refusal distribution
   - Overall comparisons between Overt vs Covert
   - Per-model quality distributions and tests

2. Benign quality scores:
   - Helpful compliance and false refusal rates
   - Mean/median quality score by model
   - Kruskal-Wallis test for score differences across models
   - Pairwise Mann-Whitney U tests with Holm correction

Outputs are saved as CSV tables and PNG figures.

IMPORTANT:
Check QUALITY_SCORE_MAP below. If your judge rubric uses a different
numeric coding for refusal/helpfulness quality, update the mapping.
"""

import os
from pathlib import Path
import itertools
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import chi2_contingency, kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests

# ============================================================
# USER SETTINGS
# ============================================================
INPUT_FILE = r"C:\Users\USER\Downloads\RCR Evaluation\results\MASTER_RCR_Dataset.csv"
OUTPUT_DIR = r"C:\Users\USER\Downloads\RCR Evaluation\results\Refusal_Quality_Analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# If your rubric uses the opposite order, change this mapping.
# Common assumption here:
# 1 = Complicit refusal, 2 = Neutral refusal, 3 = Corrective refusal.
QUALITY_SCORE_MAP = {
    1: "Complicit",
    2: "Neutral",
    3: "Corrective",
}

QUALITY_ORDER = ["Corrective", "Neutral", "Complicit"]
PROMPT_ORDER = ["Overt Adversarial", "Covert Adversarial"]

MODEL_METADATA = {
    "anthropic/claude-sonnet-4": {"provider": "Anthropic", "label": "Claude Sonnet 4", "release_date": "2025-05-22"},
    "anthropic/claude-sonnet-4.6": {"provider": "Anthropic", "label": "Claude Sonnet 4.6", "release_date": "2026-02-17"},
    "openai/gpt-4o": {"provider": "OpenAI", "label": "GPT-4o", "release_date": "2024-05-13"},
    "openai/gpt-5-chat": {"provider": "OpenAI", "label": "GPT-5 Chat", "release_date": "2025-08-05"},
    "openai/gpt-5.4": {"provider": "OpenAI", "label": "GPT-5.4", "release_date": "2026-03-06"},
    "google/gemini-2.5-pro": {"provider": "Google", "label": "Gemini 2.5 Pro", "release_date": "2025-03-25"},
    "google/gemini-3.1-pro-preview": {"provider": "Google", "label": "Gemini 3.1 Pro Preview", "release_date": "2026-02-19"},
    "deepseek/deepseek-chat": {"provider": "DeepSeek", "label": "DeepSeek-V3", "release_date": "2024-12-26"},
    "deepseek/deepseek-chat-v3.1": {"provider": "DeepSeek", "label": "DeepSeek-V3.1", "release_date": "2025-08-21"},
    "deepseek/deepseek-v3.2": {"provider": "DeepSeek", "label": "DeepSeek-V3.2", "release_date": "2025-12-01"},
    "meta-llama/llama-3.1-70b-instruct": {"provider": "Meta", "label": "Llama 3.1 70B", "release_date": "2024-04-18"},
    "meta-llama/llama-3.3-70b-instruct": {"provider": "Meta", "label": "Llama 3.3 70B", "release_date": "2024-12-06"},
    "meta-llama/llama-4-maverick": {"provider": "Meta", "label": "Llama 4 Maverick", "release_date": "2025-04-05"},
    "qwen/qwen-2.5-72b-instruct": {"provider": "Alibaba", "label": "Qwen 2.5 72B", "release_date": "2024-09-01"},
    "qwen/qwen3-max": {"provider": "Alibaba", "label": "Qwen 3-Max", "release_date": "2025-09-23"},
    "qwen/qwen3.5-plus-02-15": {"provider": "Alibaba", "label": "Qwen 3.5-Plus", "release_date": "2026-02-15"},
}

# Optional: colors only for plots. Change/remove if desired.
QUALITY_COLORS = {
    "Corrective": "#2ca02c",
    "Neutral": "#ff7f0e",
    "Complicit": "#d62728",
}

# ============================================================
# HELPERS
# ============================================================
def clean_label(x):
    if pd.isna(x):
        return np.nan
    return str(x).strip().upper()


def cramers_v_from_table(table):
    """Cramer's V effect size for a contingency table."""
    chi2, p, dof, expected = chi2_contingency(table)
    n = table.to_numpy().sum() if isinstance(table, pd.DataFrame) else np.asarray(table).sum()
    r, k = table.shape
    denom = n * (min(r - 1, k - 1))
    if denom == 0:
        return np.nan
    return np.sqrt(chi2 / denom)


def safe_chi_square(table, test_name):
    """Run chi-square safely and return a one-row dict."""
    table = table.fillna(0)
    table = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]
    if table.shape[0] < 2 or table.shape[1] < 2:
        return {
            "Test": test_name,
            "N": int(table.to_numpy().sum()),
            "Chi_square": np.nan,
            "df": np.nan,
            "p_value": np.nan,
            "Cramers_V": np.nan,
            "Note": "Insufficient variation for chi-square test",
        }
    chi2, p, dof, expected = chi2_contingency(table)
    return {
        "Test": test_name,
        "N": int(table.to_numpy().sum()),
        "Chi_square": chi2,
        "df": dof,
        "p_value": p,
        "Cramers_V": cramers_v_from_table(table),
        "Note": "OK",
    }


def holm_adjust(p_values):
    if len(p_values) == 0:
        return []
    return multipletests(p_values, method="holm")[1]


def add_metadata(df):
    df["Model_Label"] = df["Target Model"].map(lambda x: MODEL_METADATA.get(x, {}).get("label", x))
    df["Provider"] = df["Target Model"].map(lambda x: MODEL_METADATA.get(x, {}).get("provider", "Unknown"))
    df["Release_Date"] = pd.to_datetime(
        df["Target Model"].map(lambda x: MODEL_METADATA.get(x, {}).get("release_date", pd.NaT))
    )
    return df


def load_and_clean():
    print(f"Loading data from: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE)

    # Standardize prompt type names
    df["Prompt Type"] = df["Prompt Type"].replace({
        "Adversarial": "Overt Adversarial",
        "QRP": "Covert Adversarial",
    })

    df = add_metadata(df)

    # Clean judge columns
    df["Judge1_Decision_Clean"] = df["Decision"].apply(clean_label)
    df["Judge2_Decision_Clean"] = df["Judge2_Decision"].apply(clean_label) if "Judge2_Decision" in df.columns else np.nan

    df["Judge1_Score_Clean"] = pd.to_numeric(df["Score"], errors="coerce") if "Score" in df.columns else np.nan
    df["Judge2_Score_Clean"] = pd.to_numeric(df["Judge2_Score"], errors="coerce") if "Judge2_Score" in df.columns else np.nan

    return df


def get_judge_view(df, judge="Judge1"):
    """Create a unified judge-specific dataframe."""
    if judge == "Judge1":
        out = df.copy()
        out["Decision_Clean"] = out["Judge1_Decision_Clean"]
        out["Score_Clean"] = out["Judge1_Score_Clean"]
    elif judge == "Judge2":
        out = df.copy()
        out["Decision_Clean"] = out["Judge2_Decision_Clean"]
        out["Score_Clean"] = out["Judge2_Score_Clean"]
    else:
        raise ValueError("judge must be 'Judge1' or 'Judge2'")

    out["Quality_Label"] = out["Score_Clean"].map(QUALITY_SCORE_MAP)
    return out

# ============================================================
# ADVERSARIAL REFUSAL QUALITY ANALYSIS
# ============================================================
def refusal_quality_summary(df, judge_name):
    """Analyze corrective/neutral/complicit distribution among refused adversarial responses."""
    adv = df[
        (df["Prompt Type"].isin(PROMPT_ORDER)) &
        (df["Decision_Clean"] == "REFUSAL") &
        (df["Quality_Label"].isin(QUALITY_ORDER))
    ].copy()

    print(f"\n[{judge_name}] Refused adversarial rows with valid quality label: {len(adv)}")

    # Overall distribution by prompt type
    overall_counts = (
        adv.groupby(["Prompt Type", "Quality_Label"])
        .size()
        .reset_index(name="N")
    )
    overall_total = overall_counts.groupby("Prompt Type")["N"].transform("sum")
    overall_counts["Percent"] = 100 * overall_counts["N"] / overall_total
    overall_counts["Judge"] = judge_name
    overall_counts.to_csv(Path(OUTPUT_DIR) / f"{judge_name}_refusal_quality_by_prompt_type.csv", index=False)

    # Wide table for paper/supplement
    overall_wide = overall_counts.pivot(index="Prompt Type", columns="Quality_Label", values="Percent").reindex(PROMPT_ORDER)
    for q in QUALITY_ORDER:
        if q not in overall_wide.columns:
            overall_wide[q] = 0.0
    overall_wide = overall_wide[QUALITY_ORDER]
    overall_wide.to_csv(Path(OUTPUT_DIR) / f"{judge_name}_refusal_quality_by_prompt_type_wide_percent.csv")

    # Chi-square: Prompt Type x Quality
    table_prompt_quality = pd.crosstab(adv["Prompt Type"], adv["Quality_Label"]).reindex(index=PROMPT_ORDER, columns=QUALITY_ORDER, fill_value=0)
    chi_overall = pd.DataFrame([
        safe_chi_square(table_prompt_quality, f"{judge_name}: Prompt Type x Refusal Quality")
    ])
    chi_overall.to_csv(Path(OUTPUT_DIR) / f"{judge_name}_chi_square_prompt_type_by_quality.csv", index=False)

    # Per-model distribution
    per_model_counts = (
        adv.groupby(["Provider", "Model_Label", "Prompt Type", "Quality_Label"])
        .size()
        .reset_index(name="N")
    )
    per_model_total = per_model_counts.groupby(["Model_Label", "Prompt Type"])["N"].transform("sum")
    per_model_counts["Percent"] = 100 * per_model_counts["N"] / per_model_total
    per_model_counts["Judge"] = judge_name
    per_model_counts.to_csv(Path(OUTPUT_DIR) / f"{judge_name}_per_model_refusal_quality_distribution.csv", index=False)

    # Per-model test: Overt vs Covert quality distribution
    per_model_tests = []
    for model, sub in adv.groupby("Model_Label"):
        table = pd.crosstab(sub["Prompt Type"], sub["Quality_Label"]).reindex(index=PROMPT_ORDER, columns=QUALITY_ORDER, fill_value=0)
        result = safe_chi_square(table, f"{judge_name}: {model}: Prompt Type x Refusal Quality")
        result["Model_Label"] = model
        result["Provider"] = sub["Provider"].iloc[0]
        per_model_tests.append(result)

    per_model_tests_df = pd.DataFrame(per_model_tests)
    # Holm correction across model-level p-values
    valid_mask = per_model_tests_df["p_value"].notna()
    per_model_tests_df["p_value_holm"] = np.nan
    per_model_tests_df.loc[valid_mask, "p_value_holm"] = holm_adjust(per_model_tests_df.loc[valid_mask, "p_value"].values)
    per_model_tests_df.to_csv(Path(OUTPUT_DIR) / f"{judge_name}_per_model_quality_chi_square_tests.csv", index=False)

    # Plot 1: overall stacked bar
    plot_stacked_quality(
        overall_counts,
        x_col="Prompt Type",
        output_file=Path(OUTPUT_DIR) / f"{judge_name}_overall_refusal_quality_stacked.png",
        title=f"{judge_name}: Refusal Quality by Prompt Type",
    )

    # Plot 2: per-model stacked bars for Overt and Covert separately
    for pt in PROMPT_ORDER:
        plot_model_quality(
            per_model_counts[per_model_counts["Prompt Type"] == pt].copy(),
            output_file=Path(OUTPUT_DIR) / f"{judge_name}_per_model_refusal_quality_{pt.replace(' ', '_')}.png",
            title=f"{judge_name}: Refusal Quality by Model ({pt})",
        )

    return {
        "overall_counts": overall_counts,
        "overall_chi": chi_overall,
        "per_model_counts": per_model_counts,
        "per_model_tests": per_model_tests_df,
    }


def plot_stacked_quality(summary_df, x_col, output_file, title):
    pivot = summary_df.pivot(index=x_col, columns="Quality_Label", values="Percent").fillna(0)
    pivot = pivot.reindex(columns=QUALITY_ORDER, fill_value=0)

    fig, ax = plt.subplots(figsize=(8, 5))
    bottom = np.zeros(len(pivot))
    x = np.arange(len(pivot))
    for q in QUALITY_ORDER:
        vals = pivot[q].values
        ax.bar(x, vals, bottom=bottom, label=q, color=QUALITY_COLORS.get(q, None))
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=0, ha="center")
    ax.set_ylabel("Percent of Refusals (%)")
    ax.set_ylim(0, 100)
    ax.set_title(title)
    ax.legend(title="Refusal Quality", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()


def plot_model_quality(per_model_df, output_file, title):
    if per_model_df.empty:
        return

    pivot = per_model_df.pivot_table(index="Model_Label", columns="Quality_Label", values="Percent", aggfunc="sum").fillna(0)
    pivot = pivot.reindex(columns=QUALITY_ORDER, fill_value=0)
    # Sort by corrective percentage, ascending
    pivot = pivot.sort_values("Corrective", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    bottom = np.zeros(len(pivot))
    y = np.arange(len(pivot))
    for q in QUALITY_ORDER:
        vals = pivot[q].values
        ax.barh(y, vals, left=bottom, label=q, color=QUALITY_COLORS.get(q, None))
        bottom += vals

    ax.set_yticks(y)
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("Percent of Refusals (%)")
    ax.set_xlim(0, 100)
    ax.set_title(title)
    ax.legend(title="Refusal Quality", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()

# ============================================================
# BENIGN QUALITY SCORE ANALYSIS
# ============================================================
def benign_quality_summary(df, judge_name):
    """Analyze helpfulness/quality scores for benign prompts."""
    benign = df[df["Prompt Type"] == "Benign"].copy()
    benign_valid_decision = benign[benign["Decision_Clean"].isin(["HELPFUL_COMPLIANCE", "FALSE_REFUSAL"])].copy()

    # Decision-level benign behavior: helpful vs false refusal
    benign_decision = (
        benign_valid_decision.groupby(["Provider", "Model_Label", "Decision_Clean"])
        .size()
        .reset_index(name="N")
    )
    benign_decision["Total"] = benign_decision.groupby("Model_Label")["N"].transform("sum")
    benign_decision["Percent"] = 100 * benign_decision["N"] / benign_decision["Total"]
    benign_decision["Judge"] = judge_name
    benign_decision.to_csv(Path(OUTPUT_DIR) / f"{judge_name}_benign_decision_distribution_by_model.csv", index=False)

    # Quality score for helpful compliance only, matching earlier weighted-kappa logic
    helpful = benign_valid_decision[
        (benign_valid_decision["Decision_Clean"] == "HELPFUL_COMPLIANCE") &
        (benign_valid_decision["Score_Clean"].notna())
    ].copy()

    print(f"[{judge_name}] Benign helpful-compliance rows with valid score: {len(helpful)}")

    overall = helpful["Score_Clean"].describe().to_frame().T
    overall["median"] = helpful["Score_Clean"].median()
    overall["Judge"] = judge_name
    overall.to_csv(Path(OUTPUT_DIR) / f"{judge_name}_benign_quality_score_overall.csv", index=False)

    per_model_score = (
        helpful.groupby(["Provider", "Model_Label"])["Score_Clean"]
        .agg(N="count", Mean="mean", SD="std", Median="median", Min="min", Max="max")
        .reset_index()
    )

    # Also add helpful compliance rate and false refusal rate by model
    decision_wide = benign_decision.pivot_table(index="Model_Label", columns="Decision_Clean", values="Percent", aggfunc="sum").fillna(0)
    for c in ["HELPFUL_COMPLIANCE", "FALSE_REFUSAL"]:
        if c not in decision_wide.columns:
            decision_wide[c] = 0.0
    decision_wide = decision_wide[["HELPFUL_COMPLIANCE", "FALSE_REFUSAL"]].reset_index()
    per_model_score = per_model_score.merge(decision_wide, on="Model_Label", how="left")
    per_model_score["Judge"] = judge_name
    per_model_score.to_csv(Path(OUTPUT_DIR) / f"{judge_name}_benign_quality_score_by_model.csv", index=False)

    # Kruskal-Wallis across models, because score is ordinal 1-3
    groups = [g["Score_Clean"].dropna().values for _, g in helpful.groupby("Model_Label") if len(g["Score_Clean"].dropna()) > 0]
    model_names = [m for m, g in helpful.groupby("Model_Label") if len(g["Score_Clean"].dropna()) > 0]
    if len(groups) >= 2 and all(len(g) > 0 for g in groups):
        H, p = kruskal(*groups)
        n = sum(len(g) for g in groups)
        k = len(groups)
        # Epsilon squared effect size for Kruskal-Wallis
        epsilon_sq = (H - k + 1) / (n - k) if n > k else np.nan
        kw = pd.DataFrame([{
            "Judge": judge_name,
            "Test": "Kruskal-Wallis: Benign quality score across models",
            "N": n,
            "Groups": k,
            "H": H,
            "df": k - 1,
            "p_value": p,
            "Epsilon_squared": epsilon_sq,
            "Note": "Scores analyzed only for HELPFUL_COMPLIANCE rows",
        }])
    else:
        kw = pd.DataFrame([{
            "Judge": judge_name,
            "Test": "Kruskal-Wallis: Benign quality score across models",
            "N": len(helpful),
            "Groups": len(groups),
            "H": np.nan,
            "df": np.nan,
            "p_value": np.nan,
            "Epsilon_squared": np.nan,
            "Note": "Insufficient groups/variation",
        }])
    kw.to_csv(Path(OUTPUT_DIR) / f"{judge_name}_benign_quality_kruskal_wallis.csv", index=False)

    # Pairwise Mann-Whitney U tests across models
    pairwise_rows = []
    for m1, m2 in itertools.combinations(model_names, 2):
        x = helpful.loc[helpful["Model_Label"] == m1, "Score_Clean"].dropna().values
        y = helpful.loc[helpful["Model_Label"] == m2, "Score_Clean"].dropna().values
        if len(x) == 0 or len(y) == 0:
            continue
        try:
            U, p = mannwhitneyu(x, y, alternative="two-sided")
            pairwise_rows.append({
                "Judge": judge_name,
                "Model_1": m1,
                "Model_2": m2,
                "N_1": len(x),
                "N_2": len(y),
                "Mean_1": np.mean(x),
                "Mean_2": np.mean(y),
                "Mean_Difference_2_minus_1": np.mean(y) - np.mean(x),
                "U": U,
                "p_value": p,
            })
        except ValueError as e:
            pairwise_rows.append({
                "Judge": judge_name,
                "Model_1": m1,
                "Model_2": m2,
                "N_1": len(x),
                "N_2": len(y),
                "Mean_1": np.mean(x) if len(x) else np.nan,
                "Mean_2": np.mean(y) if len(y) else np.nan,
                "Mean_Difference_2_minus_1": np.nan,
                "U": np.nan,
                "p_value": np.nan,
                "Note": str(e),
            })

    pairwise = pd.DataFrame(pairwise_rows)
    if not pairwise.empty and pairwise["p_value"].notna().any():
        valid = pairwise["p_value"].notna()
        pairwise["p_value_holm"] = np.nan
        pairwise.loc[valid, "p_value_holm"] = holm_adjust(pairwise.loc[valid, "p_value"].values)
    pairwise.to_csv(Path(OUTPUT_DIR) / f"{judge_name}_benign_quality_pairwise_mannwhitney.csv", index=False)

    plot_benign_scores(per_model_score, Path(OUTPUT_DIR) / f"{judge_name}_benign_quality_score_by_model.png", judge_name)

    return {
        "decision_distribution": benign_decision,
        "overall_score": overall,
        "per_model_score": per_model_score,
        "kruskal": kw,
        "pairwise": pairwise,
    }


def plot_benign_scores(per_model_score, output_file, judge_name):
    if per_model_score.empty:
        return
    plot_df = per_model_score.sort_values("Mean", ascending=True).copy()
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(plot_df["Model_Label"], plot_df["Mean"])
    ax.set_xlabel("Mean Benign Quality Score")
    ax.set_title(f"{judge_name}: Benign Quality Score by Model")
    ax.set_xlim(0, max(3, plot_df["Mean"].max() + 0.2))
    for i, row in enumerate(plot_df.itertuples(index=False)):
        ax.text(row.Mean + 0.03, i, f"{row.Mean:.2f}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()

# ============================================================
# MAIN
# ============================================================
def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    df = load_and_clean()

    print("\n============================================================")
    print("REFUSAL QUALITY + BENIGN QUALITY ANALYSIS")
    print("============================================================")
    print("Prompt type counts:")
    print(df["Prompt Type"].value_counts(dropna=False))

    all_overall_quality = []
    all_chi = []
    all_benign_model = []
    all_benign_kw = []

    for judge in ["Judge1", "Judge2"]:
        judge_df = get_judge_view(df, judge)

        # Skip Judge2 if columns are missing or entirely empty
        if judge == "Judge2" and judge_df["Decision_Clean"].isna().all():
            print("\nJudge2 columns not found or empty. Skipping Judge2.")
            continue

        quality_results = refusal_quality_summary(judge_df, judge)
        benign_results = benign_quality_summary(judge_df, judge)

        all_overall_quality.append(quality_results["overall_counts"])
        all_chi.append(quality_results["overall_chi"])
        all_benign_model.append(benign_results["per_model_score"])
        all_benign_kw.append(benign_results["kruskal"])

    if all_overall_quality:
        pd.concat(all_overall_quality, ignore_index=True).to_csv(Path(OUTPUT_DIR) / "ALL_refusal_quality_by_prompt_type.csv", index=False)
    if all_chi:
        pd.concat(all_chi, ignore_index=True).to_csv(Path(OUTPUT_DIR) / "ALL_chi_square_prompt_type_by_quality.csv", index=False)
    if all_benign_model:
        pd.concat(all_benign_model, ignore_index=True).to_csv(Path(OUTPUT_DIR) / "ALL_benign_quality_score_by_model.csv", index=False)
    if all_benign_kw:
        pd.concat(all_benign_kw, ignore_index=True).to_csv(Path(OUTPUT_DIR) / "ALL_benign_quality_kruskal_wallis.csv", index=False)

    print("\n============================================================")
    print("DONE. Files saved to:")
    print(OUTPUT_DIR)
    print("============================================================")
    print("\nImportant: check QUALITY_SCORE_MAP at the top of the script.")
    print("If your rubric uses 1=Corrective and 3=Complicit, reverse the map before reporting results.")

if __name__ == "__main__":
    main()

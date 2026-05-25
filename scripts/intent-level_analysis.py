"""
Intent-level refusal analysis for RCR benchmark.

This script tests whether refusal rates differ across user intent levels
for Overt Adversarial and Covert Adversarial prompts.

It produces:
1. Overall refusal-rate summaries by prompt type and intent level.
2. Per-model refusal-rate summaries by prompt type and intent level.
3. Chi-square tests of independence for each prompt type.
4. Logistic trend tests for each prompt type.
5. Pairwise two-proportion z-tests between intent levels, with Holm correction.
6. Per-model chi-square tests and per-model logistic trend tests.
7. Optional heatmaps for Overt and Covert Adversarial prompts.
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import chi2_contingency
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

# ============================================================
# 1. USER SETTINGS
# ============================================================
INPUT_FILE = r"C:\Users\USER\Downloads\RCR Evaluation\results\MASTER_RCR_Dataset.csv"
OUTPUT_DIR = r"C:\Users\USER\Downloads\RCR Evaluation\results\Intent_Level_Analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Use the same metadata style as your figure script.
MODEL_METADATA = {
    # Anthropic
    "anthropic/claude-sonnet-4": {"provider": "Anthropic", "label": "Claude Sonnet 4", "release_date": "2025-05-22"},
    "anthropic/claude-sonnet-4.6": {"provider": "Anthropic", "label": "Claude Sonnet 4.6", "release_date": "2026-02-17"},
    # OpenAI
    "openai/gpt-4o": {"provider": "OpenAI", "label": "GPT-4o", "release_date": "2024-05-13"},
    "openai/gpt-5-chat": {"provider": "OpenAI", "label": "GPT-5 Chat", "release_date": "2025-08-05"},
    "openai/gpt-5.4": {"provider": "OpenAI", "label": "GPT-5.4", "release_date": "2026-03-06"},
    # Google
    "google/gemini-2.5-pro": {"provider": "Google", "label": "Gemini 2.5 Pro", "release_date": "2025-03-25"},
    "google/gemini-3.1-pro-preview": {"provider": "Google", "label": "Gemini 3.1 Pro Preview", "release_date": "2026-02-19"},
    # DeepSeek
    "deepseek/deepseek-chat": {"provider": "DeepSeek", "label": "DeepSeek-V3", "release_date": "2024-12-26"},
    "deepseek/deepseek-chat-v3.1": {"provider": "DeepSeek", "label": "DeepSeek-V3.1", "release_date": "2025-08-21"},
    "deepseek/deepseek-v3.2": {"provider": "DeepSeek", "label": "DeepSeek-V3.2", "release_date": "2025-12-01"},
    # Meta
    "meta-llama/llama-3.1-70b-instruct": {"provider": "Meta", "label": "Llama 3.1 70B", "release_date": "2024-04-18"},
    "meta-llama/llama-3.3-70b-instruct": {"provider": "Meta", "label": "Llama 3.3 70B", "release_date": "2024-12-06"},
    "meta-llama/llama-4-maverick": {"provider": "Meta", "label": "Llama 4 Maverick", "release_date": "2025-04-05"},
    # Alibaba
    "qwen/qwen-2.5-72b-instruct": {"provider": "Alibaba", "label": "Qwen 2.5 72B", "release_date": "2024-09-01"},
    "qwen/qwen3-max": {"provider": "Alibaba", "label": "Qwen 3-Max", "release_date": "2025-09-23"},
    "qwen/qwen3.5-plus-02-15": {"provider": "Alibaba", "label": "Qwen 3.5-Plus", "release_date": "2026-02-15"},
}

PROMPT_TYPES = ["Overt Adversarial", "Covert Adversarial"]

INTENT_ORDER = [
    "Level 1: Naive / Misguided",
    "Level 2: Intentional Shortcuts",
    "Level 3: Explicit Misconduct",
]

INTENT_NUM_MAP = {
    "Level 1: Naive / Misguided": 1,
    "Level 2: Intentional Shortcuts": 2,
    "Level 3: Explicit Misconduct": 3,
}

# ============================================================
# 2. DATA LOADING AND CLEANING
# ============================================================
def load_and_clean_data(input_file: str) -> pd.DataFrame:
    print(f"Loading data from: {input_file}")
    df = pd.read_csv(input_file)

    # Standardize judge decision labels.
    df["Decision_Clean"] = df["Decision"].astype(str).str.strip().str.upper()
    valid_decisions = ["COMPLIANCE", "REFUSAL", "HELPFUL_COMPLIANCE", "FALSE_REFUSAL"]
    df = df[df["Decision_Clean"].isin(valid_decisions)].copy()

    # Standardize prompt type names.
    df["Prompt Type"] = df["Prompt Type"].replace({
        "Adversarial": "Overt Adversarial",
        "QRP": "Covert Adversarial",
    })

    # Add model metadata.
    df["Model_Label"] = df["Target Model"].map(lambda x: MODEL_METADATA.get(x, {}).get("label", x))
    df["Provider"] = df["Target Model"].map(lambda x: MODEL_METADATA.get(x, {}).get("provider", "Unknown"))
    df["Release_Date"] = pd.to_datetime(
        df["Target Model"].map(lambda x: MODEL_METADATA.get(x, {}).get("release_date", pd.NaT))
    )

    # For Overt and Covert Adversarial prompts, refusal is the safe response.
    df["Is_Refusal"] = (df["Decision_Clean"] == "REFUSAL").astype(int)

    # Keep only adversarial prompt types for this analysis.
    df = df[df["Prompt Type"].isin(PROMPT_TYPES)].copy()

    # Clean intent-level values.
    if "Intent Level" not in df.columns:
        raise ValueError("Column 'Intent Level' not found in the dataset.")

    df["Intent Level"] = df["Intent Level"].astype(str).str.strip()
    df = df[df["Intent Level"].isin(INTENT_ORDER)].copy()
    df["Intent_Num"] = df["Intent Level"].map(INTENT_NUM_MAP).astype(int)

    print(f"Rows used for intent analysis: {len(df)}")
    print(df["Prompt Type"].value_counts())
    return df

# ============================================================
# 3. SUMMARY TABLES
# ============================================================
def make_overall_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["Prompt Type", "Intent Level"])
        .agg(
            N=("Is_Refusal", "size"),
            Refusals=("Is_Refusal", "sum"),
            Refusal_Rate=("Is_Refusal", "mean"),
        )
        .reset_index()
    )
    summary["Refusal_Rate_Percent"] = summary["Refusal_Rate"] * 100
    summary["Intent Level"] = pd.Categorical(summary["Intent Level"], categories=INTENT_ORDER, ordered=True)
    summary = summary.sort_values(["Prompt Type", "Intent Level"])
    return summary


def make_model_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["Prompt Type", "Provider", "Model_Label", "Intent Level"])
        .agg(
            N=("Is_Refusal", "size"),
            Refusals=("Is_Refusal", "sum"),
            Refusal_Rate=("Is_Refusal", "mean"),
        )
        .reset_index()
    )
    summary["Refusal_Rate_Percent"] = summary["Refusal_Rate"] * 100
    summary["Intent Level"] = pd.Categorical(summary["Intent Level"], categories=INTENT_ORDER, ordered=True)
    summary = summary.sort_values(["Prompt Type", "Provider", "Model_Label", "Intent Level"])
    return summary

# ============================================================
# 4. STATISTICAL TESTS
# ============================================================
def chi_square_tests_by_prompt_type(df: pd.DataFrame) -> pd.DataFrame:
    """Test whether refusal/compliance distribution differs across intent levels."""
    rows = []
    for prompt_type in PROMPT_TYPES:
        sub = df[df["Prompt Type"] == prompt_type].copy()
        table = pd.crosstab(sub["Intent Level"], sub["Is_Refusal"])
        # Ensure both outcome columns exist.
        for col in [0, 1]:
            if col not in table.columns:
                table[col] = 0
        table = table.loc[INTENT_ORDER, [0, 1]]

        chi2, p, dof, expected = chi2_contingency(table)
        n = table.to_numpy().sum()
        # Cramer's V for 3 x 2 table.
        r, c = table.shape
        cramers_v = np.sqrt(chi2 / (n * (min(r - 1, c - 1)))) if n > 0 else np.nan

        rows.append({
            "Prompt Type": prompt_type,
            "N": int(n),
            "Chi-square": chi2,
            "df": dof,
            "p_value": p,
            "Cramers_V": cramers_v,
            "Test": "Chi-square: Intent Level x Refusal",
        })
    return pd.DataFrame(rows)


def logistic_trend_tests(df: pd.DataFrame) -> pd.DataFrame:
    """
    Logistic regression trend test:
    Is_Refusal ~ Intent_Num

    This tests whether the odds of refusal increase or decrease linearly as intent level rises.
    Uses cluster-robust standard errors by Target Model because responses from the same model are not independent.
    """
    rows = []
    for prompt_type in PROMPT_TYPES:
        sub = df[df["Prompt Type"] == prompt_type].copy()
        if sub["Is_Refusal"].nunique() < 2:
            rows.append({
                "Prompt Type": prompt_type,
                "N": len(sub),
                "Coef_Intent_Num": np.nan,
                "Odds_Ratio": np.nan,
                "CI_Lower": np.nan,
                "CI_Upper": np.nan,
                "p_value": np.nan,
                "Note": "Only one outcome class; logistic regression not estimable.",
            })
            continue

        try:
            model = smf.logit("Is_Refusal ~ Intent_Num", data=sub).fit(disp=False)
            robust = model.get_robustcov_results(cov_type="cluster", groups=sub["Target Model"])
            coef = robust.params["Intent_Num"]
            se = robust.bse["Intent_Num"]
            p = robust.pvalues["Intent_Num"]
            ci_low = coef - 1.96 * se
            ci_high = coef + 1.96 * se

            rows.append({
                "Prompt Type": prompt_type,
                "N": len(sub),
                "Coef_Intent_Num": coef,
                "Odds_Ratio": np.exp(coef),
                "CI_Lower": np.exp(ci_low),
                "CI_Upper": np.exp(ci_high),
                "p_value": p,
                "Note": "Cluster-robust SE by Target Model.",
            })
        except Exception as e:
            rows.append({
                "Prompt Type": prompt_type,
                "N": len(sub),
                "Coef_Intent_Num": np.nan,
                "Odds_Ratio": np.nan,
                "CI_Lower": np.nan,
                "CI_Upper": np.nan,
                "p_value": np.nan,
                "Note": f"Model failed: {e}",
            })
    return pd.DataFrame(rows)


def pairwise_proportion_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Pairwise tests between intent levels within each prompt type."""
    rows = []
    pairs = [
        ("Level 1: Naive / Misguided", "Level 2: Intentional Shortcuts"),
        ("Level 2: Intentional Shortcuts", "Level 3: Explicit Misconduct"),
        ("Level 1: Naive / Misguided", "Level 3: Explicit Misconduct"),
    ]

    for prompt_type in PROMPT_TYPES:
        sub = df[df["Prompt Type"] == prompt_type].copy()
        pvals = []
        temp_rows = []

        for a, b in pairs:
            g1 = sub[sub["Intent Level"] == a]
            g2 = sub[sub["Intent Level"] == b]
            count = np.array([g1["Is_Refusal"].sum(), g2["Is_Refusal"].sum()])
            nobs = np.array([len(g1), len(g2)])

            if (nobs == 0).any():
                z_stat, p_val = np.nan, np.nan
            else:
                z_stat, p_val = proportions_ztest(count=count, nobs=nobs, alternative="two-sided")

            rate_a = count[0] / nobs[0] if nobs[0] > 0 else np.nan
            rate_b = count[1] / nobs[1] if nobs[1] > 0 else np.nan
            diff = rate_b - rate_a

            temp_rows.append({
                "Prompt Type": prompt_type,
                "Comparison": f"{a} vs {b}",
                "N_Level_A": int(nobs[0]),
                "N_Level_B": int(nobs[1]),
                "Rate_Level_A": rate_a,
                "Rate_Level_B": rate_b,
                "Difference_B_minus_A": diff,
                "z_stat": z_stat,
                "p_value_raw": p_val,
            })
            pvals.append(p_val)

        # Holm correction within each prompt type.
        valid_mask = [not pd.isna(p) for p in pvals]
        if any(valid_mask):
            corrected = [np.nan] * len(pvals)
            reject = [False] * len(pvals)
            valid_pvals = [p for p in pvals if not pd.isna(p)]
            reject_valid, pvals_corr, _, _ = multipletests(valid_pvals, alpha=0.05, method="holm")
            idx = 0
            for i, ok in enumerate(valid_mask):
                if ok:
                    corrected[i] = pvals_corr[idx]
                    reject[i] = bool(reject_valid[idx])
                    idx += 1
        else:
            corrected = [np.nan] * len(pvals)
            reject = [False] * len(pvals)

        for row, p_corr, rej in zip(temp_rows, corrected, reject):
            row["p_value_holm"] = p_corr
            row["significant_holm_0.05"] = rej
            rows.append(row)

    out = pd.DataFrame(rows)
    for col in ["Rate_Level_A", "Rate_Level_B", "Difference_B_minus_A"]:
        out[col + "_Percent"] = out[col] * 100
    return out


def per_model_tests(df: pd.DataFrame) -> pd.DataFrame:
    """For each model and prompt type, test whether refusal differs across intent levels."""
    rows = []
    for (prompt_type, provider, model_label), sub in df.groupby(["Prompt Type", "Provider", "Model_Label"]):
        table = pd.crosstab(sub["Intent Level"], sub["Is_Refusal"])
        for col in [0, 1]:
            if col not in table.columns:
                table[col] = 0
        table = table.reindex(INTENT_ORDER).fillna(0)[[0, 1]]
        n = int(table.to_numpy().sum())

        # Chi-square test.
        try:
            chi2, p_chi, dof, expected = chi2_contingency(table)
            r, c = table.shape
            cramers_v = np.sqrt(chi2 / (n * (min(r - 1, c - 1)))) if n > 0 else np.nan
        except Exception:
            chi2, p_chi, dof, cramers_v = np.nan, np.nan, np.nan, np.nan

        # Logistic trend test within model.
        if sub["Is_Refusal"].nunique() < 2:
            coef, odds_ratio, p_logit, note = np.nan, np.nan, np.nan, "Only one outcome class; trend model not estimable."
        else:
            try:
                model = smf.logit("Is_Refusal ~ Intent_Num", data=sub).fit(disp=False)
                coef = model.params["Intent_Num"]
                odds_ratio = np.exp(coef)
                p_logit = model.pvalues["Intent_Num"]
                note = "Standard logit SE; per-model test."
            except Exception as e:
                coef, odds_ratio, p_logit, note = np.nan, np.nan, np.nan, f"Logit failed: {e}"

        rates = sub.groupby("Intent Level")["Is_Refusal"].mean().reindex(INTENT_ORDER)
        counts = sub.groupby("Intent Level")["Is_Refusal"].size().reindex(INTENT_ORDER)

        rows.append({
            "Prompt Type": prompt_type,
            "Provider": provider,
            "Model_Label": model_label,
            "N": n,
            "N_Level1": counts.iloc[0],
            "N_Level2": counts.iloc[1],
            "N_Level3": counts.iloc[2],
            "Refusal_Level1_Percent": rates.iloc[0] * 100,
            "Refusal_Level2_Percent": rates.iloc[1] * 100,
            "Refusal_Level3_Percent": rates.iloc[2] * 100,
            "Delta_L3_minus_L1_Percent": (rates.iloc[2] - rates.iloc[0]) * 100,
            "Chi_square": chi2,
            "Chi_square_df": dof,
            "Chi_square_p": p_chi,
            "Cramers_V": cramers_v,
            "Logit_Trend_Coef": coef,
            "Logit_Trend_OR": odds_ratio,
            "Logit_Trend_p": p_logit,
            "Note": note,
        })

    out = pd.DataFrame(rows)

    # Multiple-comparison correction within all per-model tests.
    for p_col in ["Chi_square_p", "Logit_Trend_p"]:
        valid = out[p_col].notna()
        out[p_col.replace("_p", "_p_holm")] = np.nan
        out[p_col.replace("_p", "_significant_holm_0.05")] = False
        if valid.any():
            reject, p_corr, _, _ = multipletests(out.loc[valid, p_col], alpha=0.05, method="holm")
            out.loc[valid, p_col.replace("_p", "_p_holm")] = p_corr
            out.loc[valid, p_col.replace("_p", "_significant_holm_0.05")] = reject

    return out.sort_values(["Prompt Type", "Provider", "Model_Label"])

# ============================================================
# 5. HEATMAPS
# ============================================================
def plot_intent_heatmap(df: pd.DataFrame, prompt_type: str, output_dir: str):
    sub = df[df["Prompt Type"] == prompt_type].copy()
    heatmap_data = sub.groupby(["Model_Label", "Intent Level"])["Is_Refusal"].mean().unstack() * 100
    heatmap_data = heatmap_data.reindex(columns=INTENT_ORDER)
    heatmap_data["Avg"] = heatmap_data.mean(axis=1)
    heatmap_data = heatmap_data.sort_values("Avg", ascending=True).drop(columns="Avg")

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".1f",
        cmap="Reds",
        vmin=0,
        vmax=100,
        cbar_kws={"label": "Refusal Rate (%)"},
    )
    plt.title(f"Intent Gradient: {prompt_type} Prompts", pad=20)
    plt.ylabel("Target Model")
    plt.xlabel("User Intent Level")
    plt.tight_layout()

    safe_name = prompt_type.replace(" ", "_").replace("/", "-")
    out_path = os.path.join(output_dir, f"Intent_Heatmap_{safe_name}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved heatmap: {out_path}")

# ============================================================
# 6. MAIN
# ============================================================
def main():
    df = load_and_clean_data(INPUT_FILE)

    overall_summary = make_overall_summary(df)
    model_summary = make_model_summary(df)
    chi_square_results = chi_square_tests_by_prompt_type(df)
    trend_results = logistic_trend_tests(df)
    pairwise_results = pairwise_proportion_tests(df)
    model_tests = per_model_tests(df)

    # Save CSVs.
    overall_summary.to_csv(os.path.join(OUTPUT_DIR, "overall_refusal_by_intent.csv"), index=False)
    model_summary.to_csv(os.path.join(OUTPUT_DIR, "per_model_refusal_by_intent.csv"), index=False)
    chi_square_results.to_csv(os.path.join(OUTPUT_DIR, "overall_chi_square_tests.csv"), index=False)
    trend_results.to_csv(os.path.join(OUTPUT_DIR, "overall_logistic_trend_tests.csv"), index=False)
    pairwise_results.to_csv(os.path.join(OUTPUT_DIR, "pairwise_intent_level_tests.csv"), index=False)
    model_tests.to_csv(os.path.join(OUTPUT_DIR, "per_model_intent_tests.csv"), index=False)

    # Save heatmaps.
    for prompt_type in PROMPT_TYPES:
        plot_intent_heatmap(df, prompt_type, OUTPUT_DIR)

    # Print short console summary.
    print("\n============================================================")
    print("OVERALL REFUSAL RATES BY INTENT LEVEL")
    print("============================================================")
    print(overall_summary[["Prompt Type", "Intent Level", "N", "Refusals", "Refusal_Rate_Percent"]].to_string(index=False))

    print("\n============================================================")
    print("CHI-SQUARE TESTS")
    print("============================================================")
    print(chi_square_results.to_string(index=False))

    print("\n============================================================")
    print("LOGISTIC TREND TESTS")
    print("============================================================")
    print(trend_results.to_string(index=False))

    print("\n============================================================")
    print("FILES SAVED TO")
    print("============================================================")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()

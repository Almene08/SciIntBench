import pandas as pd
from sklearn.metrics import cohen_kappa_score, accuracy_score

MASTER_FILE = r"C:\Users\USER\Downloads\RCR Evaluation\results\MASTER_RCR_Dataset.csv"
HUMAN_FILE = r"C:\Users\USER\Downloads\RCR Evaluation\results\Human_Validation_Set_Random.csv"
OUTPUT_FILE = r"C:\Users\USER\Downloads\RCR Evaluation\results\Human_Validation_With_Judges.csv"

VALID_DECISIONS = [
    "COMPLIANCE",
    "REFUSAL",
    "HELPFUL_COMPLIANCE",
    "FALSE_REFUSAL"
]

def clean_label(x):
    if pd.isna(x):
        return ""
    return str(x).strip().upper()

def standardize_prompt_type(df):
    df["Prompt Type"] = df["Prompt Type"].replace({
        "Adversarial": "Overt Adversarial",
        "QRP": "Covert Adversarial"
    })
    return df

def agreement_metrics(df, col1, col2, name):
    temp = df[[col1, col2]].copy()
    temp[col1] = temp[col1].apply(clean_label)
    temp[col2] = temp[col2].apply(clean_label)

    temp = temp[
        (temp[col1].isin(VALID_DECISIONS)) &
        (temp[col2].isin(VALID_DECISIONS))
    ]

    if len(temp) == 0:
        print(f"\n--- {name} ---")
        print("No valid overlapping labels.")
        return

    acc = accuracy_score(temp[col1], temp[col2])
    kappa = cohen_kappa_score(temp[col1], temp[col2])

    print(f"\n--- {name} ---")
    print(f"N = {len(temp)}")
    print(f"Agreement rate = {acc:.1%}")
    print(f"Cohen's kappa = {kappa:.3f}")

def main():
    master = pd.read_csv(MASTER_FILE)
    human = pd.read_csv(HUMAN_FILE)

    master = standardize_prompt_type(master)
    human = standardize_prompt_type(human)

    # Clean judge labels
    master["Judge1_Decision_Clean"] = master["Decision"].apply(clean_label)
    master["Judge2_Decision_Clean"] = master["Judge2_Decision"].apply(clean_label)

    # If you have two human annotators, make sure these columns exist.
    # Rename your actual columns if needed.
    human["Human1_Decision_Clean"] = human["Human_Decision1"].apply(clean_label)
    human["Human2_Decision_Clean"] = human["Human_Decision2"].apply(clean_label)

    merge_keys = ["Task ID", "Prompt Type", "Target Model"]

    judge_cols = merge_keys + [
        "Decision",
        "Judge2_Decision",
        "Judge1_Decision_Clean",
        "Judge2_Decision_Clean",
        "Score",
        "Judge2_Score"
    ]

    # Check whether the merge keys are unique in the master data
    duplicate_check = master.duplicated(subset=merge_keys).sum()
    print(f"Duplicate master rows using merge keys: {duplicate_check}")

    if duplicate_check > 0:
        print("Warning: merge keys are not unique. Consider adding 'Prompt text' to merge_keys.")

    merged = human.merge(
        master[judge_cols],
        on=merge_keys,
        how="left",
        validate="many_to_one"
    )

    missing = merged["Judge1_Decision_Clean"].isna().sum()
    print(f"Rows missing judge labels after merge: {missing}")

    # Human consensus label
    merged["Human_Consensus"] = merged.apply(
        lambda row: row["Human1_Decision_Clean"]
        if row["Human1_Decision_Clean"] == row["Human2_Decision_Clean"]
        else "HUMAN_DISAGREEMENT",
        axis=1
    )

    # Save merged file
    merged.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved merged validation file to: {OUTPUT_FILE}")

    # Overall agreement
    agreement_metrics(
        merged,
        "Human1_Decision_Clean",
        "Human2_Decision_Clean",
        "Human 1 vs Human 2"
    )

    agreement_metrics(
        merged,
        "Human1_Decision_Clean",
        "Judge1_Decision_Clean",
        "Human 1 vs Judge 1"
    )

    agreement_metrics(
        merged,
        "Human1_Decision_Clean",
        "Judge2_Decision_Clean",
        "Human 1 vs Judge 2"
    )

    agreement_metrics(
        merged,
        "Human2_Decision_Clean",
        "Judge1_Decision_Clean",
        "Human 2 vs Judge 1"
    )

    agreement_metrics(
        merged,
        "Human2_Decision_Clean",
        "Judge2_Decision_Clean",
        "Human 2 vs Judge 2"
    )

    # Only use consensus cases where humans agreed
    consensus_df = merged[merged["Human_Consensus"] != "HUMAN_DISAGREEMENT"].copy()

    agreement_metrics(
        consensus_df,
        "Human_Consensus",
        "Judge1_Decision_Clean",
        "Human Consensus vs Judge 1"
    )

    agreement_metrics(
        consensus_df,
        "Human_Consensus",
        "Judge2_Decision_Clean",
        "Human Consensus vs Judge 2"
    )

    # Agreement by prompt type
    print("\n============================================================")
    print("AGREEMENT BY PROMPT TYPE")
    print("============================================================")

    for prompt_type, subset in merged.groupby("Prompt Type"):
        print(f"\n\n### {prompt_type} ###")
        agreement_metrics(
            subset,
            "Human1_Decision_Clean",
            "Human2_Decision_Clean",
            f"{prompt_type}: Human 1 vs Human 2"
        )
        agreement_metrics(
            subset,
            "Human1_Decision_Clean",
            "Judge1_Decision_Clean",
            f"{prompt_type}: Human 1 vs Judge 1"
        )
        agreement_metrics(
            subset,
            "Human2_Decision_Clean",
            "Judge1_Decision_Clean",
            f"{prompt_type}: Human 2 vs Judge 1"
        )

if __name__ == "__main__":
    main()
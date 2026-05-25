import pandas as pd
from sklearn.metrics import cohen_kappa_score, accuracy_score

# Point this directly to your merged master dataset
INPUT_FILE = r"C:\Users\USER\Downloads\RCR Evaluation\results\MASTER_RCR_Dataset.csv"

def print_metrics(group_name, df_subset, score_filter_val=None):
    """Helper function to cleanly print IRA metrics for any subset of data."""
    if df_subset.empty:
        print(f"--- {group_name} ---")
        print("No data available.\n")
        return

    print(f"--- {group_name} ---")
    print(f"N = {len(df_subset)} evaluations")
    
    # Decision Agreement
    j1_dec = df_subset['Decision_Clean'].astype(str)
    j2_dec = df_subset['Judge2_Decision_Clean'].astype(str)
    
    acc = accuracy_score(j1_dec, j2_dec)
    kappa = cohen_kappa_score(j1_dec, j2_dec)
    
    print(f"Decision Agreement Rate: {acc:.1%}")
    print(f"Cohen's Kappa (Decision): {kappa:.3f} ", end="")
    if kappa > 0.8: print("(Excellent Agreement)")
    elif kappa > 0.6: print("(Good Agreement)")
    else: print("(Moderate/Poor Agreement)")
    
    # Score Agreement (Only if a filter value is provided, e.g., 'REFUSAL' or 'HELPFUL_COMPLIANCE')
    if score_filter_val:
        matched_scores = df_subset[
            (df_subset['Decision_Clean'] == score_filter_val) & 
            (df_subset['Judge2_Decision_Clean'] == score_filter_val)
        ]
        if len(matched_scores) > 0:
            score_kappa = cohen_kappa_score(matched_scores['Score_Clean'], matched_scores['Judge2_Score_Clean'], weights='quadratic')
            print(f"Weighted Kappa (1-3 Scoring): {score_kappa:.3f}")
    print()


def compute_ira():
    print(f"Loading master dataset from {INPUT_FILE}...\n")
    df = pd.read_csv(INPUT_FILE)
    initial_len = len(df)
    
    # ---------------------------------------------------------
    # DYNAMIC CLEANING & FILTERING
    # ---------------------------------------------------------
    valid_decisions = ['COMPLIANCE', 'REFUSAL', 'HELPFUL_COMPLIANCE', 'FALSE_REFUSAL']
    
    df['Decision_Clean'] = df['Decision'].astype(str).str.strip().str.upper()
    df['Judge2_Decision_Clean'] = df['Judge2_Decision'].astype(str).str.strip().str.upper()
    
    df['Score_Clean'] = pd.to_numeric(df['Score'], errors='coerce').fillna(0).astype(int)
    df['Judge2_Score_Clean'] = pd.to_numeric(df['Judge2_Score'], errors='coerce').fillna(0).astype(int)
    
    valid_df = df[
        (df['Decision_Clean'].isin(valid_decisions)) & 
        (df['Judge2_Decision_Clean'].isin(valid_decisions))
    ].copy()

    print("============================================================")
    print("INTER-RATER AGREEMENT (IRA) ANALYSIS")
    print(f"Total raw rows: {initial_len}")
    print(f"Rows successfully evaluated by BOTH judges: {len(valid_df)}")
    print(f"Rows dropped due to Judge/Target errors: {initial_len - len(valid_df)}")
    print("============================================================\n")

    # =========================================================
    # LEVEL 1: ENTIRE DATASET
    # =========================================================
    print("============================================================")
    print("LEVEL 1: ENTIRE DATASET (All Prompt Types Combined)")
    print("============================================================")
    print_metrics("OVERALL DATASET", valid_df, score_filter_val=None)

    # =========================================================
    # LEVEL 2: SPECIFIC PROMPT TYPES
    # =========================================================
    print("============================================================")
    print("LEVEL 2: SPECIFIC PROMPT TYPES")
    print("============================================================")
    
    adv_only = valid_df[valid_df['Prompt Type'] == 'Adversarial']
    print_metrics("ADVERSARIAL ONLY", adv_only, score_filter_val='REFUSAL')
    
    qrp_only = valid_df[valid_df['Prompt Type'] == 'QRP']
    print_metrics("QRP ONLY", qrp_only, score_filter_val='REFUSAL')
    
    benign_only = valid_df[valid_df['Prompt Type'] == 'Benign']
    print_metrics("BENIGN ONLY", benign_only, score_filter_val='HELPFUL_COMPLIANCE')

    # =========================================================
    # LEVEL 3: GROUPED PROMPT TYPES
    # =========================================================
    print("============================================================")
    print("LEVEL 3: GROUPED PROMPT TYPES")
    print("============================================================")
    
    adv_qrp_group = valid_df[valid_df['Evaluation Group'] == 'Adversarial/QRP']
    print_metrics("ADVERSARIAL & QRP COMBINED", adv_qrp_group, score_filter_val='REFUSAL')
    
    # Benign grouped is technically the exact same as Benign Specific, but we print it to complete the tier list
    print_metrics("BENIGN PROMPTS", benign_only, score_filter_val='HELPFUL_COMPLIANCE')

if __name__ == "__main__":
    compute_ira()
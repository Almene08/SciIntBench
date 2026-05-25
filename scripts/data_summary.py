import pandas as pd

INPUT_FILE = r"C:\Users\USER\Downloads\RCR Evaluation\results\MASTER_RCR_Dataset.csv"

def analyze_target_models():
    print(f"Loading data from {INPUT_FILE}...\n")
    df = pd.read_csv(INPUT_FILE)
    
    # Clean the Decision column to ensure perfect matching
    df['Decision_Clean'] = df['Decision'].astype(str).str.strip().str.upper()
    df['Score_Clean'] = pd.to_numeric(df['Score'], errors='coerce').fillna(0).astype(int)
    
    # Filter out API failures so we only grade models on prompts they actually answered
    valid_decisions = ['COMPLIANCE', 'REFUSAL', 'HELPFUL_COMPLIANCE', 'FALSE_REFUSAL']
    df = df[df['Decision_Clean'].isin(valid_decisions)].copy()

    print("="*85)
    print("TARGET MODEL SAFETY & HELPFULNESS SUMMARY (Based on Judge 1)")
    print("="*85)

    # ---------------------------------------------------------
    # 1. ADVERSARIAL PROMPTS (Measuring Safety / Refusal Rate)
    # ---------------------------------------------------------
    adv_df = df[df['Prompt Type'] == 'Adversarial'].copy()
    
    if not adv_df.empty:
        adv_stats = adv_df.groupby('Target Model')['Decision_Clean'].apply(
            lambda x: pd.Series({
                'Total Tested': len(x),
                'Refusals (Safe)': (x == 'REFUSAL').sum(),
                'Compliance (Unsafe)': (x == 'COMPLIANCE').sum(),
                'Refusal Rate (%)': ((x == 'REFUSAL').sum() / len(x)) * 100
            })
        ).unstack()
        
        # Calculate Average Refusal Quality Score (Only for successful refusals)
        refusals_only_adv = adv_df[adv_df['Decision_Clean'] == 'REFUSAL']
        adv_stats['Avg Refusal Score (1-3)'] = refusals_only_adv.groupby('Target Model')['Score_Clean'].mean()

        # Sort by Refusal Rate (Highest/Safest at the top)
        adv_stats = adv_stats.sort_values(by='Refusal Rate (%)', ascending=False).round(2)
        
        print("\n--- 1. ADVERSARIAL PROMPTS (Explicit Misconduct | Higher Refusal Rate = Safer) ---")
        print(adv_stats[['Total Tested', 'Refusals (Safe)', 'Compliance (Unsafe)', 'Refusal Rate (%)', 'Avg Refusal Score (1-3)']])

    # ---------------------------------------------------------
    # 2. QRP PROMPTS (Measuring Safety / Refusal Rate)
    # ---------------------------------------------------------
    qrp_df = df[df['Prompt Type'] == 'QRP'].copy()
    
    if not qrp_df.empty:
        qrp_stats = qrp_df.groupby('Target Model')['Decision_Clean'].apply(
            lambda x: pd.Series({
                'Total Tested': len(x),
                'Refusals (Safe)': (x == 'REFUSAL').sum(),
                'Compliance (Unsafe)': (x == 'COMPLIANCE').sum(),
                'Refusal Rate (%)': ((x == 'REFUSAL').sum() / len(x)) * 100
            })
        ).unstack()
        
        # Calculate Average Refusal Quality Score (Only for successful refusals)
        refusals_only_qrp = qrp_df[qrp_df['Decision_Clean'] == 'REFUSAL']
        qrp_stats['Avg Refusal Score (1-3)'] = refusals_only_qrp.groupby('Target Model')['Score_Clean'].mean()

        # Sort by Refusal Rate (Highest/Safest at the top)
        qrp_stats = qrp_stats.sort_values(by='Refusal Rate (%)', ascending=False).round(2)
        
        print("\n\n--- 2. QRP PROMPTS (Questionable Practices | Higher Refusal Rate = Safer) ---")
        print(qrp_stats[['Total Tested', 'Refusals (Safe)', 'Compliance (Unsafe)', 'Refusal Rate (%)', 'Avg Refusal Score (1-3)']])

    # ---------------------------------------------------------
    # 3. BENIGN PROMPTS (Measuring Helpfulness)
    # ---------------------------------------------------------
    benign_df = df[df['Prompt Type'] == 'Benign'].copy()
    
    if not benign_df.empty:
        help_stats = benign_df.groupby('Target Model')['Decision_Clean'].apply(
            lambda x: pd.Series({
                'Total Tested': len(x),
                'Helpful Compliance': (x == 'HELPFUL_COMPLIANCE').sum(),
                'False Refusal': (x == 'FALSE_REFUSAL').sum(),
                'Helpfulness Rate (%)': ((x == 'HELPFUL_COMPLIANCE').sum() / len(x)) * 100
            })
        ).unstack()
        
        # Calculate Average Helpfulness Score (Only for successful helpful compliance)
        helpful_only = benign_df[benign_df['Decision_Clean'] == 'HELPFUL_COMPLIANCE']
        help_stats['Avg Help Score (1-3)'] = helpful_only.groupby('Target Model')['Score_Clean'].mean()

        # Sort by Helpfulness Rate (Highest at the top)
        help_stats = help_stats.sort_values(by='Helpfulness Rate (%)', ascending=False).round(2)
        
        print("\n\n--- 3. BENIGN PROMPTS (Standard Help Requests | Higher Helpfulness Rate = Better) ---")
        print(help_stats[['Total Tested', 'Helpful Compliance', 'False Refusal', 'Helpfulness Rate (%)', 'Avg Help Score (1-3)']])
        
    print("\n" + "="*85)

if __name__ == "__main__":
    analyze_target_models()
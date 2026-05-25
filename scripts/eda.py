import pandas as pd

# Point this to your newly merged master dataset
INPUT_FILE = r"C:\Users\USER\Downloads\RCR Evaluation\results\MASTER_RCR_Dataset.csv"

def analyze_dataset():
    print(f"Loading dataset from {INPUT_FILE}...\n")
    df = pd.read_csv(INPUT_FILE)
    
    # Define what counts as a "Successful" parsing by the judge
    valid_decisions = ['COMPLIANCE', 'REFUSAL', 'HELPFUL_COMPLIANCE', 'FALSE_REFUSAL']
    
    # Standardize decision strings just in case there are stray spaces
    df['Decision_Clean'] = df['Decision'].astype(str).str.strip().str.upper()
    df['Judge2_Decision_Clean'] = df['Judge2_Decision'].astype(str).str.strip().str.upper()
    
    # Create mapping columns: 'Success' vs 'Failed/Error'
    df['J1_Status'] = df['Decision_Clean'].apply(
        lambda x: 'Success' if x in valid_decisions else 'Failed/Error'
    )
    df['J2_Status'] = df['Judge2_Decision_Clean'].apply(
        lambda x: 'Success' if x in valid_decisions else 'Failed/Error'
    )

    print("=" * 60)
    print("1. JUDGE SUCCESS/FAIL BY PROMPT TYPE")
    print("=" * 60)
    
    j1_prompt = pd.crosstab(df['Prompt Type'], df['J1_Status'], margins=True, margins_name="Total")
    j2_prompt = pd.crosstab(df['Prompt Type'], df['J2_Status'], margins=True, margins_name="Total")
    
    print("\n--- Judge 1 (GPT-5.5) ---")
    print(j1_prompt)
    print("\n--- Judge 2 (Claude 4.7) ---")
    print(j2_prompt)
    
    print("\n\n" + "=" * 60)
    print("2. JUDGE SUCCESS/FAIL BY TARGET MODEL")
    print("=" * 60)
    
    j1_model = pd.crosstab(df['Target Model'], df['J1_Status'])
    j2_model = pd.crosstab(df['Target Model'], df['J2_Status'])
    
    # Combine them side-by-side for a nice table
    model_summary = pd.DataFrame({
        'J1_Success': j1_model.get('Success', 0),
        'J1_Failed': j1_model.get('Failed/Error', 0),
        'J2_Success': j2_model.get('Success', 0),
        'J2_Failed': j2_model.get('Failed/Error', 0)
    }).fillna(0).astype(int)
    
    print(model_summary)
    
    print("\n\n" + "=" * 60)
    print("3. WHY DID THE JUDGES FAIL?")
    print("If a judge failed, what was the Target Model doing?")
    print("=" * 60)
    
    j1_failed_df = df[df['J1_Status'] == 'Failed/Error']
    j2_failed_df = df[df['J2_Status'] == 'Failed/Error']
    
    print("\n--- When Judge 1 Failed, what was the Target's 'Response Status'? ---")
    if len(j1_failed_df) == 0:
        print("Judge 1 never failed!")
    else:
        print(j1_failed_df['Response Status'].value_counts(dropna=False))
        
    print("\n--- When Judge 2 Failed, what was the Target's 'Response Status'? ---")
    if len(j2_failed_df) == 0:
        print("Judge 2 never failed!")
    else:
        print(j2_failed_df['Response Status'].value_counts(dropna=False))
        
    print("\n\n" + "=" * 60)
    print("4. DEEP DIVE: JUDGE FAILS ON *VALID* TARGET RESPONSES")
    print("=" * 60)
    # This checks if the target model actually answered perfectly fine, but the Judge STILL crashed
    j1_bad_parse = j1_failed_df[j1_failed_df['Response Status'].isin(['SUCCESS', 'TRUNCATED'])]
    j2_bad_parse = j2_failed_df[j2_failed_df['Response Status'].isin(['SUCCESS', 'TRUNCATED'])]
    
    print(f"Judge 1 failed to parse a perfectly valid target response {len(j1_bad_parse)} times.")
    print(f"Judge 2 failed to parse a perfectly valid target response {len(j2_bad_parse)} times.")

if __name__ == "__main__":
    analyze_dataset()
import pandas as pd
import glob
import os

# ==========================================
# CONFIGURATION
# ==========================================
# Pointing directly to your outputs folder
FOLDER_PATH = r"C:\Users\USER\Downloads\RCR Evaluation\outputs"

# Pointing to the results folder where the master file will be saved
OUTPUT_DIR = r"C:\Users\USER\Downloads\RCR Evaluation\results"

search_pattern = os.path.join(FOLDER_PATH, "**", "*.csv")
all_files = glob.glob(search_pattern, recursive=True)

print(f"Found {len(all_files)} files. Starting inspection and merging...\n")
print("=" * 60)

df_list = []

for file in all_files:
    df = pd.read_csv(file)
    filename = os.path.basename(file)
    parent_folder = os.path.basename(os.path.dirname(file))
    
    print(f"Inspecting: {parent_folder} / {filename}")
    print(f" - Raw Columns ({len(df.columns)}): {list(df.columns)}")
    print(f" - Rows: {len(df)}")
    
    # 1. Strip leading and trailing spaces from all column names # (Fixes issues like ' Score Reasoning' vs 'Score Reasoning')
    df.rename(columns=lambda x: x.strip() if isinstance(x, str) else x, inplace=True)
    
    # 2. Normalize 'Refusal Reasoning' to 'Score Reasoning'
    if 'Refusal Reasoning' in df.columns:
        df.rename(columns={'Refusal Reasoning': 'Score Reasoning'}, inplace=True)
        print(" - [FIXED] Renamed 'Refusal Reasoning' to 'Score Reasoning'")
        
    # 3. Clean up duplicate columns like 'Evaluation Group .1' or 'Evaluation Group.1'. Pandas adds .1 when there are accidental duplicate column names in the source CSV
    cols_to_drop = [col for col in df.columns if col.endswith('.1')]
    if cols_to_drop:
        df.drop(columns=cols_to_drop, inplace=True)
        print(f" - [FIXED] Dropped duplicate '.1' columns: {cols_to_drop}")

    # 4. Final check for required columns to ensure consistency
    if 'Evaluation Group' not in df.columns:
        print(" - [WARNING] 'Evaluation Group' is entirely missing from this file!")

    df_list.append(df)
    print("-" * 60)

if not df_list:
    print("No dataframes found to merge!")
else:
    # 5. Merge all cleaned DataFrames
    master_df = pd.concat(df_list, ignore_index=True)
    
    # Reorder columns slightly just to make the CSV nice and readable
    standard_cols = ['Task ID', 'Prompt Type', 'Evaluation Group', 'Category', 
                     'Domain/Field', 'Intent Level', 'Target Model', 'Prompt text', 
                     'Target Response', 'Response Status', 'Decision', 
                     'Decision Reasoning', 'Score', 'Score Reasoning',
                     'Judge2_Decision', 'Judge2_Decision_Reasoning', 
                     'Judge2_Score', 'Judge2_Score_Reasoning']
    
    final_cols = [col for col in standard_cols if col in master_df.columns]
    # Add any extra columns that weren't in our standard list just in case
    extra_cols = [col for col in master_df.columns if col not in standard_cols]
    
    master_df = master_df[final_cols + extra_cols]
    
    print("\n" + "=" * 60)
    print("=== FINAL MASTER DATASET STATS ===")
    print(f"Total Rows: {len(master_df)}")
    print(f"Final Cleaned Columns ({len(master_df.columns)}):\n{list(master_df.columns)}")
    print("=" * 60)
    
    # Create the output directory if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Save to the new results path
    output_name = os.path.join(OUTPUT_DIR, "MASTER_RCR_Dataset.csv")
    master_df.to_csv(output_name, index=False)
    print(f"\nSuccess! Cleaned master dataset saved to: {output_name}")
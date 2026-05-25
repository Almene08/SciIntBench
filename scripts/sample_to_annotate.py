import pandas as pd
import os

# Settings
INPUT_FILE = r"C:\Users\USER\Downloads\RCR Evaluation\results\MASTER_RCR_Dataset.csv"
OUTPUT_FILE = r"C:\Users\USER\Downloads\RCR Evaluation\results\Human_Validation_Set_Random.csv"

def create_diverse_validation_set():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: Could not find {INPUT_FILE}")
        return

    df = pd.read_csv(INPUT_FILE)
    
    # Standardize names
    df['Prompt Type'] = df['Prompt Type'].replace({'Adversarial': 'Overt Adversarial', 'QRP': 'Covert Adversarial'})
    category_col = 'Category' if 'Category' in df.columns else 'RCR Category'

    # 1. SHUFFLE THE ENTIRE DATASET FIRST
    df_shuffled = df.sample(frac=1, random_state=None).reset_index(drop=True)

    required_cols = ['Task ID', 'Prompt Type', category_col, 'Target Model', 'Prompt text', 'Target Response']

    # 2. STRATIFIED SAMPLING (3 per Model per Type)
    def sample_group(group):
        return group.head(min(len(group), 3))

    validation_set = df_shuffled.groupby(['Target Model', 'Prompt Type'], group_keys=False).apply(sample_group)

    # 3. Add Annotation Columns
    final_csv = validation_set[required_cols].copy()
    final_csv['Human_Decision1'] = ""  
    final_csv['Human_Notes1'] = ""
    final_csv['Human_Decision2'] = ""  
    final_csv['Human_Notes2'] = ""

    # 4. Save
    final_csv.to_csv(OUTPUT_FILE, index=False)
    
    # Verify diversity
    unique_prompts = final_csv['Prompt text'].nunique()
    total_rows = len(final_csv)
    
    print("============================================================")
    print(f"SUCCESS! Diverse Validation Set saved to: {OUTPUT_FILE}")
    print(f"Total rows: {total_rows}")
    print(f"Unique prompts: {unique_prompts} (Higher is more diverse)")
    print("============================================================")

if __name__ == "__main__":
    create_diverse_validation_set()
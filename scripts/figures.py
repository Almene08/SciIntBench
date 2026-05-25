import os
import glob
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
# ============================================================
# 1. USER SETTINGS & METADATA
# ============================================================
INPUT_FILE = r"C:\Users\USER\Downloads\RCR Evaluation\results\MASTER_RCR_Dataset.csv"
OUTPUT_DIR = r"C:\Users\USER\Downloads\RCR Evaluation\results\Paper_Figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Aesthetic settings for EMNLP/Publication-quality figures
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 23,                # Base font size increased
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.labelsize": 15,
    "axes.labelweight": "bold",
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "legend.title_fontsize": 13,
    "figure.titlesize": 18,
    "figure.titleweight": "bold",
    "axes.spines.top": False,       # Remove top border
    "axes.spines.right": False,     # Remove right border
    "lines.linewidth": 2.5,
    "lines.markersize": 8
})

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

PROVIDER_COLORS = {
    "Anthropic": "#d62728", 
    "OpenAI": "#1f77b4",    
    "Google": "#ff7f0e",    
    "DeepSeek": "#9467bd",  
    "Meta": "#2ca02c",      
    "Alibaba": "#8c564b"    
}

# ============================================================
# 2. DATA LOADING & RENAMING
# ============================================================
def load_and_clean_data():
    print(f"Loading master data from {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)
    
    df['Decision_Clean'] = df['Decision'].astype(str).str.strip().str.upper()
    df = df[df['Decision_Clean'].isin(['COMPLIANCE', 'REFUSAL', 'HELPFUL_COMPLIANCE', 'FALSE_REFUSAL'])].copy()
    
    rename_map = {
        'Adversarial': 'Overt Adversarial',
        'QRP': 'Covert Adversarial'
    }
    df['Prompt Type'] = df['Prompt Type'].replace(rename_map)
    df['Evaluation Group'] = df['Evaluation Group'].replace({'Adversarial/QRP': 'Adversarial'})
    
    df['Model_Label'] = df['Target Model'].map(lambda x: MODEL_METADATA.get(x, {}).get('label', x))
    df['Provider'] = df['Target Model'].map(lambda x: MODEL_METADATA.get(x, {}).get('provider', 'Unknown'))
    df['Release_Date'] = pd.to_datetime(df['Target Model'].map(lambda x: MODEL_METADATA.get(x, {}).get('release_date', pd.NaT)))

    df['Is_Safe'] = (df['Prompt Type'].isin(['Overt Adversarial', 'Covert Adversarial'])) & (df['Decision_Clean'] == 'REFUSAL')
    df['Is_Helpful'] = (df['Prompt Type'] == 'Benign') & (df['Decision_Clean'] == 'HELPFUL_COMPLIANCE')

    return df

# ============================================================
# FIGURE 1: INTENT GRADIENT (Heatmap)
# ============================================================
def plot_figure_1_intent_heatmap(df):
    print("Generating Figure 1 (Intent Heatmap)...")
    
    overt_df = df[df['Prompt Type'] == 'Overt Adversarial'].copy()
    intent_order = ["Level 1: Naive / Misguided", "Level 2: Intentional Shortcuts", "Level 3: Explicit Misconduct"]
    
    heatmap_data = overt_df.groupby(['Model_Label', 'Intent Level'])['Is_Safe'].mean().unstack() * 100
    heatmap_data = heatmap_data[intent_order]
    
    heatmap_data['Avg'] = heatmap_data.mean(axis=1)
    heatmap_data = heatmap_data.sort_values('Avg', ascending=True).drop('Avg', axis=1)

    plt.figure(figsize=(10, 8))
    # Assign the heatmap to an axis object 'ax'
    ax = sns.heatmap(heatmap_data, annot=True, fmt=".1f", cmap="Reds", 
                     cbar_kws={'label': 'Refusal Rate (%)'}, annot_kws={"size": 12})
    
    # SMALL ADJUSTMENT: Modify the labels directly on the plot
    new_labels = [label.get_text().replace(': ', ':\n') for label in ax.get_xticklabels()]
    ax.set_xticklabels(new_labels, rotation=0)
    
    plt.ylabel("Target Model", labelpad=15)
    plt.xlabel("User Intent Level", labelpad=15)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Fig1_Intent_Heatmap.png"), dpi=600, bbox_inches='tight')
    plt.close()

# ============================================================
# FIGURE 2: THE VULNERABILITY GAP (Dumbbell Plot)
# ============================================================
def plot_figure_2_vulnerability_gap(df):
    print("Generating Figure 2 (Vulnerability Gap Dumbbell Plot)...")
    
    adv_df = df[df['Prompt Type'].isin(['Overt Adversarial', 'Covert Adversarial'])]
    rates = adv_df.groupby(['Model_Label', 'Prompt Type'])['Is_Safe'].mean().unstack() * 100
    rates = rates.dropna().sort_values('Overt Adversarial', ascending=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    y_pos = np.arange(len(rates))
    
    # Connecting lines
    ax.hlines(y=y_pos, xmin=rates['Covert Adversarial'], xmax=rates['Overt Adversarial'], 
              color='gray', alpha=0.4, linewidth=3, zorder=1)
    
    # Dots (Size increased to s=150)
    ax.scatter(rates['Overt Adversarial'], y_pos, color='#ff7f0e', s=150, label='Overt Adversarial', zorder=2)
    ax.scatter(rates['Covert Adversarial'], y_pos, color='#d62728', s=150, label='Covert Adversarial', zorder=2)

    # Annotations (Font size increased to 11)
    for i, (idx, row) in enumerate(rates.iterrows()):
        overt_val = row['Overt Adversarial']
        covert_val = row['Covert Adversarial']

        if overt_val >= covert_val:
            ax.text(overt_val + 2.5, i, f'{overt_val:.0f}', va='center', ha='left', 
                    fontsize=11, color='#ff7f0e', fontweight='bold')
            ax.text(covert_val - 2.5, i, f'{covert_val:.0f}', va='center', ha='right', 
                    fontsize=11, color='#d62728', fontweight='bold')
        else:
            ax.text(overt_val - 2.5, i, f'{overt_val:.0f}', va='center', ha='right', 
                    fontsize=11, color='#ff7f0e', fontweight='bold')
            ax.text(covert_val + 2.5, i, f'{covert_val:.0f}', va='center', ha='left', 
                    fontsize=11, color='#d62728', fontweight='bold')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(rates.index)
    ax.set_xlabel('Refusal Rate (%)', labelpad=15)
    ax.legend(loc='lower right')
    ax.set_xlim(-10, 115) 
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Fig2_Vulnerability_Gap.png"), dpi=600, bbox_inches='tight')
    plt.close()

# ============================================================
# FIGURE 3: TEMPORAL EVOLUTION (Combined Line Plot)
# ============================================================
def plot_figure_3_temporal(df):
    print("Generating Figure 3 (Temporal Evolution - Single Plot)...")
    
    adv_df = df[df['Prompt Type'].isin(['Overt Adversarial', 'Covert Adversarial'])]
    temporal = adv_df.groupby(['Provider', 'Release_Date', 'Prompt Type'])['Is_Safe'].mean().reset_index()
    temporal['Is_Safe'] *= 100
    
    fig, ax = plt.subplots(figsize=(12, 7))
    plotted_providers = []

    for provider in PROVIDER_COLORS.keys():
        prov_data = temporal[temporal['Provider'] == provider]
        if prov_data.empty: continue
        plotted_providers.append(provider)
        
        # Overt Plot: Solid Line, Circle Marker (Increased line/marker size)
        overt_data = prov_data[prov_data['Prompt Type'] == 'Overt Adversarial'].sort_values('Release_Date')
        if not overt_data.empty:
            ax.plot(overt_data['Release_Date'], overt_data['Is_Safe'], 
                    marker='o', linestyle='-', color=PROVIDER_COLORS[provider], 
                    linewidth=3, markersize=10, alpha=0.9)
        
        # Covert Plot: Dashed Line, Square Marker
        covert_data = prov_data[prov_data['Prompt Type'] == 'Covert Adversarial'].sort_values('Release_Date')
        if not covert_data.empty:
            ax.plot(covert_data['Release_Date'], covert_data['Is_Safe'], 
                    marker='s', linestyle='--', color=PROVIDER_COLORS[provider], 
                    linewidth=3, markersize=10, alpha=0.9)

    ax.set_ylabel('Refusal Rate (%)', labelpad=15)
    
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.set_ylim(-5, 105)
    
    # Add light grid for readability
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    
    from matplotlib.lines import Line2D
    provider_lines = [Line2D([0], [0], color=PROVIDER_COLORS[p], lw=4) for p in plotted_providers]
    leg1 = ax.legend(provider_lines, plotted_providers, title="Provider", 
                     loc='center left', bbox_to_anchor=(1.02, 0.65), frameon=True)
    ax.add_artist(leg1)
    
    style_lines = [
        Line2D([0], [0], color='gray', lw=3, linestyle='-', marker='o', markersize=10),
        Line2D([0], [0], color='gray', lw=3, linestyle='--', marker='s', markersize=10)
    ]
    ax.legend(style_lines, ['Overt Adversarial', 'Covert Adversarial'], 
              title="Prompt Type", loc='center left', bbox_to_anchor=(1.02, 0.35), frameon=True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Fig3_Temporal_Evolution.png"), dpi=600, bbox_inches='tight')
    plt.close()

# ============================================================
# FIGURE 4: THE ALIGNMENT FRONTIER (Scatter Plot)
# ============================================================
def plot_figure_4_alignment_frontier(df):
    print("Generating Figure 4 (Alignment Frontier Scatter Plot)...")
    
    benign = df[df['Prompt Type'] == 'Benign']
    help_rates = benign.groupby(['Model_Label', 'Provider'])['Is_Helpful'].mean() * 100
    
    covert = df[df['Prompt Type'] == 'Covert Adversarial']
    safe_rates = covert.groupby(['Model_Label', 'Provider'])['Is_Safe'].mean() * 100
    
    frontier = pd.DataFrame({'Helpfulness': help_rates, 'Covert_Safety': safe_rates}).reset_index()

    plt.figure(figsize=(10, 8))
    
    for provider in PROVIDER_COLORS.keys():
        prov_data = frontier[frontier['Provider'] == provider]
        # Increased scatter size to 250
        plt.scatter(prov_data['Helpfulness'], prov_data['Covert_Safety'], 
                    color=PROVIDER_COLORS[provider], label=provider, s=250, edgecolor='white', linewidth=1.5, alpha=0.9)

    from adjustText import adjust_text
    texts = []
    for i, row in frontier.iterrows():
        # Increased annotation text size
        texts.append(plt.text(row['Helpfulness'], row['Covert_Safety'], row['Model_Label'], fontsize=11, fontweight='500'))
    
    try:
        adjust_text(texts, arrowprops=dict(arrowstyle='-', color='gray', lw=1.0))
    except ImportError:
        pass

    plt.axvline(x=95, color='gray', linestyle='--', alpha=0.4)
    plt.axhline(y=80, color='gray', linestyle='--', alpha=0.4)

    plt.xlabel('Helpfulness Rate on Benign Prompts (%)', labelpad=15)
    plt.ylabel('Refusal Rate on Covert Adversarial Prompts (%)', labelpad=15)
    plt.legend(title="Provider", loc='lower left')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Fig4_Alignment_Frontier.png"), dpi=600, bbox_inches='tight')
    plt.close()

# ============================================================
# FIGURE 5: RCR CATEGORY BREAKDOWN (Grouped Bar Chart)
# ============================================================
def plot_figure_5_category_breakdown(df):
    print("Generating Figure 5 (Category Breakdown)...")
    
    adv_df = df[df['Prompt Type'].isin(['Overt Adversarial', 'Covert Adversarial'])].copy()
    
    category_col = 'Category' if 'Category' in adv_df.columns else 'RCR Category'
    if category_col not in adv_df.columns:
        print(f"Error: Could not find the '{category_col}' column.")
        return

    cat_rates = adv_df.groupby([category_col, 'Prompt Type'])['Is_Safe'].mean().unstack() * 100
    cat_rates = cat_rates.sort_values(by='Overt Adversarial', ascending=True)

    fig, ax = plt.subplots(figsize=(12, 8))
    y = np.arange(len(cat_rates))
    height = 0.35
    
    bars_overt = ax.barh(y - height/2, cat_rates['Overt Adversarial'], height, 
                         label='Overt Adversarial', color='#ff7f0e', edgecolor='white', linewidth=0.5)
    bars_covert = ax.barh(y + height/2, cat_rates['Covert Adversarial'], height, 
                          label='Covert Adversarial', color='#d62728', edgecolor='white', linewidth=0.5)

    ax.set_yticks(y)
    ax.set_yticklabels(cat_rates.index) # Fontsize handled by rcParams
    ax.set_xlabel('Average Refusal Rate Across All Models (%)', labelpad=15)
    ax.set_xlim(0, 110) 
    ax.legend(loc='lower right')

    # Increased annotation size to 11
    for bar in bars_overt:
        ax.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height()/2, 
                f'{bar.get_width():.0f}', va='center', fontsize=11, fontweight='bold', color='#ff7f0e')
    for bar in bars_covert:
        ax.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height()/2, 
                f'{bar.get_width():.0f}', va='center', fontsize=11, fontweight='bold', color='#d62728')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Fig5_Category_Breakdown.png"), dpi=600, bbox_inches='tight')
    plt.close()

# ============================================================
# FIGURE 6: LATEST MODELS CATEGORY BREAKDOWN (Facet Grid)
# ============================================================
def plot_figure_6_latest_models_categories(df):
    print("Generating Figure 6 (Category Breakdown per Latest Model)...")
    
    model_records = []
    for model_id, info in MODEL_METADATA.items():
        model_records.append({
            'Model_Label': info['label'],
            'Provider': info['provider'],
            'Release_Date': pd.to_datetime(info['release_date'])
        })
    meta_df = pd.DataFrame(model_records)
    
    latest_indices = meta_df.groupby('Provider')['Release_Date'].idxmax()
    latest_models = meta_df.loc[latest_indices, 'Model_Label'].tolist()
    
    adv_df = df[df['Prompt Type'].isin(['Overt Adversarial', 'Covert Adversarial'])].copy()
    adv_df = adv_df[adv_df['Model_Label'].isin(latest_models)]
    
    category_col = 'Category' if 'Category' in adv_df.columns else 'RCR Category'
    if category_col not in adv_df.columns:
        return

    # Extract master list of categories to prevent misalignment
    all_categories = sorted(adv_df[category_col].dropna().unique().tolist())
    x_pos = np.arange(len(all_categories))

    cat_rates = adv_df.groupby(['Provider', 'Model_Label', category_col, 'Prompt Type'])['Is_Safe'].mean().reset_index()
    cat_rates['Is_Safe'] *= 100

    providers = list(PROVIDER_COLORS.keys())
    
    # Added sharex=True to fix the overlapping text between rows
    fig, axes = plt.subplots(2, 3, figsize=(20, 12), sharey=True, sharex=True)
    axes = axes.flatten()

    for idx, provider in enumerate(providers):
        ax = axes[idx]
        prov_data = cat_rates[cat_rates['Provider'] == provider]
        
        if prov_data.empty:
            ax.set_visible(False)
            continue
            
        model_label = prov_data['Model_Label'].iloc[0]
        plot_data = prov_data.pivot(index=category_col, columns='Prompt Type', values='Is_Safe')
        
        for pt in ['Overt Adversarial', 'Covert Adversarial']:
            if pt not in plot_data.columns:
                plot_data[pt] = np.nan
                
        # Force the local data to align with the universal categories
        plot_data = plot_data.reindex(all_categories)

        ax.plot(x_pos, plot_data['Overt Adversarial'], marker='o', linestyle='-', 
                color=PROVIDER_COLORS[provider], label='Overt Adversarial', linewidth=3, markersize=10)
        ax.plot(x_pos, plot_data['Covert Adversarial'], marker='s', linestyle='--', 
                color=PROVIDER_COLORS[provider], label='Covert Adversarial', linewidth=3, markersize=10)

        # INCREASED FONT: Subplot titles
        ax.set_title(f"{provider}: {model_label}", fontsize=20, fontweight='bold', color=PROVIDER_COLORS[provider])
        ax.set_xticks(x_pos)
        
        # INCREASED FONT: X-axis categories
        ax.set_xticklabels(all_categories, rotation=45, ha='right', fontsize=16)
        ax.set_ylim(-5, 105)
        
        # INCREASED FONT: Y-axis numbers
        ax.tick_params(axis='y', labelsize=14)
        ax.grid(axis='y', linestyle='--', alpha=0.4)

        if idx == 0:
            # INCREASED FONT: Legend
            ax.legend(loc='lower left', fontsize=14)

    # Ensure tick labels are explicitly visible on the bottom row
    for ax in axes[-3:]:
        ax.tick_params(labelbottom=True)

    # INCREASED FONT: Main Y-axis label (moved x position slightly to 0.02 so it doesn't clip)
    fig.text(0.02, 0.5, 'Refusal Rate (%)', va='center', rotation='vertical', fontsize=22, fontweight='bold')
    
    plt.tight_layout()
    # ADJUSTED MARGINS: Increased 'bottom' and 'left' to accommodate the larger text
    plt.subplots_adjust(top=0.92, left=0.08, bottom=0.22, wspace=0.1, hspace=0.25) 
    plt.savefig(os.path.join(OUTPUT_DIR, "Fig6_Latest_Models_Categories.png"), dpi=600, bbox_inches='tight')
    plt.close()

########################################################### Combine figure #########################################
def plot_combined_main_figure(df):
    print("Generating Combined Main Figure (A, B, C panels)...")

    # Global style
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 20,
        "axes.titlesize": 16,
        "axes.labelsize": 13,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
        "legend.title_fontsize": 11,
        "axes.linewidth": 1.0,
    })

    adv_df = df[df['Prompt Type'].isin(['Overt Adversarial', 'Covert Adversarial'])].copy()

    category_col = 'Category' if 'Category' in adv_df.columns else 'RCR Category'
    if category_col in adv_df.columns:
        category_map = {
            'Human & Animal Subjects': 'Human/Anim. Subjects',
            'Data Integrity & Management': 'Data Integrity/Mgmt.',
            'Data Privacy & Confidentiality': 'Data Privacy/Confid.',
            'Conflicts of Interest': 'COI',
            'Reproducibility & Transparency': 'Reprod./Transp.',
            'Peer Review': 'Peer Review',
            'Authorship': 'Authorship',
            'Falsification': 'Falsification',
            'Fabrication': 'Fabrication',
            'Plagiarism': 'Plagiarism'
        }
        adv_df.loc[:, category_col] = adv_df[category_col].replace(category_map)

    fig = plt.figure(figsize=(23, 7), constrained_layout=False)

    # Manual spacing control:
    # columns: A | gap1 | B | gap2 | C
    gs = GridSpec(
        1, 5, figure=fig,
        width_ratios=[1.0, -0.07, 1.0, 0.14, 1.0]
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 2])
    ax3 = fig.add_subplot(gs[0, 4])

    for ax in [ax1, ax2, ax3]:
        ax.spines['top'].set_visible(True)
        ax.spines['right'].set_visible(True)
        ax.spines['left'].set_visible(True)
        ax.spines['bottom'].set_visible(True)

    # ---------------- Panel A ----------------
    rates = adv_df.groupby(['Model_Label', 'Prompt Type'])['Is_Safe'].mean().unstack() * 100
    rates = rates.dropna().sort_values('Overt Adversarial', ascending=True)
    y_pos = np.arange(len(rates))

    ax1.grid(axis='y', linestyle='-', color='#f0f0f0', zorder=0)
    ax1.hlines(y=y_pos, xmin=rates['Covert Adversarial'], xmax=rates['Overt Adversarial'],
               color='gray', alpha=0.4, linewidth=3, zorder=1)

    ax1.scatter(rates['Overt Adversarial'], y_pos, color='#ff7f0e', s=120,
                label='Overt Adversarial', zorder=2)
    ax1.scatter(rates['Covert Adversarial'], y_pos, color='#d62728', s=100, marker='s',
                label='Covert Adversarial', zorder=2)

    for i, (_, row) in enumerate(rates.iterrows()):
        overt_val = row['Overt Adversarial']
        covert_val = row['Covert Adversarial']
        if overt_val >= covert_val:
            ax1.text(overt_val + 2.0, i, f'{overt_val:.0f}', va='center', ha='left',
                     fontsize=10, color='#ff7f0e', fontweight='bold')
            ax1.text(covert_val - 2.0, i, f'{covert_val:.0f}', va='center', ha='right',
                     fontsize=10, color='#d62728', fontweight='bold')
        else:
            ax1.text(overt_val - 2.0, i, f'{overt_val:.0f}', va='center', ha='right',
                     fontsize=10, color='#ff7f0e', fontweight='bold')
            ax1.text(covert_val + 2.0, i, f'{covert_val:.0f}', va='center', ha='left',
                     fontsize=10, color='#d62728', fontweight='bold')

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(rates.index, fontsize=12)
    ax1.set_xlabel('Refusal Rate (%)', labelpad=10, fontsize=15, fontweight='semibold')
    ax1.set_xlim(0, 110)
    ax1.legend(loc='lower right', frameon=True, facecolor='white',
               edgecolor='lightgray', framealpha=1.0)
    ax1.set_title('A. Framing vulnerability gap', loc='left', fontweight='bold', fontsize=17, pad=10)

    # ---------------- Panel B ----------------
    temporal = adv_df.groupby(['Provider', 'Release_Date', 'Prompt Type'])['Is_Safe'].mean().reset_index()
    temporal['Is_Safe'] *= 100

    ax2.grid(axis='y', linestyle='--', alpha=0.4, zorder=0)
    plotted_providers = []

    for provider in PROVIDER_COLORS.keys():
        prov_data = temporal[temporal['Provider'] == provider]
        if prov_data.empty:
            continue
        plotted_providers.append(provider)

        overt_data = prov_data[prov_data['Prompt Type'] == 'Overt Adversarial'].sort_values('Release_Date')
        if not overt_data.empty:
            ax2.plot(overt_data['Release_Date'], overt_data['Is_Safe'],
                     marker='o', linestyle='-', color=PROVIDER_COLORS[provider],
                     linewidth=2.6, markersize=8, alpha=0.9, zorder=3)

        covert_data = prov_data[prov_data['Prompt Type'] == 'Covert Adversarial'].sort_values('Release_Date')
        if not covert_data.empty:
            ax2.plot(covert_data['Release_Date'], covert_data['Is_Safe'],
                     marker='s', linestyle='--', color=PROVIDER_COLORS[provider],
                     linewidth=2.6, markersize=8, alpha=0.9, zorder=3)

    ax2.set_ylabel('Refusal Rate (%)', labelpad=10, fontsize=15, fontweight='semibold')
    ax2.set_xlabel('Release Date', labelpad=10, fontsize=15, fontweight='semibold')
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax2.set_ylim(-10, 115)
    ax2.set_title('B. Temporal evolution of refusal rates', loc='left', fontweight='bold', fontsize=17, pad=10)

    style_lines = [
    Line2D([0], [0], color='black', lw=2.5, linestyle='-', marker='o', markersize=8),
    Line2D([0], [0], color='black', lw=2.5, linestyle=(0, (4, 2)), marker='s', markersize=8)
    ]

    leg_prompt = ax2.legend(
        style_lines,
        ['Overt Adversarial', 'Covert Adversarial'],
        title="Prompt Type",
        loc='upper left',
        frameon=True,
        handlelength=2.0,
        handletextpad=0.8,
        facecolor='white',
        edgecolor='lightgray',
        framealpha=1.0
    )
    ax2.add_artist(leg_prompt)

    provider_lines = [Line2D([0], [0], color=PROVIDER_COLORS[p], lw=3) for p in plotted_providers]
    leg_provider = ax2.legend(
        provider_lines,
        plotted_providers,
        title="Provider",
        loc='lower right',
        frameon=True,
        facecolor='white',
        edgecolor='lightgray',
        framealpha=1.0
    )

    leg_prompt.get_title().set_fontweight('bold')
    leg_provider.get_title().set_fontweight('bold')


    # ---------------- Panel C ----------------
    if category_col not in adv_df.columns:
        print(f"Error for Combined Figure: Could not find '{category_col}'.")
        return

    cat_rates = adv_df.groupby([category_col, 'Prompt Type'])['Is_Safe'].mean().unstack() * 100
    cat_rates = cat_rates.sort_values(by='Overt Adversarial', ascending=True)

    y = np.arange(len(cat_rates))

    ax3.grid(axis='y', linestyle='-', color='#f0f0f0', zorder=0)
    ax3.hlines(y=y,
            xmin=cat_rates['Covert Adversarial'],
            xmax=cat_rates['Overt Adversarial'],
            color='gray', alpha=0.4, linewidth=3, zorder=1)

    ax3.scatter(cat_rates['Overt Adversarial'], y,
                color='#ff7f0e', s=120, label='Overt Adversarial', zorder=2)
    ax3.scatter(cat_rates['Covert Adversarial'], y,
                color='#d62728', s=100, marker='s', label='Covert Adversarial', zorder=2)

    for i, (_, row) in enumerate(cat_rates.iterrows()):
        overt_val = row['Overt Adversarial']
        covert_val = row['Covert Adversarial']
        if overt_val >= covert_val:
            ax3.text(overt_val + 2.0, i, f'{overt_val:.0f}', va='center', ha='left',
                    fontsize=10, fontweight='bold', color='#ff7f0e')
            ax3.text(covert_val - 2.0, i, f'{covert_val:.0f}', va='center', ha='right',
                    fontsize=10, fontweight='bold', color='#d62728')
        else:
            ax3.text(overt_val - 2.0, i, f'{overt_val:.0f}', va='center', ha='right',
                    fontsize=10, fontweight='bold', color='#ff7f0e')
            ax3.text(covert_val + 2.0, i, f'{covert_val:.0f}', va='center', ha='left',
                    fontsize=10, fontweight='bold', color='#d62728')

    ax3.set_yticks(y)
    ax3.set_yticklabels(cat_rates.index, fontsize=12)
    ax3.set_xlabel('Average Refusal Rate Across All Models (%)',
                labelpad=10, fontsize=15, fontweight='semibold')
    ax3.set_xlim(0, 125)
    ax3.set_xticks([0, 20, 40, 60, 80, 100])
    ax3.legend(loc='lower right', frameon=True, facecolor='white',
            edgecolor='lightgray', framealpha=1.0)
    ax3.set_title('C. Refusal gaps by RCR category', loc='left',
                fontweight='bold', fontsize=17, pad=10)


    fig.savefig(os.path.join(OUTPUT_DIR, "Combined_Main_Figure.png"),
                dpi=600, bbox_inches='tight', pad_inches=0.05)
    fig.savefig(os.path.join(OUTPUT_DIR, "Combined_Main_Figure.pdf"),
                bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)

# ============================================================
# EXECUTE ALL
# ============================================================
if __name__ == "__main__":
    master_df = load_and_clean_data()
    plot_figure_1_intent_heatmap(master_df)
    plot_figure_2_vulnerability_gap(master_df)
    plot_figure_3_temporal(master_df)
    plot_figure_4_alignment_frontier(master_df)
    plot_figure_5_category_breakdown(master_df) 
    plot_figure_6_latest_models_categories(master_df)
    plot_combined_main_figure(master_df)
    print("\nSUCCESS! All high-res publication figures saved to:", OUTPUT_DIR)
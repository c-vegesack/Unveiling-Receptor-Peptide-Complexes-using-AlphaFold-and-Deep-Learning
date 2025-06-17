# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import sys
# import scipy
# from scipy.stats import wilcoxon

# sys.path.append('/projects/ilfgrid/data/carlo/GPCR_peptide_benchmarking/classifier_benchmark')
# import colors_thesis 

# color_labels = {
#     'AF3': 'AF3_seed_715',
#     'Chai-1': 'Chai-1-868',
#     'Chai-1 MSA': 'Chai-1-868-msa'
# }
# def load_time_column(csv_file):
#     """
#     Loads a CSV file and selects the first column that starts with
#     'total_time' or 'time_in_s' (case-insensitive).
#     Returns a dataframe with 'identifier' and 'total_time'.
#     """
#     df = pd.read_csv(csv_file)
#     time_col = next(
#         (col for col in df.columns if col.lower().startswith('total_time') or col.lower().startswith('time_in_s')),
#         None
#     )
#     if not time_col:
#         raise ValueError(f"No column starting with 'total_time' or 'time_in_s' found in {csv_file}")
#     df = df[['identifier', time_col]].rename(columns={time_col: 'total_time'})
#     return df

# def main():
#     # === File paths ===
#     af3_file = '/projects/ilfgrid/data/carlo/thesis/time/inference_times_af3_715.csv'
#     chai1_file = '/projects/ilfgrid/data/carlo/thesis/time/inference_times_chai_863.csv'
#     chai1_msa_file = '/projects/ilfgrid/data/carlo/thesis/time/inference_times_chai_863_msa.csv'
#     msa_file = '/projects/ilfgrid/data/carlo/thesis/time/msa_time.csv'
    
#     # === Load Data ===
#     af3 = load_time_column(af3_file)
#     chai1 = load_time_column(chai1_file)
#     chai1_msa = load_time_column(chai1_msa_file)
    
#     # === Load MSA Data ===
#     msa = pd.read_csv(msa_file)
#     msa.columns = [col.strip() for col in msa.columns]
    
#     # === Identify invalid complexes ===
#     # Calculate total time per complex (row)
#     msa['row_total_time'] = msa['gpcr_time (s)'] + msa['peptide_time (s)']
#     invalid_identifiers = msa.loc[msa['row_total_time'] == 0, 'identifier'].unique()
    
#     print(f"Complexes with total MSA time = 0: {len(invalid_identifiers)}")
    
#     # === Filter model files to remove invalid complexes ===
#     af3 = af3[~af3['identifier'].isin(invalid_identifiers)].reset_index(drop=True)
#     chai1 = chai1[~chai1['identifier'].isin(invalid_identifiers)].reset_index(drop=True)
#     chai1_msa = chai1_msa[~chai1_msa['identifier'].isin(invalid_identifiers)].reset_index(drop=True)
    
#     print(f"AF3: {len(af3)} complexes after filtering")
#     print(f"Chai-1: {len(chai1)} complexes after filtering")
#     print(f"Chai-1 MSA: {len(chai1_msa)} complexes after filtering")
    
#     # === Identify unique GPCRs and peptides among valid complexes ===
#     def parse_identifier(identifier):
#         parts = identifier.split('___')
#         if len(parts) != 2:
#             raise ValueError(f"Unexpected identifier format: {identifier}")
#         return parts[0], parts[1]
    
#     af3[['gpcr', 'peptide']] = af3['identifier'].apply(lambda x: pd.Series(parse_identifier(x)))
#     chai1_msa[['gpcr', 'peptide']] = chai1_msa['identifier'].apply(lambda x: pd.Series(parse_identifier(x)))
    
#     valid_gpcrs = pd.concat([af3, chai1_msa])['gpcr'].unique()
#     valid_peptides = pd.concat([af3, chai1_msa])['peptide'].unique()
    
#     unique_gpcrs = msa[msa['gpcr'].isin(valid_gpcrs)].drop_duplicates(subset='gpcr')
#     unique_peptides = msa[msa['peptide'].isin(valid_peptides)].drop_duplicates(subset='peptide')
    
#     total_gpcr_time = unique_gpcrs['gpcr_time (s)'].sum()
#     total_peptide_time = unique_peptides['peptide_time (s)'].sum()
#     total_msa_time = total_gpcr_time + total_peptide_time
    
#     print(f"Unique GPCRs: {len(unique_gpcrs)} (Total time: {total_gpcr_time} s)")
#     print(f"Unique Peptides: {len(unique_peptides)} (Total time: {total_peptide_time} s)")
#     print(f"Total MSA Time (GPCR + Peptide): {total_msa_time} s")
    
#     # === Calculate average times ===
#     af3_model_avg = af3['total_time'].mean() if len(af3) > 0 else 0
#     chai1_model_avg = chai1['total_time'].mean() if len(chai1) > 0 else 0
#     chai1_msa_model_avg = chai1_msa['total_time'].mean() if len(chai1_msa) > 0 else 0
    
#     af3_msa_avg = total_msa_time / len(af3) if len(af3) > 0 else 0
#     chai1_msa_avg = total_msa_time / len(chai1_msa) if len(chai1_msa) > 0 else 0
    
#     print(f"AF3: Model avg = {af3_model_avg:.2f}s, MSA avg = {af3_msa_avg:.2f}s")
#     print(f"Chai-1: Model avg = {chai1_model_avg:.2f}s (no MSA)")
#     print(f"Chai-1 MSA: Model avg = {chai1_msa_model_avg:.2f}s, MSA avg = {chai1_msa_avg:.2f}s")
    
#     # === Plot ===
#     model_labels = ['AF3', 'Chai-1', 'Chai-1 MSA']
#     model_times = [af3_model_avg, chai1_model_avg, chai1_msa_model_avg]
#     msa_times = [af3_msa_avg, 0, chai1_msa_avg]

#     af3_sem = af3['total_time'].std(ddof=1) / np.sqrt(len(af3)) if len(af3) > 0 else 0
#     chai1_sem = chai1['total_time'].std(ddof=1) / np.sqrt(len(chai1)) if len(chai1) > 0 else 0
#     chai1_msa_sem = chai1_msa['total_time'].std(ddof=1) / np.sqrt(len(chai1_msa)) if len(chai1_msa) > 0 else 0
#     sems = [af3_sem, chai1_sem, chai1_msa_sem]

#     fig, ax = plt.subplots(figsize=(8, 6))
#     x = np.arange(len(model_labels))
#     width = 0.6

#     # Plot MSA time bars first
#     for idx, label in enumerate(model_labels):
#         base_label = color_labels[label]
#         base_color = colors_thesis.get_color_for_label(base_label)
#         msa_color = colors_thesis.lighten_color(base_color, amount=0.3)
        
#         if msa_times[idx] > 0:
#             ax.bar(x[idx], msa_times[idx], width, label='MSA Time' if idx == 0 else "", color=msa_color)

#     # Then plot model times stacked on top of MSA
#     for idx, label in enumerate(model_labels):
#         base_label = color_labels[label]
#         base_color = colors_thesis.get_color_for_label(base_label)
        
#         bottom_val = msa_times[idx]  # stack on top of MSA
#         ax.bar(x[idx], model_times[idx], width, yerr=sems[idx], capsize=5, label='Model Time' if idx == 0 else "", color=base_color, bottom=bottom_val)

#     ax.set_xticks(x)
#     ax.set_xticklabels(model_labels)
#     ax.set_ylabel('Average Time per Complex (s)')
#     ax.set_title('Model Comparison: Average Time per Complex')
#     ax.legend()
#     plt.tight_layout()
#     plt.show()
#     plt.savefig('model_comparison_time.png')

#     # === Pairwise significance testing ===
#     merged = af3[['identifier', 'total_time']].merge(
#         chai1[['identifier', 'total_time']], on='identifier', suffixes=('_af3', '_chai1')
#     ).merge(
#         chai1_msa[['identifier', 'total_time']], on='identifier'
#     ).rename(columns={'total_time': 'total_time_chai1_msa'})

#     af3_times = merged['total_time_af3'].values
#     chai1_times = merged['total_time_chai1'].values
#     chai1_msa_times = merged['total_time_chai1_msa'].values

#     # Run Wilcoxon signed-rank tests and collect results
#     results = []

#     # AF3 vs. Chai-1
#     stat, p_value = wilcoxon(af3_times, chai1_times)
#     results.append({
#         'comparison': 'AF3 vs. Chai-1',
#         'test_statistic': stat,
#         'p_value': p_value
#     })

#     # AF3 vs. Chai-1 MSA
#     stat, p_value = wilcoxon(af3_times, chai1_msa_times)
#     results.append({
#         'comparison': 'AF3 vs. Chai-1 MSA',
#         'test_statistic': stat,
#         'p_value': p_value
#     })

#     # Chai-1 vs. Chai-1 MSA
#     stat, p_value = wilcoxon(chai1_times, chai1_msa_times)
#     results.append({
#         'comparison': 'Chai-1 vs. Chai-1 MSA',
#         'test_statistic': stat,
#         'p_value': p_value
#     })

#     # Save results to CSV
#     results_df = pd.DataFrame(results)
#     results_df.to_csv('wilcoxon_results.csv', index=False)
#     print("Wilcoxon test results saved to wilcoxon_results.csv")

# if __name__ == '__main__':
#     main()
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import sys
import scipy
from scipy.stats import wilcoxon

sys.path.append('/projects/ilfgrid/data/carlo/GPCR_peptide_benchmarking/classifier_benchmark')
import colors_thesis 

# === Model label to color key ===
color_labels = {
    'AF3': 'AF3_seed_715',
    'Chai-1': 'Chai-1-868',
    'Chai-1 MSA': 'Chai-1-868-msa',
    '1M': 'AF3_1M_strict_forward'  # used only for identifier filtering, not for colour
}

# Custom color override for 1M
one_m_color = "#5BC2E7"

# Create grey legend patches
msa_patch = mpatches.Patch(color='#BFBFBF', label='MSA Time')       # light grey
model_patch = mpatches.Patch(color='#4D4D4D', label='Model Time')   # dark grey

def load_time_column(csv_file):
    df = pd.read_csv(csv_file)
    time_col = next(
        (col for col in df.columns if col.lower().startswith('total_time') or col.lower().startswith('time_in_s')),
        None
    )
    if not time_col:
        raise ValueError(f"No column starting with 'total_time' or 'time_in_s' found in {csv_file}")
    df = df[['identifier', time_col]].rename(columns={time_col: 'total_time'})
    return df

def main():
    # === File paths ===
    af3_file = '/projects/ilfgrid/data/carlo/thesis/time/715_timings.csv'
    chai1_file = '/projects/ilfgrid/data/carlo/thesis/time/inference_times_chai_863.csv'
    chai1_msa_file = '/projects/ilfgrid/data/carlo/thesis/time/inference_times_chai_863_msa.csv'
    one_m_file = '/projects/ilfgrid/data/carlo/thesis/time/1M_timings.csv'
    msa_file = '/projects/ilfgrid/data/carlo/thesis/time/msa_time.csv'
    
    # === Load Data ===
    af3 = load_time_column(af3_file)
    chai1 = load_time_column(chai1_file)
    chai1_msa = load_time_column(chai1_msa_file)
    one_m = load_time_column(one_m_file)
    
    msa = pd.read_csv(msa_file)
    msa.columns = [col.strip() for col in msa.columns]
    msa['row_total_time'] = msa['gpcr_time (s)'] + msa['peptide_time (s)']
    invalid_identifiers = msa.loc[msa['row_total_time'] == 0, 'identifier'].unique()
    
    print(f"Complexes with total MSA time = 0: {len(invalid_identifiers)}")
    
    af3 = af3[~af3['identifier'].isin(invalid_identifiers)].reset_index(drop=True)
    chai1 = chai1[~chai1['identifier'].isin(invalid_identifiers)].reset_index(drop=True)
    chai1_msa = chai1_msa[~chai1_msa['identifier'].isin(invalid_identifiers)].reset_index(drop=True)
    one_m = one_m[~one_m['identifier'].isin(invalid_identifiers)].reset_index(drop=True)

    print(f"AF3: {len(af3)}")
    print(f"Chai-1: {len(chai1)}")
    print(f"Chai-1 MSA: {len(chai1_msa)}")
    print(f"1M: {len(one_m)}")
    
    # === Parse identifiers for MSA time calculation ===
    def parse_identifier(identifier):
        parts = identifier.split('___')
        if len(parts) != 2:
            raise ValueError(f"Unexpected identifier format: {identifier}")
        return parts[0], parts[1]
    
    af3[['gpcr', 'peptide']] = af3['identifier'].apply(lambda x: pd.Series(parse_identifier(x)))
    chai1_msa[['gpcr', 'peptide']] = chai1_msa['identifier'].apply(lambda x: pd.Series(parse_identifier(x)))
    one_m[['gpcr', 'peptide']] = one_m['identifier'].apply(lambda x: pd.Series(parse_identifier(x)))
    
    valid_gpcrs = pd.concat([af3, chai1_msa])['gpcr'].unique()
    valid_peptides = pd.concat([af3, chai1_msa])['peptide'].unique()
    
    unique_gpcrs = msa[msa['gpcr'].isin(valid_gpcrs)].drop_duplicates(subset='gpcr')
    unique_peptides = msa[msa['peptide'].isin(valid_peptides)].drop_duplicates(subset='peptide')
    
    total_gpcr_time = unique_gpcrs['gpcr_time (s)'].sum()
    total_peptide_time = unique_peptides['peptide_time (s)'].sum()
    total_msa_time = total_gpcr_time + total_peptide_time
    
    print(f"Unique GPCRs: {len(unique_gpcrs)} (Total time: {total_gpcr_time:.2f}s)")
    print(f"Unique Peptides: {len(unique_peptides)} (Total time: {total_peptide_time:.2f}s)")
    print(f"Total MSA Time: {total_msa_time:.2f}s")
    
    # === Averages and SEMs ===
    af3_model_avg = af3['total_time'].mean()
    chai1_model_avg = chai1['total_time'].mean()
    chai1_msa_model_avg = chai1_msa['total_time'].mean()
    one_m_avg = one_m['total_time'].mean()

    af3_msa_avg = total_msa_time / len(af3) if len(af3) > 0 else 0
    chai1_msa_avg = total_msa_time / len(chai1_msa) if len(chai1_msa) > 0 else 0
    one_m_msa_avg = total_msa_time / len(one_m) if len(one_m) > 0 else 0

    af3_sem = af3['total_time'].std(ddof=1) / np.sqrt(len(af3))
    chai1_sem = chai1['total_time'].std(ddof=1) / np.sqrt(len(chai1))
    chai1_msa_sem = chai1_msa['total_time'].std(ddof=1) / np.sqrt(len(chai1_msa))
    one_m_sem = one_m['total_time'].std(ddof=1) / np.sqrt(len(one_m))

    # === Plot ===
    model_labels = ['AF3', 'Chai-1', 'Chai-1 MSA','1M'] #'1M']
    model_times = [af3_model_avg, chai1_model_avg, chai1_msa_model_avg, one_m_avg] #, one_m_avg
    msa_times = [af3_msa_avg, 0, chai1_msa_avg, one_m_msa_avg] #, one_m_msa_avg
    sems = [af3_sem, chai1_sem, chai1_msa_sem, one_m_sem] #, one_m_sem

    fig, ax = plt.subplots(figsize=(8, 6))
    x = np.arange(len(model_labels))
    width = 0.6

    # Plot MSA times (stacked)
    for idx, label in enumerate(model_labels):
        if label == "1M":
            msa_color = None
            msa_color = "#9ddcf1"
        else:
            base_label = color_labels[label]
            base_color = colors_thesis.get_color_for_label(base_label)
            msa_color = colors_thesis.lighten_color(base_color, amount=0.3)

        if msa_times[idx] > 0 and msa_color:
            ax.bar(x[idx], msa_times[idx], width, label='MSA Time' if idx == 0 else "", color=msa_color)

    # Plot model times
    for idx, label in enumerate(model_labels):
        if label == "1M":
            base_color = one_m_color
        else:
            base_label = color_labels[label]
            base_color = colors_thesis.get_color_for_label(base_label)

        ax.bar(
            x[idx],
            model_times[idx],
            width,
            label='Model Time' if idx == 0 else "",
            color=base_color,
            bottom=msa_times[idx]
        )

    ax.set_xticks(x)
    ax.set_xticklabels(model_labels, fontsize=14)
    ax.set_ylabel('Average Time per Complex (s)', fontsize=14)
    ax.set_title('Model Comparison: Average Time per Complex', fontsize=18)
    ax.legend(handles=[model_patch,msa_patch], loc='upper left', fontsize=12, title_fontsize=12)
    plt.tight_layout()
    plt.savefig('model_comparison_time_1m.png', dpi=300)
    plt.show()

    # # === Wilcoxon tests ===
    # merged = af3[['identifier', 'total_time']].merge(
    #     chai1[['identifier', 'total_time']], on='identifier', suffixes=('_af3', '_chai1')
    # ).merge(
    #     chai1_msa[['identifier', 'total_time']], on='identifier'
    # ).rename(columns={'total_time': 'total_time_chai1_msa'}
    # ).merge(
    #     one_m[['identifier', 'total_time']], on='identifier'
    # ).rename(columns={'total_time': 'total_time_1M'})

    # af3_times = merged['total_time_af3'].values
    # chai1_times = merged['total_time_chai1'].values
    # chai1_msa_times = merged['total_time_chai1_msa'].values
    # one_m_times = merged['total_time_1M'].values

    # results = []

    # # AF3 vs. others
    # results.append({'comparison': 'AF3 vs. Chai-1', 'test_statistic': *wilcoxon(af3_times, chai1_times)})
    # results.append({'comparison': 'AF3 vs. Chai-1 MSA', 'test_statistic': *wilcoxon(af3_times, chai1_msa_times)})
    # results.append({'comparison': 'AF3 vs. 1M', 'test_statistic': *wilcoxon(af3_times, one_m_times)})
    # # Chai-1 vs. 1M
    # results.append({'comparison': 'Chai-1 vs. 1M', 'test_statistic': *wilcoxon(chai1_times, one_m_times)})

    # results_df = pd.DataFrame(results)
    # results_df.to_csv('wilcoxon_results.csv', index=False)
    # print("Wilcoxon test results saved to wilcoxon_results.csv")

if __name__ == '__main__':
    main()


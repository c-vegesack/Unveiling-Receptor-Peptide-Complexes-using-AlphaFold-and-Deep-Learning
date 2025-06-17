import os
import re
import csv

def parse_time(line):
    """Extracts the time in seconds from a line like:
    'Processing chain A took 6376.44 seconds'
    """
    match = re.search(r'took\s+([\d.]+)\s+seconds', line)
    return float(match.group(1)) if match else 0.0

def process_logs(directory, output_file=None):
    rows = []
    total_all_time = 0.0

    for filename in os.listdir(directory):
        if filename.endswith('.log'):
            identifier = filename[:-4]  # Remove .log
            parts = identifier.split('___')
            if len(parts) != 2:
                print(f"Skipping {filename}: unexpected identifier format")
                continue
            gpcr = parts[0]
            peptide = parts[1]

            gpcr_time = 0.0
            peptide_time = 0.0

            with open(os.path.join(directory, filename), 'r') as f:
                for line in f:
                    if 'Processing chain A took' in line:
                        gpcr_time = parse_time(line)
                    elif 'Processing chain B took' in line:
                        peptide_time = parse_time(line)

            # Round times to whole seconds
            gpcr_time = round(gpcr_time)
            peptide_time = round(peptide_time)
            total_time = gpcr_time + peptide_time
            total_all_time += total_time

            rows.append({
                'identifier': identifier,
                'total_time (s)': total_time,
                'gpcr': gpcr,
                'gpcr_time (s)': gpcr_time,
                'peptide': peptide,
                'peptide_time (s)': peptide_time
            })

    # Append TOTAL row
    rows.append({
        'identifier': 'TOTAL',
        'total_time (s)': round(total_all_time),
        'gpcr': '',
        'gpcr_time (s)': '',
        'peptide': '',
        'peptide_time (s)': ''
    })

    # Print output to console
    print(f"{'identifier':<30} {'total_time (s)':>15} {'gpcr':>15} {'gpcr_time (s)':>15} {'peptide':>10} {'peptide_time (s)':>15}")
    for row in rows:
        print(f"{row['identifier']:<30} {row['total_time (s)']:>15} {row['gpcr']:>15} {row['gpcr_time (s)']:>15} {row['peptide']:>10} {row['peptide_time (s)']:>15}")

    # Optional: write to CSV
    if output_file:
        with open(output_file, 'w', newline='') as csvfile:
            fieldnames = ['identifier', 'total_time (s)', 'gpcr', 'gpcr_time (s)', 'peptide', 'peptide_time (s)']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

# Usage example
if __name__ == '__main__':
    log_dir = '/projects/ilfgrid/people/mnq324/models/af3/classifier_benchmark/msas/logs'
    output_csv = '/projects/ilfgrid/data/carlo/thesis/time/msa_time.csv'    
    process_logs(log_dir, output_csv)

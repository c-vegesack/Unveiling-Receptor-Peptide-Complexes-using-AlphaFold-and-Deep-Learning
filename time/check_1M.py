import os

# Define the root output directory
root_dir = "/projects/ilfgrid/data/carlo/af3/1M/output/"

# List all subdirectories in the root directory
missing_cif_dirs = []

for folder in os.listdir(root_dir):
    folder_path = os.path.join(root_dir, folder)
    if os.path.isdir(folder_path):
        # Look for any file ending with _model.cif
        has_cif = any(file.endswith("_model.cif") for file in os.listdir(folder_path))
        if not has_cif:
            missing_cif_dirs.append(folder)

# Report
if missing_cif_dirs:
    print(f"{len(missing_cif_dirs)} folders are missing a model.cif file:")
    for name in missing_cif_dirs:
        print(name)
else:
    print("All folders contain a model.cif file.")

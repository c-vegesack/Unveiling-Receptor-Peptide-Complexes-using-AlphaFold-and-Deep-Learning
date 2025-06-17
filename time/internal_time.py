import re
import csv

# List your log files here
logfiles = ["/projects/ilfgrid/data/carlo/af3/1M/output/AF_pred_279026_out.txt","/projects/ilfgrid/data/carlo/af3/1M/output/AF_pred_279735_out.txt"]
output_csv = "/projects/ilfgrid/data/carlo/thesis/time/inference_times_af3_1M.csv"

# Pattern to match:
# >> Prediction for identifier finished in time seconds.
pattern = re.compile(
    r">>\s*Prediction for\s*(.*?)\s*finished in\s*(\d+)\s*seconds"
)

rows = []

for logfile in logfiles:
    with open(logfile, "r") as file:
        for line in file:
            match = pattern.search(line)
            if match:
                identifier = match.group(1).strip()
                time_in_s = int(match.group(2))
                rows.append([identifier, time_in_s])

with open(output_csv, "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["identifier", "time_in_s"])
    writer.writerows(rows)

print(f"Saved to {output_csv}")



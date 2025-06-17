import re
import csv

output_csv = "/projects/ilfgrid/data/carlo/thesis/time/inference_times_chai_863_3_models.csv"


# Provide your two log files here
logfiles = ["/projects/ilfgrid/data/carlo/chai-1/classifier/logs/272391_out.txt", "/projects/ilfgrid/data/carlo/chai-1/classifier/logs/272392_out.txt", "/projects/ilfgrid/data/carlo/chai-1/classifier/logs/272393_out.txt"]

pattern = re.compile(
    r"Done running inference for.*/input/(.*?)\.fasta.*in (\d+) seconds"
)

rows = []

for logfile in logfiles:
    with open(logfile, "r") as file:
        for line in file:
            match = pattern.search(line)
            if match:
                identifier = match.group(1)
                time_in_s = int(match.group(2))
                rows.append([identifier, time_in_s])

with open(output_csv, "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["identifier", "time_in_s"])
    writer.writerows(rows)

print(f"Saved to {output_csv}")


import pandas as pd
import matplotlib.pyplot as plt
import os

# Get data — pass csv path as argument or edit default here
csv_path = "csv/2p4ghz_blade.csv"
title = "2.4 GHz RF harvesting — blade "
data = pd.read_csv(csv_path)

# Compute and print mean charging times per distance
mean_times = data.groupby("distance_in")["charge_time_s"].mean()
print(f"\n{'Distance (in)':>14}  {'Mean charge time (s)':>20}")
print("-" * 36)
for d, t in mean_times.items():
    print(f"{d:>14}  {t:>20.3f}")
print()

# Build figure
fig, ax = plt.subplots(figsize=(8, 4))

# Plot scatter
ax.scatter(data["distance_in"], data["charge_time_s"], color="C0", alpha=0.7, s=50)
ax.set_title(csv_path, fontsize=11)
ax.set_xlabel("Distance (inches)")
ax.set_ylabel("Charge time to VCHRDY (s)")
ax.set_xticks(sorted(data["distance_in"].unique()))
ax.grid(linestyle="--", alpha=0.4)

fig.suptitle(title, fontsize=13)
plt.tight_layout()

out_name = csv_path.replace(".csv", "_scatter.png").replace("/", "_")
out_name = os.path.join("plots", out_name)
#plt.savefig(out_name, dpi=150)
plt.show()
print(f"Saved {out_name}")
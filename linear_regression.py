import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# Get data — edit csv path and title here
csv_path = "csv/915MHz_taoglass.csv"
title = "915 MHz RF harvesting — taoglass patch"
data = pd.read_csv(csv_path)

# Optional 10-inch measurement — set to None if not available
charge_time_10in = None
# charge_time_10in = 85.4  # example: uncomment and set if measured

# Subtract baseline mean (start-to-rise time at norm power)
BASELINE = 2.24

# If 10in data is provided, append it before baseline subtraction
if charge_time_10in is not None:
    row_10in = pd.DataFrame({"distance_in": [10], "charge_time_s": [charge_time_10in]})
    data = pd.concat([data, row_10in], ignore_index=True)

data["charge_time_adj"] = data["charge_time_s"] - BASELINE

# Linear fit over all data
m, b = np.polyfit(data["distance_in"], data["charge_time_adj"], 1)

# Smooth x range for fit line
d_fit = np.linspace(data["distance_in"].min(), data["distance_in"].max(), 100)

# Build figure
fig, ax = plt.subplots(figsize=(10, 5))

# Plot scatter
ax.scatter(data["distance_in"], data["charge_time_adj"],
           color="C0", alpha=0.7, s=50, label="Measured trials")

# If 10in point was provided, highlight it distinctly
if charge_time_10in is not None:
    ax.scatter([10], [charge_time_10in - BASELINE],
               color="C1", alpha=0.9, s=80, zorder=6,
               marker="D", label="10in measurement (added)")

# Plot linear fit
ax.plot(d_fit, m * d_fit + b, "C0-", linewidth=2,
        label=f"Fit: {m:.2f}·d + {b:.2f}")
ax.axhline(0, color="gray", linewidth=0.8, linestyle=":",
           label=f"Baseline ({BASELINE}s) subtracted")

ax.set_title(csv_path, fontsize=11)
ax.set_xlabel("Distance (inches)")
ax.set_ylabel("Adjusted charge time (s)")
ax.set_xticks(sorted(data["distance_in"].unique()))
ax.grid(linestyle="--", alpha=0.4)
ax.legend(fontsize=9)

fig.suptitle(f"{title} — baseline-subtracted charge time (baseline = {BASELINE}s)", fontsize=13)
plt.tight_layout()

out_name = csv_path.replace(".csv", "_linear.png").replace("/", "_")
out_name = os.path.join("plots", out_name)
plt.savefig(out_name, dpi=150)
plt.show()
print(f"Saved {out_name}")
print(f"Fit: {m:.3f}·d + {b:.3f}")
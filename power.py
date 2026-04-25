import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
import os

# Get data — edit csv path and title here
csv_path = "csv/915MHz_taoglass.csv"
title = "915 MHz RF harvesting — taoglass patch"
data = pd.read_csv(csv_path)

# Optional 10-inch measurement — set to None if not available
charge_time_10in = 54.1
# charge_time_10in = 85.4  # example: uncomment and set if measured

# Physical constants
C        = 100e-6   # capacitance (F)
V_chrdy  = 3.3      # voltage at VCHRDY threshold (V)
BASELINE = 2.24     # mean start-to-rise time subtracted (s)
E        = 0.5 * C * V_chrdy**2  # energy stored at VCHRDY (J)

print(f"Energy at VCHRDY ({V_chrdy}V): {E*1e3:.4f} mJ")

# If 10in data is provided, append it before processing
if charge_time_10in is not None:
    row_10in = pd.DataFrame({"distance_in": [10], "charge_time_s": [charge_time_10in]})
    data = pd.concat([data, row_10in], ignore_index=True)

# Subtract baseline, compute power P = E / t_adj
data["t_adj"] = data["charge_time_s"] - BASELINE

# Drop rows where t_adj <= 0 (faster than baseline, unphysical)
data = data[data["t_adj"] > 0].copy()

data["power_uW"] = (E / data["t_adj"]) * 1e6

# Mean power per distance
data_mean = data.groupby("distance_in")["power_uW"].mean()

# Regression model: P = a / d^2  (Friis inverse square law)
def model(d, a):
    return a / d**2

popt, _ = curve_fit(model, data["distance_in"].values.astype(float),
                    data["power_uW"].values, p0=[500.0])

# Smooth x range for fit line
d_fit = np.linspace(1.8, data["distance_in"].max() + 0.5, 200)

# Print table
print(f"\n{'Distance (in)':>14}  {'Mean power (µW)':>16}")
print("-" * 32)
for d in sorted(data["distance_in"].unique()):
    print(f"{d:>14}  {data_mean[d]:>16.2f}")

# Build figure
fig, ax = plt.subplots(figsize=(7, 5))

# Plot scatter
ax.scatter(data["distance_in"], data["power_uW"],
           color="C0", alpha=0.6, s=40, zorder=5, label="Trials")

# Mean markers
ax.plot(data_mean.index, data_mean.values,
        "C0o", markersize=9, markeredgecolor="white", markeredgewidth=1.5,
        zorder=6, label="Mean")

# If 10in point was provided, highlight it distinctly
if charge_time_10in is not None:
    power_10in = (E / (charge_time_10in - BASELINE)) * 1e6
    ax.scatter([10], [power_10in],
               color="C1", alpha=0.9, s=80, zorder=7,
               marker="D", label="10in measurement (added)")

# Fit line
ax.plot(d_fit, model(d_fit, *popt), "C0--", linewidth=2,
        label=f"P = {popt[0]:.1f}/d²")

ax.set_title(csv_path, fontsize=11)
ax.set_xlabel("Distance (inches)")
ax.set_ylabel("Avg harvested power (µW)")
ax.set_xticks(sorted(data["distance_in"].unique()))
ax.grid(linestyle="--", alpha=0.4)
ax.legend(fontsize=9)

fig.suptitle(f"{title}  (C={int(C*1e6)}µF, VCHRDY={V_chrdy}V, baseline={BASELINE}s subtracted)",
             fontsize=12)
plt.tight_layout()

out_name = csv_path.replace(".csv", "_power.png").replace("/", "_")
out_name = os.path.join("plots", out_name)
plt.savefig(out_name, dpi=150)
plt.show()
print(f"\nSaved {out_name}")
print(f"Fit: P = {popt[0]:.2f} / d²")
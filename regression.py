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
charge_time_10in = 51.4

# If 10in data is provided, append it to the dataframe
if charge_time_10in is not None:
    row_10in = pd.DataFrame({"distance_in": [10], "charge_time_s": [charge_time_10in]})
    data = pd.concat([data, row_10in], ignore_index=True)

# Regression model: t = a * d^n + t0
# General power law with free exponent n.
# At 2-6 inches we are in the near field of a 915 MHz antenna
# (lambda ~ 13in, far field starts ~26in), so n may exceed 2.
# Letting n float lets the data determine the true falloff rate
# and gives a physically defensible extrapolation to longer distances.
def model(d, a, n, t0):
    return a * d**n + t0

# Fit to all individual points (not just means) for better statistics
popt, _ = curve_fit(model,
                    data["distance_in"].values.astype(float),
                    data["charge_time_s"].values,
                    p0=[0.5, 2.0, 1.0], maxfev=10000)

# Extrapolate well beyond measured range
d_fit = np.linspace(1.5, 36, 300)

# Build figure — scatter + regression + extrapolation
fig, ax = plt.subplots(figsize=(7, 5))

ax.scatter(data["distance_in"], data["charge_time_s"],
           color="C0", alpha=0.6, s=40, zorder=5, label="Measured trials")

# If 10in point was provided, highlight it distinctly
if charge_time_10in is not None:
    ax.scatter([10], [charge_time_10in],
               color="C1", alpha=0.9, s=80, zorder=6,
               marker="D", label="10in measurement (added)")

ax.plot(d_fit, model(d_fit, *popt), "C0-", linewidth=2,
        label=f"t = {popt[0]:.2f}·d^{popt[1]:.2f} + {popt[2]:.2f}")
ax.axvline(data["distance_in"].max(), color="gray", linewidth=0.8,
           linestyle=":", label="Max measured distance")
ax.set_title(csv_path, fontsize=11)
ax.set_xlabel("Distance (inches)")
ax.set_ylabel("Charge time to VCHRDY (s)")
ax.set_xticks(sorted(data["distance_in"].unique()))
ax.legend(fontsize=9)
ax.grid(linestyle="--", alpha=0.4)

fig.suptitle(title, fontsize=13)
plt.tight_layout()

out_name = csv_path.replace(".csv", "_regression.png").replace("/", "_")
out_name = os.path.join("plots", out_name)
plt.savefig(out_name, dpi=150)
plt.show()

# Print fit parameters and extrapolated predictions
print(f"Fit: t = {popt[0]:.3f} * d^{popt[1]:.3f} + {popt[2]:.3f}  (n={popt[1]:.2f})")
print()
print("Extrapolated charge times:")
print(f"{'Distance':>10}  {'Time (s)':>10}")
for d in [6, 12, 18, 24, 36]:
    print(f"{d:>9}in  {model(d, *popt):>10.1f}")
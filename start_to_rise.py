import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

# Start-to-rise baseline measurements (seconds)
data = [2.16, 2.26, 2.16, 2.46, 2.12, 2.30]

# Stats (ddof=1 for sample variance)
mean = np.mean(data)
var  = np.var(data, ddof=1)
std  = np.std(data, ddof=1)

# PMF: probability mass at each unique observed value
counts = Counter(data)
values = sorted(counts.keys())
probs  = [counts[v] / len(data) for v in values]

# Plot
fig, ax = plt.subplots(figsize=(7, 4))

ax.vlines(values, 0, probs, colors="C0", linewidth=2.5)
ax.plot(values, probs, "C0o", markersize=8, zorder=5)

ax.axvline(mean, color="C1", linewidth=1.5, linestyle="--", label=f"Mean = {mean:.3f} s")
ax.axvspan(mean - std, mean + std, alpha=0.1, color="C1", label=f"±1σ  (σ = {std:.3f} s)")

ax.set_xlabel("Start-to-rise time (s)")
ax.set_ylabel("Probability")
ax.set_title("PMF — start-to-rise time (baseline, norm power)")
ax.set_ylim(0, max(probs) * 1.4)
ax.set_xticks(values)
ax.legend(fontsize=9)
ax.grid(axis="y", linestyle="--", alpha=0.4)

# Annotate stats
ax.text(0.97, 0.92, f"n = {len(data)}\nμ = {mean:.3f} s\nσ² = {var:.4f} s²\nσ = {std:.3f} s",
        transform=ax.transAxes, fontsize=9, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="lightgray"))

plt.tight_layout()
plt.savefig("Plots/pmf_start_to_rise.png", dpi=150)
plt.show()
print(f"mean={mean:.4f}s  var={var:.4f}s²  std={std:.4f}s")
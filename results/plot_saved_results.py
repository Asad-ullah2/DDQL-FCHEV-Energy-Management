from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
data = loadmat(ROOT / "results_compare.mat")
labels = [("rule", "Rule based", "#b4473a"), ("Q", "Q-learning", "#3569a8"), ("DDQL", "DDQL", "#3c8a64")]

# The saved Simulink run logs SOC more sparsely than power. Match the interpolation
# used by Results.m so the exported curves share the simulation time axis.
time = {key: np.asarray(data[f"time_{key}"]).squeeze().astype(float) for key, _, _ in labels}
soc = {key: np.asarray(data[f"SOC_{key}"]).squeeze().astype(float) for key, _, _ in labels}
pfc = {key: np.asarray(data[f"Pfc_{key}"]).squeeze().astype(float) / 1000.0 for key, _, _ in labels}
pbatt = {key: np.asarray(data[f"Pbatt_{key}"]).squeeze().astype(float) / 1000.0 for key, _, _ in labels}
soc_time = {
    key: np.linspace(0, time[key][-1], len(soc[key]))
    for key, _, _ in labels
}
soc_interp = {
    key: np.interp(time[key], soc_time[key], soc[key])
    for key, _, _ in labels
}

plots = [
    ("SOC_comparison.png", soc_interp, "Battery state of charge", "SOC"),
    ("FuelCellPower_comparison.png", pfc, "Fuel cell power", "Power (kW)"),
    ("BatteryPower_comparison.png", pbatt, "Battery power", "Power (kW)"),
]
for filename, series, title, ylabel in plots:
    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    for key, label, color in labels:
        ax.plot(time[key], series[key], label=label, color=color, linewidth=1.8)
    ax.set(title=title, xlabel="Time (s)", ylabel=ylabel)
    ax.grid(True, alpha=0.28)
    ax.legend(frameon=False)
    fig.savefig(ROOT / filename, dpi=180, facecolor="white")
    plt.close(fig)

with (ROOT / "comparison_summary.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow([
        "controller", "duration_s", "initial_soc", "final_soc",
        "mean_abs_soc_deviation_from_0.7", "mean_fuel_cell_power_kw", "peak_fuel_cell_power_kw"
    ])
    for key, label, _ in labels:
        writer.writerow([
            label,
            f"{time[key][-1]:.0f}",
            f"{soc_interp[key][0]:.4f}",
            f"{soc_interp[key][-1]:.4f}",
            f"{np.mean(np.abs(soc_interp[key] - 0.7)):.4f}",
            f"{np.mean(pfc[key]):.3f}",
            f"{np.max(pfc[key]):.3f}",
        ])

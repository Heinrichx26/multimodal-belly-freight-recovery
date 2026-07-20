from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(ROOT / "results" / "primary_summary" / "timeaware_monthly.csv")

def series(regime, column):
    return (
        df.loc[df["comparison"].eq(regime), ["month", column]]
        .sort_values("month")
        .set_index("month")[column]
    )

months = np.arange(1, 13)
labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
mm = df.loc[df["comparison"].eq("coordinated_multimodal")].sort_values("month").set_index("month")

fig, axes = plt.subplots(3, 1, figsize=(7.4, 7.6), constrained_layout=False)
fig.subplots_adjust(left=0.10, right=0.98, top=0.97, bottom=0.16, hspace=0.33)
recovery_handles = []
recovery_labels = []

for regime, label, color, marker in [
    ("coordinated_multimodal", "Coordinated multimodal", "#111827", "o"),
    ("coordinated_air", "Coordinated air", "#2563eb", "s"),
    ("same_carrier_multimodal", "Same-carrier multimodal", "#b91c1c", "^"),
]:
    handle, = axes[0].plot(months, series(regime, "maximum_recovery_rate") * 100, label=label, color=color, marker=marker, linewidth=1.6, markersize=4)
    recovery_handles.append(handle)
    recovery_labels.append(label)
axes[0].axhline(80, color="#6b7280", linewidth=1, linestyle="--")
axes[0].text(11.0, 81.2, "80% target", ha="left", va="bottom", fontsize=7, color="#6b7280")
axes[0].set_ylabel("Maximum recovery (%)")
axes[0].set_title("(a) Monthly recovery capability", loc="left", fontsize=9, weight="bold")
axes[0].set_ylim(68, 105)
axes[0].grid(axis="y", alpha=.2)

air_delta = series("coordinated_multimodal", "kgco2e_per_recovered_short_ton") - series("coordinated_air", "kgco2e_per_recovered_short_ton")
air_feasible = series("coordinated_air", "target_feasible").astype(str).str.lower().eq("true")
air_delta = air_delta.where(air_feasible)
alt_delta = series("coordinated_multimodal", "kgco2e_per_recovered_short_ton") - series("coordinated_multimodal_no_alternate", "kgco2e_per_recovered_short_ton")
w = 0.36
bar_air = axes[1].bar(months - w / 2, air_delta, width=w, color="#2563eb", label="vs coordinated air")
bar_alt = axes[1].bar(months + w / 2, alt_delta, width=w, color="#9ca3af", label="vs no alternate airport")
axes[1].text(1 - w / 2, -0.35, "infeasible", color="#2563eb", fontsize=6, rotation=90, ha="center", va="top")
axes[1].axhline(0, color="#374151", linewidth=.8)
axes[1].set_ylabel("Emission difference\n(kg CO$_2$e/short ton)")
axes[1].set_title("(b) Monthly emission advantage of coordinated multimodal recovery", loc="left", fontsize=9, weight="bold")
axes[1].set_ylim(min(air_delta.min(), alt_delta.min()) - 2.4, 0)
axes[1].grid(axis="y", alpha=.2)

components = [
    ("direct_belly_short_tons", "Direct belly", "#374151"),
    ("destination_air_ground_short_tons", "Destination transfer", "#2563eb"),
    ("origin_ground_air_short_tons", "Origin transfer", "#60a5fa"),
    ("direct_road_short_tons", "Direct road", "#b91c1c"),
]
bottom = np.zeros(12)
total = mm["recovered_short_tons"].to_numpy()
composition_handles = []
composition_labels = []
for column, label, color in components:
    share = 100 * mm[column].to_numpy() / total
    handle = axes[2].bar(months, share, bottom=bottom, color=color, width=.72, label=label)
    composition_handles.append(handle[0])
    composition_labels.append(label)
    bottom += share
axes[2].set_ylabel("Recovered cargo share (%)")
axes[2].set_title("(c) Monthly path composition", loc="left", fontsize=9, weight="bold")
axes[2].set_ylim(0, 112)
axes[2].grid(axis="y", alpha=.2)

for ax in axes:
    ax.set_xlim(.5, 12.5)
    ax.set_xticks(months, labels, fontsize=7)

handles = recovery_handles + [bar_air[0], bar_alt[0]] + composition_handles
legend_labels = recovery_labels + ["Multimodal vs coordinated air", "Multimodal vs no alternate airport"] + composition_labels
fig.legend(handles, legend_labels, ncol=3, frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 0.015))

fig.savefig(OUT / "fig_monthly_recovery_evidence.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_monthly_recovery_evidence.png", dpi=220, bbox_inches="tight")
plt.close(fig)

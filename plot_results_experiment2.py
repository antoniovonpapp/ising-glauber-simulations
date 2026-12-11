import numpy as np
import matplotlib.pyplot as plt
from analysis import fast_mixing_upper_bound

# Parameters:
n=3
N=9

BETA_VALUES = np.arange(0, 1, 0.025)
BETA_LIMIT = np.arctanh(1/4)    # Limit of the theoretic upper boundary

# Load results:
mixing_times = np.zeros(len(BETA_VALUES))
coupling_times = np.zeros(len(BETA_VALUES))
coupling_low = np.zeros(len(BETA_VALUES))
coupling_high = np.zeros(len(BETA_VALUES))
lower_bounds = np.zeros(len(BETA_VALUES))

for k, beta in enumerate(BETA_VALUES):

    data = np.load(f"results/experiment_2/beta{beta:.3f}.npz")
    coupling = np.load(f"results/experiment_2/coupling_beta{beta:.3f}.npz")

    mixing_times[k] = data["t_mix"]
    lower_bounds[k] = data["lower_bound"]
    coupling_times[k] = coupling["t_coup_hat"]
    coupling_low[k] = coupling["t_coup_ci_low"]
    coupling_high[k] = coupling["t_coup_ci_high"]

# Plot:
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 11,
})

# ----------------
# Theoretical fast-mixing upper bound
# ----------------

beta_theory = np.linspace(
    0,
    0.99 * BETA_LIMIT,
    300
)

upper_bound = np.array([
    fast_mixing_upper_bound(N, beta)
    for beta in beta_theory
])


# ----------------
# Figure
# ----------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(6.3, 5.8),
    sharex="col"
)


# ================================================================
# TOP LEFT: Fast-mixing comparison, original scale
# ================================================================

ax = axes[0, 0]

ax.plot(
    BETA_VALUES,
    mixing_times,
    marker="o",
    markersize=2.5,
    linestyle="-",
    color="tab:green",
    label=r"$t^{\mathrm{num}}_{\mathrm{mix}}(\beta)$"
)

ax.plot(
    BETA_VALUES,
    coupling_times,
    marker="o",
    markersize=2.5,
    linestyle="-",
    color="tab:blue",
    label=r"$\widehat{t}_{\mathrm{coup}}(9,\beta)$"
)

ax.fill_between(
    BETA_VALUES,
    coupling_low,
    coupling_high,
    color="tab:blue",
    alpha=0.2,
    label="_nolegend_"
)

ax.plot(
    beta_theory,
    upper_bound,
    "--",
    color="tab:orange",
    linewidth=1.7,
    label=r"$T_{\mathrm{th}}(9,\beta)$"
)

ax.axvline(
    BETA_LIMIT,
    color="gray",
    linestyle=":",
    linewidth=1.3,
    label="_nolegend_"
)

ax.set_xlim(0, 0.6)
ax.set_ylim(0, 350)

ax.set_title("Fast-mixing upper bound")
ax.set_ylabel("t")
ax.grid(alpha=0.2)

# No legend here


# ================================================================
# TOP RIGHT: Bottleneck comparison, original scale
# ================================================================

ax = axes[0, 1]

ax.plot(
    BETA_VALUES,
    mixing_times,
    marker="o",
    markersize=2.5,
    linestyle="-",
    color="tab:green",
    label=r"$t^{\mathrm{num}}_{\mathrm{mix}}(\beta)$"
)

ax.plot(
    BETA_VALUES,
    lower_bounds,
    "--",
    color="tab:orange",
    linewidth=2,
    label=r"$T_{\mathrm{lower}}^{\mathrm{bott}}(\beta)$"
)

ax.set_xlim(0, 1)

ax.set_title("Bottleneck lower bound")
ax.grid(alpha=0.2)

# No legend here


# ================================================================
# BOTTOM LEFT: Fast-mixing comparison, log(t)
# ================================================================

ax = axes[1, 0]

ax.plot(
    BETA_VALUES,
    np.log(mixing_times),
    marker="o",
    markersize=2.5,
    linestyle="-",
    color="tab:green",
    label=r"$t^{\mathrm{num}}_{\mathrm{mix}}(\beta)$"
)

ax.plot(
    BETA_VALUES,
    np.log(coupling_times),
    marker="o",
    markersize=2.5,
    linestyle="-",
    color="tab:blue",
    label=r"$\widehat{t}_{\mathrm{coup}}(9,\beta)$"
)

ax.fill_between(
    BETA_VALUES,
    np.log(coupling_low),
    np.log(coupling_high),
    color="tab:blue",
    alpha=0.2,
    label="_nolegend_"
)

ax.plot(
    beta_theory,
    np.log(upper_bound),
    "--",
    color="tab:orange",
    linewidth=1.7,
    label=r"$T_{\mathrm{th}}(9,\beta)$"
)

ax.axvline(
    BETA_LIMIT,
    color="gray",
    linestyle=":",
    linewidth=1.3,
    label="_nolegend_"
)

ax.set_xlim(0, 0.6)

ax.set_xlabel(r"$\beta$")
ax.set_ylabel("ln(t)")
ax.grid(alpha=0.2)

ax.legend(
    frameon=True
)


# ================================================================
# BOTTOM RIGHT: Bottleneck comparison, log(t)
# ================================================================

ax = axes[1, 1]

ax.plot(
    BETA_VALUES,
    np.log(mixing_times),
    marker="o",
    markersize=2.5,
    linestyle="-",
    color="tab:green",
    label=r"$t^{\mathrm{num}}_{\mathrm{mix}}(\beta)$"
)

ax.plot(
    BETA_VALUES,
    np.log(lower_bounds),
    "--",
    color="tab:orange",
    linewidth=2,
    label=r"$T_{\mathrm{lower}}^{\mathrm{bott}}(\beta)$"
)

ax.set_xlim(0, 1)

ax.set_xlabel(r"$\beta$")
ax.grid(alpha=0.2)

ax.legend(
    frameon=True
)


# ----------------
# Save figure
# ----------------

fig.tight_layout()

fig.savefig(
    "results/experiment_2/experiment2_plot.pdf",
    bbox_inches="tight"
)
fig.savefig(
    "results/experiment_2/experiment2_plot.png",
    bbox_inches="tight"
)


plt.show()
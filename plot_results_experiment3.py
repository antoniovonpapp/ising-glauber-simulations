import numpy as np
import matplotlib.pyplot as plt

# --------------------------
# PARAMETERS
# --------------------------
BETA_VALUES = [0.1, 0.2]
N_VALUES = [2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,
                21,23,25,27,29,31,33,35,37,40,43,46,49,52,55,60,70]

FIXED_N = 40                # side length n
SWEEPS = 30

# -------------------------
# PLOT SETTINGS
# -------------------------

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

# --------------------------
# FIGURE 1: HAMMING CONTRACTION
# --------------------------

fig, axes = plt.subplots(
    1,2,figsize=(6.3,3.0), sharex=True,sharey=True
)

for ax, beta in zip(axes, BETA_VALUES):

    data = np.load(
        f"results/experiment_3/coupling_n{FIXED_N}_beta{beta}.npz"
    )

    N = data["N"]
    times = data["times"]
    mean_D = data["mean_D"]
    D_bound = data["D_bound"]

    # New x axis scala t/N
    x = times / N

    # Empirical mean Hamming distance
    ax.plot(
        x,
        mean_D,
        color="tab:blue",
        linewidth=1.5,
        label=r"$\widehat{\mathbb{E}}(D_t)$"
    )

    # Theoretical bound
    ax.plot(
        x,
        D_bound,
        "--",
        color="tab:orange",
        linewidth=1.7,
        label=r"$N(1-c/N)^t$"
    )

    ax.set_title(
        rf"$n={FIXED_N}, \beta={beta}$"
    )

    ax.set_xlabel(r"Sweeps $t/N$")
    ax.set_xlim(0, 15)

    ax.grid(alpha=0.2)

axes[0].set_ylabel("Hamming distance")

# One legend
axes[1].legend(
    frameon=True
)

fig.tight_layout()

fig.savefig(
    "results/experiment_3/experiment3_plot1.pdf",
    bbox_inches="tight"
)
fig.savefig(
    "results/experiment_3/experiment3_plot1.png",
    bbox_inches="tight"
)

plt.show()

# ------------------------------------
# FIGURE 2: COUPLING TIMES
# ------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(6.3, 5.8),
    sharex="col"
)

for j, beta in enumerate(BETA_VALUES):

    sizes = np.array([
        n**2 for n in N_VALUES
    ])

    coupling_times = np.zeros(len(N_VALUES))
    coupling_low = np.zeros(len(N_VALUES))
    coupling_high = np.zeros(len(N_VALUES))
    theoretical_bound = np.zeros(len(N_VALUES))

    for k, n in enumerate(N_VALUES):

        data = np.load(
            f"results/experiment_3/coupling_n{n}_beta{beta}.npz"
        )

        coupling_times[k] = data["t_coup_hat"]
        coupling_low[k] = data["t_coup_low"]
        coupling_high[k] = data["t_coup_high"]
        theoretical_bound[k] = data["t_bound"]

        # Check how many runs have not coupled

        run_times = data["coupling_times"]

        uncoupled = np.count_nonzero(~np.isfinite(run_times))
        total = run_times.size
        print(
            f"beta={beta}, n={n}, N={n**2}: "
            f"{uncoupled} uncoupled ({uncoupled / total:.1%})"
        )


    # ------------------------------------------------------------
    # Top row: coupling times
    # ------------------------------------------------------------

    ax = axes[0, j]

    ax.plot(
        sizes,
        coupling_times,
        marker="o",
        markersize=3,
        color="tab:blue",
        label=r"$\widehat{t}_{\mathrm{coup}}(N, \beta)$"
    )

    ax.fill_between(
        sizes,
        coupling_low,
        coupling_high,
        color="tab:blue",
        alpha=0.2,
        label="_nolegend_"
    )

    ax.plot(
        sizes,
        theoretical_bound,
        "--",
        color="tab:orange",
        linewidth=1.7,
        label=r"$T_{\mathrm{th}}(N, \beta)$"
    )

    ax.set_title(rf"$\beta={beta}$")
    ax.grid(alpha=0.2)


    # ------------------------------------------------------------
    # Bottom row: coupling times scaled by N log(N)
    # ------------------------------------------------------------

    normalization = sizes * np.log(sizes)

    ax = axes[1, j]
    beta_plot = 0.1
    if j == 1: beta_plot = 0.2

    ax.plot(
        sizes,
        coupling_times / normalization,
        marker="o",
        markersize=3,
        color="tab:blue",
        label=rf"$\widehat{{t}}_{{\mathrm{{coup}}}}(N, {beta_plot:.1f})$"
    )

    ax.fill_between(
        sizes,
        coupling_low / normalization,
        coupling_high / normalization,
        color="tab:blue",
        alpha=0.2,
        label="_nolegend_"
    )

    ax.plot(
        sizes,
        theoretical_bound / normalization,
        "--",
        color="tab:orange",
        linewidth=1.7,
        label=rf"$T_{{\mathrm{{th}}}}(N, {beta_plot:.1f})$"
    )

    ax.set_xlabel(r"$N$")
    ax.grid(alpha=0.2)


# y-axis labels
axes[0, 0].set_ylabel("t")
axes[1, 0].set_ylabel("t / (N ln N)")

#y-axis limit
axes[0,0].set_ylim(0, 100000)
axes[1,1].set_ylim(3,7)
axes[1, 0].set_ylim(1.6,2.6)
axes[0, 1].set_ylim(0,240000)
#x-axis limit
axes[0,0].set_xlim(0, 5000)
axes[1,0].set_xlim(0, 5000)
axes[0,1].set_xlim(0, 5000)
axes[1,1].set_xlim(0, 5000)


# Legends
axes[1, 0].legend(frameon=True)
axes[1, 1].legend(frameon=True)

fig.tight_layout()

fig.savefig(
    "results/experiment_3/experiment3_plot2.pdf",
    bbox_inches="tight"
)
fig.savefig(
    "results/experiment_3/experiment3_plot2.png",
    bbox_inches="tight"
)

plt.show()
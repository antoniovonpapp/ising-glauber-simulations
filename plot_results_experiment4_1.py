import numpy as np
import matplotlib.pyplot as plt

BETA_VALUES = [0.6, 0.8]
N_VALUES = {
    0.6:[5,7,9,11],
    0.8:[5,7,9,11]
}
SWEEPS = 500

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8
})

colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

fig, axes = plt.subplots(
    1,2,
    figsize=(6.3,3.2),
    sharey=True
)

for ax, beta in zip(axes,BETA_VALUES):
    for n, color in zip(N_VALUES[beta], colors):
        data = np.load(f"results/experiment_4/beta{beta}_n{n}.npz")
        N = int(data["N"])
        times = data["times"]

        x = times / N / 1000

        p_hat = data["counts"]/int(data["runs"])
        p_lower = data["L_lower"]+ 0.5      # Add stationary probability pi(M_t > 0) = 1/2
        p_upper = data["L_upper"] + 0.5

        if beta==0.6:
            x_max = 10
        else: x_max = 50
        visible = np.flatnonzero(x <= x_max)

        idx = visible[
            np.linspace(
                0, len(visible)-1,
                min(6000,len(visible)),
                dtype=int
            )]

        ax.plot(
            x[idx], p_hat[idx],
            color = color,
            linewidth=1.2, label=f"n={n}"
        )

        ax.fill_between(
            x[idx], p_lower[idx], p_upper[idx],
            color=color,
            alpha=0.2,
            linewidth=0
        )


    ax.axhline(0.75, color="black",linestyle=":",linewidth=1,label="_nolegend_")
    ax.axhline(0.5, color="grey",linestyle="--",linewidth=1,label="_nolegend_")
    ax.set_title(rf"$\beta={beta}$")
    ax.set_xlabel(r"Sweeps $t/N \, \times 10^{-3}$")
    ax.set_xlim(0, SWEEPS)
    ax.set_ylim(0.45, 1.01)
    ax.grid(alpha=0.2)

axes[0].set_ylabel(
    r"$\widehat{\mathbb{P}}_{+}\left(M(X_t)>0\right)$"
)

axes[0].legend(loc="upper right")
axes[1].legend(loc="center right", bbox_to_anchor=(1, 0.75))

# shorten x-axis for beta = 0.4
axes[0].set_xlim(0,10)
axes[1].set_xlim(0,50)

fig.tight_layout()

plt.savefig("results/experiment_4/experiment4_plot1.pdf", bbox_inches="tight")
plt.savefig("results/experiment_4/experiment4_plot1.png", bbox_inches="tight")


plt.show()



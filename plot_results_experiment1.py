import numpy as np
import matplotlib.pyplot as plt

N_VALUES = [20, 40, 60, 80]

# Plot:
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
})

fig, axes = plt.subplots(2,2,figsize=(6.3,5.8),sharex=True,sharey=True)    # 4 subplots with same x and y axis scaling

# -------------------------------
# n = 20
# -------------------------------

data = np.load("results/experiment_1/n20.npz")
n = data["n"]
N = data["N"]
times = data["times"]
L_hat = data["L_hat"]
L_lower = data["L_lower"]
L_upper = data["L_upper"]
C = data["C"]

# scale x-axis
x = times / N
i = 0
j = 0

axes[i, j].plot(x, L_hat, label=r"$\widehat{L}_N(t)$")
axes[i, j].plot(x, C, linestyle="--", label="$C_N(t)$")
axes[i, j].axhline(0.25, color="black", linestyle=":", label="$1/4$")
axes[i,j].fill_between(x, L_lower, L_upper, alpha=0.2)


axes[i, j].set_title(f"n = {n}")
axes[i, j].set_ylabel("Estimate / bound")
axes[i, j].grid(alpha=0.2)
axes[i, j].legend()
# -------------------------------
# n = 40
# -------------------------------

data = np.load("results/experiment_1/n40.npz")
n = data["n"]
N = data["N"]
times = data["times"]
L_hat = data["L_hat"]
L_lower = data["L_lower"]
L_upper = data["L_upper"]
C = data["C"]

# scale x-axis
x = times / N
i = 0
j = 1

axes[i, j].plot(x, L_hat, label=r"$\widehat{L}_N(t)$")
axes[i, j].plot(x, C, linestyle="--", label="$C_N(t)$")
axes[i, j].axhline(0.25, color="black", linestyle=":", label="$1/4$")
axes[i,j].fill_between(x, L_lower, L_upper, alpha=0.2)


axes[i, j].set_title(f"n = {n}")
axes[i, j].grid(alpha=0.2)
axes[i, j].legend()

# -------------------------------
# n = 60
# -------------------------------

data = np.load("results/experiment_1/n60.npz")
n = data["n"]
N = data["N"]
times = data["times"]
L_hat = data["L_hat"]
L_lower = data["L_lower"]
L_upper = data["L_upper"]
C = data["C"]

# scale x-axis
x = times / N
i = 1
j = 0

axes[i, j].plot(x, L_hat, label=r"$\widehat{L}_N(t)$")
axes[i, j].plot(x, C, linestyle="--", label="$C_N(t)$")
axes[i, j].axhline(0.25, color="black", linestyle=":", label="$1/4$")
axes[i,j].fill_between(x, L_lower, L_upper, alpha=0.2)

axes[i, j].set_title(f"n = {n}")
axes[i, j].set_ylabel("Estimate / bound")
axes[i, j].grid(alpha=0.2)
axes[i, j].legend()
axes[i, j].set_xlabel("Sweeps $t/N$")

# -------------------------------
# n = 80
# -------------------------------

data = np.load("results/experiment_1/n80.npz")
n = data["n"]
N = data["N"]
times = data["times"]
L_hat = data["L_hat"]
L_lower = data["L_lower"]
L_upper = data["L_upper"]
C = data["C"]

# scale x-axis
x = times / N
i = 1
j = 1

axes[i, j].plot(x, L_hat, label=r"$\widehat{L}_N(t)$")
axes[i, j].plot(x, C, linestyle="--", label="$C_N(t)$")
axes[i, j].axhline(0.25, color="black", linestyle=":", label="$1/4$")
axes[i,j].fill_between(x, L_lower, L_upper, alpha=0.2)

axes[i, j].set_title(f"n = {n}")
axes[i, j].grid(alpha=0.2)
axes[i, j].legend()
axes[i, j].set_xlabel("Sweeps $t/N$")

fig.tight_layout()
fig.savefig(
    "results/experiment_1/experiment1_plot.pdf",
    bbox_inches="tight"
)
fig.savefig(
    "results/experiment_1/experiment1_plot.png",
    bbox_inches="tight"
)

plt.show()
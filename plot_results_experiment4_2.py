import numpy as np
import matplotlib.pyplot as plt

BETA = 0.6
N_VALUES = [1,2,3,4,5,6,7,8,9,10,11,12,13]
SWEEPS = 500

n_values = []
t_values = []

# Get data

for n in N_VALUES:
    data = np.load(f"results/experiment_4/beta{BETA}_n{n}.npz")
    # t_mag_interval = data["t_mag_interval"]
    # Code was saved wrong, thus when no crossing occurs times[-1] was saved. We want to change it to np.nan. 
    # Thus we compute t_mag_interval again:
    crossing = np.where(data["p_lower"]<=0.75)[0]
    if len(crossing)==0:
        t_mag_interval=np.nan
    else:
        if crossing[0] == 0:
            t_mag_interval=0
        else:
            t_mag_interval=data["times"][crossing[0]-1]

    n_values.append(n)
    t_values.append(t_mag_interval)

n_values = np.asarray(n_values)
t_values = np.asarray(t_values)

# Only finite and positive observations can be used for an exponential fit
finite_values = np.isfinite(t_values) & (t_values > 0)

print(finite_values)

n_fit_data = n_values[finite_values]
t_fit_data = t_values[finite_values]

# log(t) = log(A) + b*n
b, log_A = np.polyfit(
    n_fit_data,
    np.log(t_fit_data),
    1
)

A = np.exp(log_A)

n_fit = np.linspace(n_fit_data.min(), n_fit_data.max(), 300)    # create 300 points to plot log(A) + bn
t_fit = A * np.exp(b*n_fit)

# ------------------------
# PLOT SETTINGS
# ------------------------

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 14,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
})

# Plot

fig, axes = plt.subplots(
    1, 2,
    figsize=(6.3, 3.0),
)

# Left plot: normal plot

axes[0].plot(
    n_fit_data,
    t_fit_data/(10**6),
    marker="o",
    markersize=4,
    linewidth=1.3,
    color="tab:blue"
)

# Plot exp fit
axes[0].plot(
    n_fit,
    t_fit/(10**6),
    marker="o",
    markersize=0,
    linewidth=1.3,
    color="tab:orange"
)

axes[0].set_xlabel("n")
axes[0].set_ylabel(r"$\widehat{t}_{\beta} \,\times\, 10^{-6}$")
axes[0].set_title(r"$\beta=0.6$")
axes[0].grid(alpha=0.2)
axes[0].set_ylim(0, 9)

# Right plot: logarithmic scale

axes[1].plot(
    n_fit_data,
    t_fit_data,
    marker="o",
    markersize=4,
    linewidth=1.3,
    color="tab:blue",
    label="Simulation"
)

# Plot exp fit
axes[1].plot(
    n_fit,
    t_fit,
    marker="o",
    markersize=0,
    linewidth=1.3,
    color="tab:orange",
    label="Exponential Fit"
)

#axes[0].set_ylim(0,3)

axes[1].set_xlabel("n")
axes[1].set_ylabel(r"$\widehat{t}_{\beta}$")
axes[1].set_title(r"$\beta=0.6$")
axes[1].grid(alpha=0.2)
axes[1].set_yscale("log")

axes[1].legend(frameon=True)

fig.tight_layout()

plt.savefig("results/experiment_4/experiment4_plot2.pdf", bbox_inches="tight")
plt.savefig("results/experiment_4/experiment4_plot2.png", bbox_inches="tight")

plt.show()

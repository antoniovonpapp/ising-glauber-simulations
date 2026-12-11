import numpy as np

from ising import (
    enumerate_states,
    build_transition_matrix,
    gibbs_distribution,
    compute_mixing_time,
    in_S_plus,
    conductance,
    bottleneck_mixing_bound,
    run_coupling_experiment
)
from analysis import (
    empirical_coupling_threshold,
    coupling_quantiles_confidence_intervals
)

# CREATE FOLDER TO SAVE RESULTS
from pathlib import Path
Path("results/experiment_2").mkdir(parents=True, exist_ok=True)

# ----------------
# PARAMETERS
#-----------------

SEED = 1
RUNS = 500
BETA_VALUES = np.arange(0, 1, 0.025)
MAX_STEPS = 10000

n=3
N=n**2

rng = np.random.default_rng(SEED)

# ----------------
# SIMULATION AND RESULTS
#-----------------

states = enumerate_states(n)
set_S_plus = np.array([
    in_S_plus(state,n) for state in states
])
# Initialise arrays for results
mixing_times = np.full(len(BETA_VALUES), np.nan)
coupling_thresholds = np.full(len(BETA_VALUES), np.nan)
lower_bounds = np.full(len(BETA_VALUES), np.nan)
phi_values = np.full(len(BETA_VALUES), np.nan)

# Computation for each beta

for k, beta in enumerate(BETA_VALUES):
    P = build_transition_matrix(states, n, beta)
    pi = gibbs_distribution(states, n, beta)

    phi_values[k] = conductance(P, pi, set_S_plus)      # Phi(S_plus)
    lower_bounds[k] = bottleneck_mixing_bound(P, pi, set_S_plus)    # 1/(4Phi(S_plus))
    t_mix, d_values, worst_states = compute_mixing_time(P,pi,MAX_STEPS)
    mixing_times[k] = t_mix

    # Safe mixing-time results
    np.savez_compressed(
        f"results/experiment_2/beta{beta:.3f}.npz",
        n=n,
        N=N,
        beta=beta,
        max_steps=MAX_STEPS,
        pi=pi,
        set_S_plus=set_S_plus,
        t_mix=t_mix,
        d_values=d_values,
        worst_states=worst_states,
        phi=phi_values[k],
        lower_bound=lower_bounds[k]
    )

    # Simulate coupling experiment: Start from all-plus and all-minus and compute coupling time
    coupled = run_coupling_experiment(n,beta,np.array([0,MAX_STEPS]),RUNS,rng)
    coupling_times = coupled["coupling_times"]

    t_coup = empirical_coupling_threshold(coupling_times, 0.25)
    ci_low, ci_high = coupling_quantiles_confidence_intervals(coupling_times,0.25,0.05)
    if t_coup is not None:
        coupling_thresholds[k] = t_coup
    else:
        print(f"ERROR: T too low for beta = {beta}")
    coupled.update(
        seed=SEED,
        t_coup_hat=coupling_thresholds[k],
        t_coup_ci_low = ci_low,
        t_coup_ci_high = ci_high,
    )
    np.savez_compressed(
        f"results/experiment_2/coupling_beta{beta:.3f}.npz",
        **coupled
    )

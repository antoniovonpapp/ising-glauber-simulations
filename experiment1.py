import numpy as np

from ising import run_chain_experiment
from analysis import (
    mean_magnetization_beta_zero,
    stationary_positive_tail_beta_zero,
    chebyshev_lower_bound,
    estimate_event
)
# CREATE FOLDER TO SAVE RESULTS
from pathlib import Path
Path("results/experiment_1").mkdir(parents=True, exist_ok=True)

# ----------------
# PARAMETERS
#-----------------

SEED = 1
RUNS = 500
N_VALUES = [20,40,60,80]
SWEEPS = 10

rng = np.random.default_rng(SEED)
results = []

# ----------------
# SIMULATION AND RESULTS
#-----------------

for n in N_VALUES:
    N = n**2
    T = SWEEPS * N # Number of simulation steps for each n
    times = np.arange(0, T+1, T/100).astype(int)

    m_theory = mean_magnetization_beta_zero(N, times)   # = N(1 - 1/N)^t
    thresholds = m_theory/2     # A_t = { M_t >= m_theory/2}

    result = run_chain_experiment(
        n=n,beta=0,times=times,runs=RUNS,rng=rng,thresholds=thresholds, start="plus"
    )

    pi_A = stationary_positive_tail_beta_zero(N, thresholds)
    interval = estimate_event(
        counts =result["counts"],
        runs=RUNS,
        stationary_probability=pi_A
    )
    L_hat = interval["estimate"]
    L_lower = interval["lower"]
    L_upper = interval["upper"]
    C = chebyshev_lower_bound(N,times)

    np.savez_compressed(
        f"results/experiment_1/n{n}.npz",
        seed=SEED,
        runs=RUNS,
        n=n,
        N=N,
        sweeps=SWEEPS,
        times=times,
        count=result["counts"],
        mean_M=result["mean_M"],
        m_theory = m_theory,
        thresholds = thresholds,
        pi_A = pi_A,
        C=C,
        L_hat = L_hat,
        L_lower=L_lower,
        L_upper=L_upper
    )
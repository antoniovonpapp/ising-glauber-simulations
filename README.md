# Mixing Times for the Glauber dynamics of the two-dimensional Ising model
How many single-site updates does it take for the Ising model to approach equilibrium?
The mixing time quantifies this duration for the worst-case initial configuration. The experiments in this repository investigate how that time depends on the lattice size for different temperature regimes.

This repository contains the Python code, simulations results and figures for Chapter 6 of *Rapid and Slow Mixing of the Glauber Dynamics for the Two-Dimensional Ising Model*, a bachelor’s thesis by Antonio von Papp at Humboldt Universität zu Berlin.

The simulations study single-site heat-bath Glauber dynamics on a square lattice with free boundary conditions and no external magnetic field.
They compare numerical estimates and bounds of mixing times with the theoretical bounds derived in the thesis.

At high temperatures, estimated coupling times were consistent with \(N\log N\) growth in the number of spins \(N\). 
At low temperatures, the magnetization based lower bound grew rapidly with lattice side length \(n\), consistent with exponential growth.

## Numerical experiments
The experiments use an $n \times n$ lattice with $N=n^2$ spins. One sweep consists of $N$ single-site updates.

1. **Magnetization at $\beta=0$.** Starting at the all-plus configurations, how long does the magnetization remain distinguishable from equilibrium?
The experiment estimates a lower bound on the distance to equilibrium and compares it with the bound obtained from Chebyshev’s inequality.

![Magnetization-based lower bound on distance to equilibrium compared with the Chebyshev bound for four lattice sizes](results/experiment_1/experiment1_plot.png)

2. **Mixing times on a $3 \times 3$ lattice.** With only 512 possible configurations, the mixing time can be computed numerically over all initial configurations.
This provides a benchmark for a coupling-time estimate, a high-temperature upper bound, and a low-temperature bottleneck lower bound.

![Numerically computed mixing times compared with coupling estimates and theoretical bounds on the 3 × 3 Ising lattice](results/experiment_2/experiment2_plot.png)

3. **Coupling at high temperatures.** At $\beta=0.1$ and $\beta=0.2$, two chains start from the all-plus and all-minus configurations and use the same random updates.
The experiment tracks how their Hamming distance decreases and compares their coupling times with the theoretical $N\log N$ scale.

![Mean Hamming distance between coupled chains compared with its theoretical upper bound](results/experiment_3/experiment3_plot1.png)

![Estimated coupling times and theoretical upper bounds versus the number of spins, before and after scaling by N log N](results/experiment_3/experiment3_plot2.png)

4. **Persistence of magnetization at low temperatures.** At $\beta=0.6$ and $\beta=0.8$, the simulations estimate the probability that magnetization remains positive at a given time when the chain starts from the all-plus configuration. At $\beta=0.6$, the experiment also examines how long this initial bias remains detectable as the lattice grows.

![Estimated probability of positive magnetization over time for chains started from all-plus at two low temperatures](results/experiment_4/experiment4_plot1.png)

![Magnetization threshold times versus lattice side length at beta = 0.6, with an exponential fit on linear and logarithmic scales](results/experiment_4/experiment4_plot2.png)

## Installation
The experiments were run with Python 3.10.8. To install the package versions used in the thesis, run:
```bash
python -m pip install numpy==2.2.6 scipy==1.15.3 matplotlib==3.10.9
```
Then run the plotting scripts:
```bash
python experiment_plot1.py
python experiment_plot2.py
python experiment_plot3.py
python experiment_plot4_1.py
python experiment_plot4_2.py
```
The scripts read the saved results from `results/` and generate the figure in the same folder. To repeat the underlying computation and simulations, run `python experiment1.py`, `python experiment2.py`,`python experiment3.py` and `python experiment4.py` first.

## Reproducibility and runtime
The simulations use NumPy’s default random number generator with seed 1.
For the final experiment, the simulations were run separately for each value of β and lattice size.

The low-temperature simulations in `python experiment4.py` can take several hours. For the $13 \times 13$ lattice with n = 13 and β = 0.6, the simulation with 500 runs and 50,000 sweeps took approximately 16 hours using a single thread on a 2.9 GHz Intel virtual CPU.

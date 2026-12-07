"""E1 - Reproduction of Simulation 1 (paper Sect. 4.1.1, Tables 1-2, Figs. 1-2).

n = 1000, p = 100, G = 3, Lmu = 2, Lsig = 3, 50 datasets; SEM-Gibbs with 20 burn-in
iterations, 100 iterations and 20 final SE-steps.

    python experiments/e1_sim1.py                  # 50 datasets, M-step of the paper
    python experiments/e1_sim1.py --m-rule ecm     # same with the ECM correction (E1 bis)

Outputs: results/e1/{per_dataset.csv, summary.csv, table_vs_paper.md},
         figures/e1_traces.{pdf,png}, figures/e1_coclustering.{pdf,png}
"""

from common import recovery_cli

if __name__ == "__main__":
    recovery_cli("sim1", exp_id=1, exp_name="e1", description=__doc__)

"""E2 - Reproduction of Simulation 2 (paper Sect. 4.1.2, Tables 3-4, Figs. 3-4).

n = 200, p = 500, G = 3, Lmu = 3, Lsig = 2 (less separated blocks), 50 datasets.

    python experiments/e2_sim2.py
    python experiments/e2_sim2.py --m-rule ecm

Outputs: results/e2/{per_dataset.csv, summary.csv, table_vs_paper.md},
         figures/e2_traces.{pdf,png}, figures/e2_coclustering.{pdf,png}
"""

from common import recovery_cli

if __name__ == "__main__":
    recovery_cli("sim2", exp_id=2, exp_name="e2", description=__doc__)

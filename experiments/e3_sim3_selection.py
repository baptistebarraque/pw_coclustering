"""E3 - Model selection with ICL-BIC (paper Sect. 4.2-4.3, Tables 5-6). NOT IMPLEMENTED YET.

(a) Simulation 3: n = 2000, p = 500, G = Lmu = Lsig = 3, 50 datasets; exhaustive
    search over G, Lmu, Lsig in {2, 3, 4} (27 models per dataset, parallelised).
(b) Simulation 4: n = 100, p = 200, G = Lsig = 3, Lmu = 4, 25 datasets; greedy search
    from (1, 1, 1) up to 5. Also run the greedy search on the datasets of (a) to
    compare selected models and computing time with the exhaustive search.

Outputs: frequency of the selected values (compare with PAPER["sim3_selection"],
PAPER["sim4_selection"]), computing time of both searches. Needs pwcoclust.selection.
"""

if __name__ == "__main__":
    raise SystemExit("E3: to do (PLAN.md, section 3) - needs pwcoclust.selection")

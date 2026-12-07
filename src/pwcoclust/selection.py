"""Model selection with ICL-BIC: exhaustive grid and greedy search (paper, Sect. 3.3).

Not implemented yet (see PLAN.md, section 2.2). Planned API:

    exhaustive(x, G_values, Lmu_values, Lsig_values, mode="independent", n_jobs=-1, **sem_kwargs)
        -> pandas.DataFrame with columns G, Lmu, Lsig, icl, loglik, n_params, time

    greedy(x, start=(1, 1, 1), max_value=5, mode="independent", n_jobs=3, **sem_kwargs)
        From (G, Lmu, Lsig), fit (G+1, Lmu, Lsig), (G, Lmu+1, Lsig), (G, Lmu, Lsig+1),
        move to the best one by ICL-BIC, stop when ICL-BIC no longer increases or
        the maximum is reached. Returns the path as a DataFrame.

The fits are independent, so both searches are parallelised with joblib.
"""


def exhaustive(*args, **kwargs):
    raise NotImplementedError("exhaustive search: to do (PLAN.md, section 2.2)")


def greedy(*args, **kwargs):
    raise NotImplementedError("greedy search: to do (PLAN.md, section 2.2)")

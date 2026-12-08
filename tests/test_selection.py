"""ICL-BIC model selection on a grid."""

import numpy as np

from pwcoclust import simulate
from pwcoclust.selection import exhaustive, grid

from conftest import SIM1

FAST = dict(n_burn=10, n_iter=30, n_final=10, n_init=2)


def test_grid_tied_uses_a_single_column_partition():
    assert grid([2, 3], [2, 4], [9], "tied") == [(2, 2, 2), (2, 4, 4), (3, 2, 2), (3, 4, 4)]
    assert len(grid([2, 3], [2, 3], [2, 3, 4])) == 12


def test_exhaustive_selects_the_true_sizes_and_is_reproducible():
    sim = simulate(300, 60, seed=5, **SIM1)              # true sizes (3, 2, 3)
    res = exhaustive(sim.x, [2, 3], [2], [2, 3], seed=0, keep_fits=True, **FAST)
    assert len(res) == 4
    assert np.all(np.diff(res.icl) <= 0)                 # sorted by decreasing ICL
    assert tuple(res.loc[0, ["G", "Lmu", "Lsig"]]) == (3, 2, 3)
    assert res.loc[0, "fit"].icl == res.loc[0, "icl"]
    again = exhaustive(sim.x, [2, 3], [2], [2, 3], seed=0, n_jobs=2, **FAST)
    np.testing.assert_allclose(again.icl, res.icl)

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


def test_exhaustive_extra_starts_report_the_default_icl():
    sim = simulate(300, 60, seed=5, **SIM1)
    starts = {(3, 2, 3): [(sim.z, sim.wmu, sim.wsig)]}
    res = exhaustive(sim.x, [3], [2], [3], mode="joint", seed=0, starts=starts, **FAST)
    plain = exhaustive(sim.x, [3], [2], [3], mode="joint", seed=0, **FAST)
    assert res.loc[0, "icl"] >= res.loc[0, "icl_default_starts"]
    np.testing.assert_allclose(res.loc[0, "icl_default_starts"], plain.loc[0, "icl"])

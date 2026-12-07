import numpy as np
import pytest

from pwcoclust import simulate

# Simulation 1 of the paper (n and p are reduced in the tests that need speed).
SIM1 = dict(
    mu=[[1, -1], [2, -2], [3, -3]],
    sig2=[[1, 0.5, 0.75], [2, 1.75, 0.25], [1.5, 2.25, 2.5]],
    pi=[0.3, 0.3, 0.4],
    rho_mu=[0.4, 0.6],
    rho_sig=[0.3, 0.3, 0.4],
)


@pytest.fixture
def small_sim():
    """A small dataset (n=40, p=12) for checks against naive Python loops."""
    return simulate(40, 12, seed=1, **SIM1)


@pytest.fixture
def rng():
    return np.random.default_rng(0)

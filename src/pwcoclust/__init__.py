"""pwcoclust: parameter-wise Gaussian co-clustering (Gallaugher, Biernacki & McNicholas, 2023)."""

from .criteria import (align_theta_to_truth, ari, icl_bic, mcr, n_params, parameter_errors,
                       perms_to_truth)
from .model import MODES, complete_loglik, complete_loglik_x, relabel_trace
from .sem_gibbs import SEMGibbs, m_step
from .simulate import SimulatedData, simulate

__version__ = "0.1.0"

__all__ = [
    "MODES",
    "SEMGibbs",
    "SimulatedData",
    "align_theta_to_truth",
    "ari",
    "complete_loglik",
    "complete_loglik_x",
    "icl_bic",
    "m_step",
    "mcr",
    "n_params",
    "parameter_errors",
    "perms_to_truth",
    "relabel_trace",
    "simulate",
]

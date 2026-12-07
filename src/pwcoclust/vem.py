"""Variational EM for the parameter-wise model (optional extension, PLAN.md section 2.3).

Not implemented yet. Planned approximation:

    q(z, wmu, wsig) = prod_i t_i(z_i) * prod_j s_j(wmu_j, wsig_j)

with t_i a distribution over G row clusters and s_j a distribution over the
Lmu x Lsig column combinations (joint per column, so it covers both the
independent and the joint law). The algorithm alternates updates of t, of s
and a weighted M-step, and monitors the ELBO, which must increase at every
iteration (non-regression test). It is initialised by a short SEM-Gibbs run.
"""


class VEM:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("VEM: optional extension, to do (PLAN.md, section 2.3)")

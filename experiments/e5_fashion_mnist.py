"""E5 - Fashion-MNIST, t-shirt vs sandal (paper Sect. 5.1, Table 7). NOT IMPLEMENTED YET.

500 + 500 training images of classes 0 (t-shirt) and 5 (sandal), 1000 x 784, with
N(0, 0.01^2) noise added on zero pixels as in the paper; G = 2; LBM with L and
parameter-wise model with Lmu, Lsig in a reduced grid {3, 5, 8} (paper: 3..8);
5 subsamples (paper: 25). Report ARI, MCR and number of parameters of the model
selected by ICL-BIC, and fold wmu / wsig back into 28 x 28 images. Then the same
without the added noise (degeneracy of constant columns).

Data: sklearn.datasets.fetch_openml("Fashion-MNIST"), cached in data/.
"""

if __name__ == "__main__":
    raise SystemExit("E5: to do (PLAN.md, section 3)")

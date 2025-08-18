import numpy as np


# Function that performs fast singular value decomposition of large thin matrices
def givefastSVD(X):
    s, v = np.linalg.eig(np.dot(np.transpose(np.conjugate(X)), X))
    # v: eigenvector, s: eigenvalue
    # Arrange eigenvalues
    ind = np.argsort(s)
    s = s[ind]
    v = v[:, ind]

    s = np.sqrt(np.abs(s))

    index = np.where(s > 1e-6*np.max(s))
    index = list(index[0])
    v = v[:, index]

    s = np.diag(s[index])
    u = np.dot(X, v)

    for i in range(0, s.shape[1]):
        u[:, i] = u[:, i] / np.sqrt(np.sum(np.abs(u[:, i]) ** 2))

    return u, s, v


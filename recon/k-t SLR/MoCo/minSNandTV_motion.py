import numpy as np
from CG_solver_motion import CG_solver
from givefastSVD import givefastSVD
import matplotlib.pyplot as plt


def minSNandTVMotion(A, At, D, Dt, x_init, b, beta1, beta2, beta1rate=50, beta2rate=25, T3D=1, outer_iter=15, inner_iter=50, p=0.1, mu1=1e-9, mu2=4e-7):

    U = x_init  # (x, y, t)
    m, n, d = U.shape

    # Lam1, Lam2, Lam3 and Lam4 are respectively the Lagrange multipliers.
    # Lam4 is for low rank norm while Lam1, Lam2 and Lam3 are for the x, y and t gradients
    # refer SG Lingala et al, ISBI 2011 for details

    Lam4 = np.zeros(shape=U.shape, dtype=np.complex64)  # (x, y, t)
    Lam1 = Lam4
    Lam2 = Lam4
    Lam3 = Lam4

    Dfwd_1, Dfwd_2, Dfwd_3 = D(U)  # all shape: (x, y, t)

    o = 0
    cost = []
    for out in range(0, outer_iter):
        o = o + 1
        print('------------------outer iter %d------------------' % o)
        print('outer cost:', len(cost))
        for inner in range(0, inner_iter):
            print('------------------inner iter %d------------------' % (inner+1))
            # ================================
            # Begin Alternating Minimization
            # ----------------
            # w-subprolem (multi dimensional TV shrinkaeg)
            # ----------------
            Z1 = Dfwd_1 + Lam1 / beta2
            Z2 = Dfwd_2 + Lam2 / beta2
            Z3 = Dfwd_3 + Lam3 / beta2

            V = np.abs(Z1)**2 + np.abs(Z2)**2 + np.abs(Z3)**2
            V = np.sqrt(V)
            V[V == 0] = 1.0
            temp = V - 1/beta2
            temp[temp < 0] = 0
            V = temp / V

            Wx = Z1 * V
            Wy = Z2 * V
            Wt = Z3 * V

            # --------------------
            # Lambda - subproblem (singular value shrnkage)
            # --------------------
            temp = np.transpose((U + Lam4/beta1), axes=(1, 0, 2))
            u, sigma, v = givefastSVD(np.reshape(temp, newshape=(m*n, d)))
            s = np.diag(sigma)

            thres = (1 / beta1) * (s ** (p - 1))
            s = s - thres
            s = s * (s > 0)

            # u: (29952, 25), np.diag(s):(25, 25)
            Lambda = np.dot(np.dot(u, np.diag(s)), np.transpose(np.conjugate(v)))
            Lambda = np.reshape(Lambda, newshape=(n, m, d))  # (156, 192, 25)
            Lambda = np.transpose(Lambda, axes=(1, 0, 2))

            # ----------------
            # Solve for the recon: Conjugate gradient update
            # ----------------
            U, earray1 = CG_solver(b, A, At, D, Dt, Lambda, Lam1, Lam2, Lam3, Lam4, Wx, Wy, Wt, mu1, mu2, beta1, beta2, U)

            # plot a frame of the recon while it iterates
            #plt.title('A frame of the reconstruction')
            #plt.imshow(np.abs(U[0, :, :]), cmap='gray')
            #plt.show()

            # cost calculations
            e = A(U) - b
            U_temp = np.transpose(U, axes=(1, 0, 2))
            uq, sigmaq, vq = givefastSVD(np.reshape(U_temp, newshape=(m * n, d)))
            V1 = np.sum(np.abs(np.sqrt(Dfwd_1 ** 2 + Dfwd_2 ** 2 + Dfwd_3 ** 2)))

            cost.append(np.sum(np.abs(e) ** 2) + np.sum(np.abs(sigmaq) ** p / p) * mu1 + V1 * mu2)
            print('cost:', cost[-1])

            if inner > 0:
                if np.abs(cost[-1] - cost[-2]) / np.abs(cost[-1]) < 1e-3:
                    break

            Dfwd_1, Dfwd_2, Dfwd_3 = D(U)

            # Update rules for the Lagrange multipliers
            Lam4 = Lam4 - 1.618 * beta1 * (Lambda - U)
            Lam1 = Lam1 - 1.618 * beta2 * (Wx - Dfwd_1)
            Lam2 = Lam2 - 1.618 * beta2 * (Wy - Dfwd_2)
            Lam3 = Lam3 - 1.618 * beta2 * (Wt - Dfwd_3)
            print('inner cost:', len(cost))
        # increment beta 1 and beta2
        beta1 = beta1 * beta1rate
        beta2 = beta2 * beta2rate

    return U, cost

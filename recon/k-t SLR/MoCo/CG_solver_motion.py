import numpy as np
import tensorflow as tf


def CG_solver(b, A, At, D, Dt, w, Lam1, Lam2, Lam3, Lam4, Y1, Y2, Y3, mu1, mu2, beta1, beta2, X, THRESHOLD=1e-7, Niter=30):
    """
    A standard conjugate gradient solver.
    --------------------------------------------------------------------------
    CG solution to region limited problem
    Solves {X*} = arg min_{X} ||Af-b||^2 + mu ||Rf||_{l_1}
    --------------------------------------------------------------------------
    """
    oldcost = 0
    earray1 = []
    lam1 = 0.5 * mu1 * beta1
    lam2 = 0.5 * mu2 * beta2

    LamTV_1 = Lam1
    LamTV_2 = Lam2
    LamTV_3 = Lam3

    Lam4 = Lam4 + 1j * 1e-18
    eTV = 0.0
    eNN = 0.0

    shape_all_A = X.shape[0] * X.shape[1] * X.shape[2] * X.shape[2]
    shape_all_AH = X.shape[0] * X.shape[1] * X.shape[2]

    for i in range(0, Niter):
        resY = A(X) - b  # (A(X)和b都没错)
        resY_1D = np.reshape(np.transpose(resY, axes=(2, 3, 1, 0)), newshape=(shape_all_A, 1))
        eY = np.sum(np.abs(resY_1D) ** 2)

        resw = X - w
        resw_1D = np.reshape(np.transpose(resw, axes=(2, 1, 0)), newshape=(shape_all_AH, 1))
        eNN = lam1 * np.sum(np.abs(resw_1D) ** 2)
        Lam4_1D = np.reshape(np.transpose(Lam4, axes=(2, 1, 0)), (shape_all_AH, 1))
        eNN = eNN + np.squeeze(np.abs(mu1 * np.dot(np.transpose(np.conjugate(Lam4_1D)), resw_1D)))

        Dx_1, Dx_2, Dx_3 = D(X)  # (x, y, t)
        resTV_1 = tf.cast(Dx_1, tf.complex64) - tf.cast(Y1, tf.complex64)  # (x, y, t)
        resTV_2 = tf.cast(Dx_2, np.complex64) - tf.cast(Y2, tf.complex64)
        resTV_3 = tf.cast(Dx_3, np.complex64) - tf.cast(Y3, tf.complex64)

        LamTV1 = LamTV_1 + 1j * 1e-18  # (x, y, t)
        LamTV2 = LamTV_2 + 1j * 1e-18
        LamTV3 = LamTV_3 + 1j * 1e-18
        resTV1 = resTV_1  # (x, y, t)
        resTV2 = resTV_2
        resTV3 = resTV_3

        resTV1_1D = np.reshape(np.transpose(resTV1, axes=(2, 1, 0)), newshape=(shape_all_AH, 1))
        resTV2_1D = np.reshape(np.transpose(resTV2, axes=(2, 1, 0)), newshape=(shape_all_AH, 1))
        resTV3_1D = np.reshape(np.transpose(resTV3, axes=(2, 1, 0)), newshape=(shape_all_AH, 1))
        eTV = lam2 * (np.abs(np.squeeze(np.dot(np.transpose(np.conjugate(resTV1_1D)), resTV1_1D))) ** 2 +
                      np.abs(np.squeeze(np.dot(np.transpose(np.conjugate(resTV2_1D)), resTV2_1D))) ** 2 +
                      np.abs(np.squeeze(np.dot(np.transpose(np.conjugate(resTV3_1D)), resTV3_1D))) ** 2)

        LamTV1_1D = np.reshape(np.transpose(LamTV1, axes=(2, 1, 0)), newshape=(shape_all_AH, 1))
        LamTV2_1D = np.reshape(np.transpose(LamTV2, axes=(2, 1, 0)), newshape=(shape_all_AH, 1))
        LamTV3_1D = np.reshape(np.transpose(LamTV3, axes=(2, 1, 0)), newshape=(shape_all_AH, 1))
        eTV = eTV + mu2 * np.abs(np.conj(np.squeeze(np.dot(np.transpose(np.conjugate(LamTV1_1D)), resTV1_1D))) +
                                 np.conj(np.squeeze(np.dot(np.transpose(np.conjugate(LamTV2_1D)), resTV2_1D))) +
                                 np.conj(np.squeeze(np.dot(np.transpose(np.conjugate(LamTV3_1D)), resTV3_1D))))

        cost1 = eY + eNN + eTV  # scalar
        earray1.append(cost1)

        if len(earray1) > 1:
            oldcost = earray1[-2]
            if (np.abs(earray1[-1] - oldcost) / np.abs(earray1[-1])) < THRESHOLD:
                break

        # conjugate gradient direction
        # ------------------------------
        # gradient: gn

        gn = At(A(X) - b) + lam1 * (X - w) + lam2 * Dt(resTV_1, resTV_2, resTV_3)
        gn = 2 * gn + mu1 * Lam4 + mu2 * Dt(LamTV_1, LamTV_2, LamTV_3)

        # search direction: sn
        if i == 0:
            sn = gn
            oldgn = gn
        else:
            gn_1D = np.reshape(np.transpose(gn, axes=(2, 1, 0)), newshape=(shape_all_AH, 1))
            oldgn_1D = np.reshape(np.transpose(oldgn, axes=(2, 1, 0)), newshape=(shape_all_AH, 1))
            temp_1 = np.squeeze(np.dot(np.transpose(np.conjugate(gn_1D)), gn_1D))
            temp_2 = np.squeeze(np.dot(np.transpose(np.conjugate(oldgn_1D)), oldgn_1D))
            gamma = np.abs(np.sum(temp_1) / np.sum(temp_2))
            sn = gn + gamma * sn
            oldgn = gn

        # line search
        # -------------
        Asn = A(sn)
        Dsn_1, Dsn_2, Dsn_3 = D(sn)

        Asn_1D = np.reshape(np.transpose(Asn, axes=(2, 3, 1, 0)), newshape=(shape_all_A, 1))
        sn_1D = np.reshape(np.transpose(sn, axes=(2, 1, 0)), newshape=(shape_all_AH, 1))
        Lam4_1D = np.reshape(np.transpose(Lam4, axes=(2, 1, 0)), newshape=(shape_all_AH, 1))

        numer = np.squeeze(np.dot(np.transpose(np.conjugate(Asn_1D)), resY_1D)) \
                + lam1 * np.squeeze(np.dot(np.transpose(np.conjugate(sn_1D)), resw_1D)) \
                + 0.5 * mu1 * np.squeeze(np.dot(np.transpose(np.conjugate(sn_1D)), Lam4_1D))

        numer = numer \
                + lam2 * np.sum(np.conj(resTV_1) * Dsn_1) \
                + 0.5 * mu2 * np.sum(np.conj(LamTV_1) * Dsn_1)

        numer = numer \
                + lam2 * np.sum(np.conj(resTV_2) * Dsn_2) \
                + 0.5 * mu2 * np.sum(np.conj(LamTV_2) * Dsn_2)

        numer = numer \
                + lam2 * np.sum(np.conj(resTV_3) * Dsn_3) \
                + 0.5 * mu2 * np.sum(np.conj(LamTV_3) * Dsn_3)

        '''for index in range(0, 3):
            temp = index + 1
            numer = numer \
                    + lam2 * np.sum(np.conj(eval('resTV_%d' % temp)) * eval('Dsn_%d' % temp)) \
                    + 0.5 * mu2 * np.sum(np.conj(eval('LamTV_%d' % temp)) * eval('Dsn_%d' % temp))'''

        denom = np.squeeze(np.dot(np.transpose(np.conjugate(Asn_1D)), Asn_1D)) + lam1 * np.dot(np.transpose(np.conjugate(sn_1D)), sn_1D)

        denom = np.squeeze(denom + lam2 * np.sum(np.conj(Dsn_1) * Dsn_1))
        denom = np.squeeze(denom + lam2 * np.sum(np.conj(Dsn_2) * Dsn_2))
        denom = np.squeeze(denom + lam2 * np.sum(np.conj(Dsn_3) * Dsn_3))

        '''for index in range(0, 3):
            temp = index + 1
            denom = np.squeeze(denom + lam2 * np.sum(np.conj(eval('Dsn_%d' % temp)) * eval('Dsn_%d' % temp)))'''

        if denom < 1e-18:
            break

        alpha = -np.real(numer) / np.real(denom)

        # updating
        # -------------
        X = X + alpha * sn  # (x, y, t)

    return X, earray1

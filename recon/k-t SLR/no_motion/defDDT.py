import numpy as np
import tensorflow as tf


# forward and backward operator
class ForwardOp(tf.keras.layers.Layer):
    def __init__(self, step_size):
        super().__init__()
        self.step_size = step_size

    def call(self, U):
        # U: (x, y, t)
        xshift = np.zeros(shape=U.shape, dtype=np.complex64)
        xshift[:, 0:-1, :] = U[:, 1:, :]
        xshift[:, -1, :] = U[:, 0, :]
        DU_1 = xshift - U
        DU_1 = DU_1 / self.step_size[0]

        yshift = np.zeros(shape=U.shape, dtype=np.complex64)
        yshift[0:-1, :, :] = U[1:, :, :]
        yshift[-1, :, :] = U[0, :, :]
        DU_2 = yshift - U
        DU_2 = DU_2 / self.step_size[1]

        tshift = np.zeros(shape=U.shape, dtype=np.complex64)
        tshift[:, :, 0:-1] = U[:, :, 1:]
        tshift[:, :, -1] = U[:, :, 0]
        DU_3 = tshift - U
        DU_3 = DU_3 / self.step_size[2]

        DU_1 = tf.cast(DU_1, dtype=tf.complex64)
        DU_2 = tf.cast(DU_2, dtype=tf.complex64)
        DU_3 = tf.cast(DU_3, dtype=tf.complex64)
        return DU_1, DU_2, DU_3


class Dive(tf.keras.layers.Layer):
    def __init__(self, step_size):
        super().__init__()
        self.step_size = step_size

    def call(self, DU_1, DU_2, DU_3):
        X = DU_1
        Y = DU_2
        t = DU_3

        # Transpose of the forward finite difference operator
        xshift = np.zeros(shape=X.shape, dtype=np.complex64)
        xshift[:, 0:-1, :] = X[:, 1:, :]
        xshift[:, -1, :] = X[:, 0, :]
        tempx = -(xshift - X)
        diffX = tempx[:, 0:-1, :]

        DtXY = np.zeros(shape=X.shape, dtype=np.complex64)
        DtXY[:, 0, :] = X[:, -1, :] - X[:, 0, :]
        DtXY[:, 1:, :] = diffX
        DtXY = DtXY / self.step_size[0]

        yshift = np.zeros(shape=Y.shape, dtype=np.complex64)
        yshift[0:-1, :, :] = Y[1:, :, :]
        yshift[-1, :, :] = Y[0, :, :]
        tempy = -(yshift - Y)
        diffY = tempy[0:-1, :, :]

        uy = np.zeros(shape=Y.shape, dtype=np.complex64)
        uy[0, :, :] = Y[-1, :, :] - Y[0, :, :]
        uy[1:, :, :] = diffY
        DtXY = DtXY + uy / self.step_size[1]

        tshift = np.zeros(shape=t.shape, dtype=np.complex64)
        tshift[:, :, 0:-1] = t[:, :, 1:]
        tshift[:, :, -1] = t[:, :, 0]
        tempt = -(tshift - t)
        difft = tempt[:, :, 0:-1]

        temp = np.zeros(shape=t.shape, dtype=np.complex64)
        temp[:, :, 1:] = difft
        temp[:, :, 0] = t[:, :, -1] - t[:, :, 0]
        DtXY = DtXY + temp / self.step_size[2]

        return DtXY

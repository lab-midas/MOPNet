import merlintf
import tensorflow as tf
from tensorflow.signal import fft2d, ifft2d, ifftshift, fftshift
import numpy as np


class ForwardOp(tf.keras.layers.Layer):
    def __init__(self, mask):
        super().__init__()
        self.mask = np.transpose(mask, axes=(2, 0, 1))

    def call(self, image):
        # image: (x, y, t)
        # mask: (x, y, t)
        image = np.transpose(image, axes=(2, 0, 1))
        dtype = tf.math.real(image).dtype
        scale = tf.math.sqrt(tf.cast(tf.math.reduce_prod(tf.shape(image)[-2:]), dtype))
        image_fft = fft2d(image)
        scale = tf.cast(scale, dtype=tf.math.real(image_fft).dtype)
        kspace = merlintf.complex_scale(image_fft, 1/scale)
        masked_kspace = merlintf.complex_scale(kspace, self.mask)
        masked_kspace = np.transpose(masked_kspace, axes=(1, 2, 0))
        return masked_kspace


class AdjointOp(tf.keras.layers.Layer):
    def __init__(self, mask):
        super().__init__()
        self.mask = np.transpose(mask, axes=(2, 0, 1))

    def call(self, kspace):
        # kspace: (x, y, t)
        # mask: (x, y, t)
        kspace = np.transpose(kspace, axes=(2, 0, 1))
        masked_kspace = merlintf.complex_scale(kspace, self.mask)
        dtype = tf.math.real(masked_kspace).dtype
        scale = tf.math.sqrt(tf.cast(tf.math.reduce_prod(tf.shape(masked_kspace)[-2:]), dtype))
        image = merlintf.complex_scale(ifft2d(masked_kspace), scale)
        image = np.transpose(image, axes=(1, 2, 0))
        return image


class ForwardMotionOp(tf.keras.layers.Layer):
    def __init__(self):
        super().__init__()

    def call(self, image, mask):
        # image: (x, y, t)
        # mask: (x, y, t)
        mask = np.transpose(mask, axes=(2, 0, 1))
        image = np.transpose(image, axes=(2, 0, 1))
        dtype = tf.math.real(image).dtype
        scale = tf.math.sqrt(tf.cast(tf.math.reduce_prod(tf.shape(image)[-2:]), dtype))
        image_fft = fft2d(image)
        scale = tf.cast(scale, dtype=tf.math.real(image_fft).dtype)
        kspace = merlintf.complex_scale(image_fft, 1/scale)
        masked_kspace = merlintf.complex_scale(kspace, mask)
        masked_kspace = np.transpose(masked_kspace, axes=(1, 2, 0))
        return masked_kspace


class AdjointMotionOp(tf.keras.layers.Layer):
    def __init__(self, ):
        super().__init__()

    def call(self, kspace, mask):
        # kspace: (x, y, t)
        # mask: (x, y, t)
        mask = np.transpose(mask, axes=(2, 0, 1))
        kspace = np.transpose(kspace, axes=(2, 0, 1))
        masked_kspace = merlintf.complex_scale(kspace, mask)
        dtype = tf.math.real(masked_kspace).dtype
        scale = tf.math.sqrt(tf.cast(tf.math.reduce_prod(tf.shape(masked_kspace)[-2:]), dtype))
        image = merlintf.complex_scale(ifft2d(masked_kspace), scale)
        image = np.transpose(image, axes=(1, 2, 0))
        return image

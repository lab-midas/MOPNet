import merlinth
import numpy as np
import torch
from merlinth.layers.warp import WarpForward, WarpAdjoint
# torch.cuda.empty_cache()
import tensorflow as tf
#import optotf.keras.warp
#import merlintf
import tensorflow as tf
from tensorflow.signal import fft2d, ifft2d, ifftshift, fftshift

def complex_scale(x, scale):
    return tf.complex(tf.math.real(x) * scale, tf.math.imag(x) * scale)

#class WarpForward(tf.keras.layers.Layer):
#    def __init__(self):
#        super().__init__()
#        self.W = WarpForward(channel_last=False)
#
#    def call(self, x, u):
#        # we assume that the input does not have any channel dimension
#        # x [batch, frames, M, N]
#        # u [batch, frames, frames_all, M, N, 2]
#        out_shape = tf.shape(u)[:-1]
#        M, N = tf.shape(u)[-3:-1]
#        x = tf.repeat(tf.expand_dims(x, -3), repeats=tf.shape(u)[-4], axis=-3)
#        x = tf.reshape(x, (-1, 1, M, N)) # [batch, frames * frames_all, 1, M, N]
#        u = tf.reshape(u, (-1, M, N, 2)) # [batch, frames * frames_all, M, N, 2]
#        Wx = self.W(x, u)
#        return tf.reshape(Wx, out_shape)
#
#class WarpAdjoint(tf.keras.layers.Layer):
#    def __init__(self):
#        super().__init__()
#        self.WH = optotf.keras.warp.WarpTranspose(channel_last=False)
#
#    def call(self, x, u):
#        # we assume that the input does not have any channel dimension
#        # x [batch, frames, frames_all, M, N]
#        # u [batch, frames, frames_all, M, N, 2]
#        out_shape = tf.shape(u)[:-1]
#        M, N = tf.shape(u)[-3:-1]
#        x = tf.reshape(x, (-1, 1, M, N)) # [batch * frames * frames_all, 1, M, N]
#        u = tf.reshape(u, (-1, M, N, 2)) # [batch * frames * frames_all, M, N, 2]
#        x_warpT = self.WH(x, u, x)
#        x_warpT = tf.reshape(x_warpT, out_shape)
#        x_warpT = tf.math.reduce_sum(x_warpT, -3)
#        return x_warpT

class ForwardMotionOp(tf.keras.layers.Layer):
    def __init__(self, mask, flo):
        super().__init__()
        self.mask = np.transpose(mask, axes=(2, 0, 1))
        self.flo = torch.from_numpy(flo[None]).contiguous().cuda()
        self.W = WarpForward()

    def call(self, image):
        # image: (x, y, t)
        # mask: (x, y, t)
        dtype = tf.math.real(image).dtype
        scale = tf.math.sqrt(tf.cast(tf.math.reduce_prod(tf.shape(image)[-2:]), dtype))
        img_th = torch.from_numpy(np.copy(np.transpose(image, axes=(2, 0, 1)))[None]).cuda()
        image = self.W(img_th, self.flo)[0].cpu().detach().numpy()
        image_fft = fft2d(image)
        scale = tf.cast(scale, dtype=tf.math.real(image_fft).dtype)
        kspace = complex_scale(image_fft, 1 / scale)
        masked_kspace = complex_scale(kspace, self.mask)
        masked_kspace = np.transpose(masked_kspace, axes=(2, 3, 0, 1))
        return masked_kspace


class AdjointMotionOp(tf.keras.layers.Layer):
    def __init__(self, mask, flo):
        super().__init__()
        self.mask = np.transpose(mask, axes=(2, 0, 1))
        self.flo = torch.from_numpy(flo[None]).contiguous().cuda()
        self.WH = WarpAdjoint()

    def call(self, kspace):
        # kspace: (x, y, t)
        # mask: (x, y, t)
        kspace = np.transpose(kspace, axes=(2, 3, 0, 1))
        masked_kspace = complex_scale(kspace, self.mask)
        dtype = tf.math.real(masked_kspace).dtype
        scale = tf.math.sqrt(tf.cast(tf.math.reduce_prod(tf.shape(masked_kspace)[-2:]), dtype))
        image = torch.from_numpy(complex_scale(ifft2d(masked_kspace), scale).numpy()).cuda()
        image = self.WH(image[None], self.flo[None]).cpu().detach().numpy()[0, 0]
        #print(image.shape)
        image = np.transpose(image, axes=(1, 2, 0))
        return image



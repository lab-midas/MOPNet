import fhp3D_motion#, fhp3D
import defDDT
import numpy as np
import time
from givefastSVD import givefastSVD
import matplotlib.pyplot as plt
from minSNandTV_motion import minSNandTVMotion
from tensorflow.signal import fft2d, ifft2d, ifftshift, fftshift
import os
import h5py

os.environ['CUDA_VISIBLE_DEVICES'] = "0"
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"

# load fully-sampled image x

fname = 'Sub0106'
slidx = [5]
plot=True

norm_imgc = np.load('/home/studxusiy1/mr_recon/03_cine2dt/subj_dataset/preprocess/norm_img_%s.txt.npy' % fname).astype(np.complex64)
batch_imgc = norm_imgc[slidx]
x = np.squeeze(batch_imgc)
x = np.transpose(x, axes=(1, 2, 0))  # (x, y, t)

# plot ground truth
if plot:
    plt.title('Ground Truth')
    plt.imshow(np.abs(x[:, :, 12]), cmap='gray')
    plt.show()

n1, n2, n3 = x.shape

# load the undersampling mask
p = n2

# Call kt slr using augmented Lagrangian with continuation (refer: S.G.Lingala et al, ISBI 2011)
mu1 = 1e-9  # Regularization parameter for schatten p-norm
mu2 = 4e-7  # Reg. parameter for spatiotemporal TV norm * Note: temporal wt weighted 10 times higher than spatial weight
#p = 0.1  # The value of p in Schatten p-norm; p=0.1: non convex; p = 1: convex

R = 12
sd = 10
mask = np.loadtxt("/home/studxusiy1/mr_recon/masks/mask_VISTA_%dx%d_acc%d_%d.txt" % (p, 25, R, sd), dtype=int, delimiter=",")  # (ky, 25)
mask = np.expand_dims(mask, 0)  # (1, ky, 25)
mask = mask.astype(np.float64)
mask = mask.repeat(n1, axis=0)
mask = fftshift(mask, axes=(0, 1))

start = time.time()
flo = np.load(f'/home/raghoul1/Documents/GMA_results/VISTA/{fname}/trR1_teR1/flow_s{slidx[0]}.npy')
print(flo.shape)

# plot the mask
plt.title('mask')
plt.imshow(np.abs(mask[:, :, 0]), cmap='gray')
plt.show()

# Define the forward and backward operators A and Atranspose (At)
A_motion = fhp3D_motion.ForwardMotionOp(mask=mask, flo=flo)
At_motion = fhp3D_motion.AdjointMotionOp(mask=mask, flo=flo)

# Define the forward and backward gradient operators.
# This function has an option of changing the step sizes of the gradients along the x, y and t dimensions
# For ex: step_size = [1,1,0.303] implies Grad_x(U) = [U(x+1,y,t)-U(x,y,t)]/1,
# Grad_y(U) = [U(x,y+1,t)-U(x,y,t)]/1, Grad_t(U) = [U(x,y,t+1)-U(x,y,t)]/0.303
step_size = [1, 1, 0.303]
# step_size = [0.1, 0.1, 0.0303]
D = defDDT.ForwardOp(step_size=step_size)
Dt = defDDT.Dive(step_size=step_size)

# First guess, direct IFFT
b = A_motion(x)  # (x, y, t, t)
x_init = At_motion(b)  # (x, y, t, t)
# plot initial image
if plot:
    plt.title('init')
    plt.imshow(np.abs(x_init[:, :, 8]), cmap='gray')
    plt.show()

x_temp = np.transpose(x_init, axes=(1, 0, 2))
_, sq, _ = givefastSVD(np.reshape(x_temp, newshape=(n1*n2, n3)))  # find the singular values of the initial guess
# sq shape: (t, t)

beta1 = 1 / np.max(sq)  # The continuation parameter for low rank norm; initialize it as 1./max(singular value of x_init)
beta2 = 1 / np.max(np.abs(x_init))  # The continuation parameter for the TV norm; Initialize it as 1./max((x_init(:)))
beta1rate = 50  # The continuation parametr increment for low rank norm
beta2rate = 25  # similar increment for TV norm
outer_iter = 1  # no of outer iterations - INCREASE THIS TO BE CONSERVATIVE
inner_iter = 1  # no of inner iterations

Dfwd_1, Dfwd_2, Dfwd_3 = D(x_init)

Recon, cost = minSNandTVMotion(A_motion, At_motion, D, Dt, x_init, b, beta1, beta2, outer_iter=outer_iter, inner_iter=inner_iter)
end = time.time()
x_axes = list(range(1, len(cost)+1))
print('recon time:', end-start)
if plot:
# plot reconstruction image
    plt.xticks([])
    plt.yticks([])
    plt.title('Recon')
    plt.imshow(np.abs(Recon[:, :, 8]), cmap='gray')
    plt.axis('off')
    plt.show()

    # plot cost during training
    print('cost:', cost)
    plt.title('cost')
    plt.plot(x_axes, cost)
    plt.show()

    # plot error map
    processed_output_frame = (np.abs(Recon[:, :, 8]) - np.min(np.abs(Recon[:, :, 8]))) / (np.max(np.abs(Recon[:, :, 8]))-np.min(np.abs(Recon[:, :, 8])))
    processed_target_frame = (np.abs(x[:, :, 8])-np.min(np.abs(x[:, :, 8]))) / (np.max(np.abs(x[:, :,8]))-np.min(np.abs(x[:, :, 8])))
    err = np.abs(processed_output_frame - processed_target_frame)
    plt.xticks([])
    plt.yticks([])
    plt.imshow(err, vmin=-0.2, vmax=0.2, cmap= 'RdBu')
    plt.axis('off')
    plt.show()


# np.savez(f'/home/raghoul1/Documents/ISMRM_2024/Elastix/VISTA/{fname}/recon_R{R}.npz', recon=Recon)

#np.savez(f'/home/studghoul1/Documents/ISMRM_2024/LAPxNet/proposed/VISTA/{fname}_R{R}.npz',
#                  recon=Recon,
#                  GT=x)

# plot y-t plane image and error
'''i = n1 // 2 - 28
plt.xticks([])
plt.yticks([])
# plt.title('Recon')
plt.imshow(np.abs(Recon[i, :, :]), cmap='gray')
plt.axis('off')
plt.show()

processed_output_frame = np.abs(Recon[i, :, :]) / np.max(np.abs(Recon[i, :, :]))
processed_target_frame = np.abs(x[i, :, :]) / np.max(np.abs(x[i, :, :]))
err = np.abs(processed_output_frame - processed_target_frame)

plt.xticks([])
plt.yticks([])
plt.imshow(err, vmin=0, vmax=0.4, cmap='jet')
plt.axis('off')
plt.show()'''

import sys
import os
os.environ['CUDA_VISIBLE_DEVICES'] = "2"
sys.path.append("/home/raghoul1/MOPNet/src")
sys.path.append("/home/raghoul1/MOPNet/src/recon/k-t SLR/MoCo")
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import fhp3D_motion
import defDDT
from givefastSVD import givefastSVD
from minSNandTV_motion import minSNandTVMotion
import h5py
try:
    from merlinpy.datapipeline.sampling import  VISTA
    print('successfully imported MERLIN')
except:
    print('MERLIN package is not installed')

list_errors, list_ids = [], []
plot=False
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"

#%%
recon_save_dir = '/home/raghoul1/MOPNet/results/predictions/UKT/MOPNet/recon_v01'
df1 = pd.read_csv('/home/raghoul1/VideoFlow2/data/UKT/training2.csv')
df2 = pd.read_csv('/home/raghoul1/VideoFlow2/data/UKT/testing2.csv')
df = pd.concat((df1,df2))
subjects = df.subject.tolist()
print(subjects)
#subjects = ['Sub0127']#['Sub0128']
normalize = True
num_group_frames = 3
img_size = [224, 224]
sd = 1
R=16
print(len(subjects), f'R={R}')

mu1 = 1e-9  # Regularization parameter for schatten p-norm
mu2 = 4e-7  # Reg. parameter for spatiotemporal TV norm * Note: temporal wt weighted 10 times higher than spatial weight
sd = 1

#%%
for subject in tqdm(subjects):
    print(f'\n### predicting {subject} motion for R={R}')

    with h5py.File(f'/home/raghoul1/dataset/cine/h5/{subject}.h5', 'r') as f:
        norm_imgc = f['dImgC'][:].astype(np.complex64)

    os.makedirs(os.path.join(recon_save_dir, f'R{R}'), exist_ok=True)


    for z in range(norm_imgc.shape[0]):
        save_recon_path = os.path.join(recon_save_dir, f'R{R}', f'{subject}_slice{z}.npy')
        if not os.path.exists(save_recon_path):
            print(norm_imgc.shape[0])
            try:
                batch_imgc = norm_imgc[z]
                x = np.squeeze(batch_imgc)
                x = np.transpose(x, axes=(1, 2, 0))  # (x, y, t)
                n1, n2, n3 = x.shape
                NN = norm_imgc.shape[-1]

                if R!=1:
                    try:
                        mask =  np.loadtxt("/home/studxusiy1/mr_recon/masks/mask_VISTA_%dx%d_acc%d_%d.txt" % (NN, 25, R, sd), dtype=int,
                                       delimiter=",")
                    except:
                        mask = VISTA(dim=[NN, 1, norm_imgc.shape[1]], acc=R, sd=sd).generate_mask()
                        #mask = np.transpose(mask)

                else:
                    mask = np.ones((batch_imgc.shape[-2], batch_imgc.shape[-1]), dtype=np.float64)

                mask = np.expand_dims(mask, 0)  # (1, ky, 25)
                mask = mask.astype(np.float64)
                mask = mask.repeat(n1, axis=0)
                mask = np.fft.fftshift(mask, axes=(0, 1))

                flo = np.load(f'/home/raghoul1/MOPNet/results/predictions/UKT/MOPNet/motion/R1/{subject}_flo_slice{z}.npy')
                print('loaded flow shape ', flo.shape, 'image shape', x.shape, 'mask shape', mask.shape)
                # Define the forward and backward operators A and Atranspose (At)
                A_motion = fhp3D_motion.ForwardMotionOp(mask=mask, flo=flo)
                At_motion = fhp3D_motion.AdjointMotionOp(mask=mask, flo=flo)
                step_size = [1, 1, 0.303]
                D = defDDT.ForwardOp(step_size=step_size)
                Dt = defDDT.Dive(step_size=step_size)

                # First guess, direct IFFT
                b = A_motion(x)  # (x, y, t, t)
                x_init = At_motion(b)  # (x, y, t, t)
                x_temp = np.transpose(x_init, axes=(1, 0, 2))
                _, sq, _ = givefastSVD(np.reshape(x_temp, newshape=(n1 * n2, n3)))  # find the singular values of the initial guess
                # sq shape: (t, t)

                beta1 = 1 / np.max(
                    sq)  # The continuation parameter for low rank norm; initialize it as 1./max(singular value of x_init)
                beta2 = 1 / np.max(
                    np.abs(x_init))  # The continuation parameter for the TV norm; Initialize it as 1./max((x_init(:)))
                beta1rate = 50  # The continuation parametr increment for low rank norm
                beta2rate = 25  # similar increment for TV norm
                outer_iter = 5  # no of outer iterations - INCREASE THIS TO BE CONSERVATIVE
                inner_iter = 3  # no of inner iterations

                Dfwd_1, Dfwd_2, Dfwd_3 = D(x_init)
                recon, cost = minSNandTVMotion(A_motion, At_motion, D, Dt, x_init, b, beta1, beta2, outer_iter=outer_iter,
                                               inner_iter=inner_iter)

                recon = np.abs(recon)
                if plot:
                    plt.imshow(recon[:,:,12], cmap='gray')
                    plt.axis('off')
                    plt.show()
                np.save(save_recon_path, recon)
            except Exception as e:
                print(f'{subject}_zdim{z}', e)

                contains_nan = np.isnan(flo).any()
                print("Flo Contains NaN:", contains_nan)

                contains_nan = np.isnan(batch_imgc).any()
                print("img Contains NaN:", contains_nan)

                list_errors.append(e)
                list_ids.append(f'{subject}_zdim{z}')
        else:
            print(f'{subject}_zdim{z} R={R} already reconstructed')

print('R=', R)
print('\n\n')
print(list_ids)






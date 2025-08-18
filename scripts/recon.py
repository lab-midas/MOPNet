import os
import sys
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

# Custom modules for motion and reconstruction from the recon directory
import fhp3D_motion
import defDDT
from givefastSVD import givefastSVD
from minSNandTV_motion import minSNandTVMotion

# Attempt to import MERLIN package
try:
    from merlinpy.datapipeline.sampling import VISTA
    print('Successfully imported MERLIN')
except ImportError:
    print('MERLIN package is not installed')

# Set environment variable for debugging CUDA operations
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"

# Initialize error tracking
list_errors, list_ids = [], []

# Toggle for visualization
plot = False

# === Parameters ===
recon_save_dir = 'recon/save/dir'  # Directory to save reconstructions
csv_file_path = 'dir/csv/subjects/file.csv'  # CSV file with subject list
normalize = True  # Flag to normalize images
num_group_frames = 3
img_size = [224, 224]
sd = 1
R = 16  # Acceleration factor

# Regularization parameters
mu1 = 1e-9  # Low-rank (Schatten p-norm)
mu2 = 4e-7  # Spatiotemporal TV norm (temporal weight 10x spatial)
print(f'Number of subjects and R={R}')

# === Load subject list ===
df = pd.read_csv(csv_file_path)
subjects = df.subject.tolist()

# === Reconstruction loop ===
for subject in tqdm(subjects, desc='Subjects'):
    print(f'\n### Predicting motion for subject {subject}, R={R}')

    # Load complex image data
    h5_file_path = f'data/dir/{subject}.h5'
    with h5py.File(h5_file_path, 'r') as f:
        norm_imgc = f['dImgC'][:].astype(np.complex64)

    # Ensure reconstruction save directory exists
    os.makedirs(os.path.join(recon_save_dir, f'R{R}'), exist_ok=True)

    # Loop through each slice
    for z in range(norm_imgc.shape[0]):
        save_recon_path = os.path.join(recon_save_dir, f'R{R}', f'{subject}_slice{z}.npy')

        # Skip if already reconstructed
        if os.path.exists(save_recon_path):
            print(f'{subject}_slice{z} R={R} already reconstructed')
            continue

        try:
            # Extract and reshape slice
            batch_imgc = norm_imgc[z]
            x = np.squeeze(batch_imgc)
            x = np.transpose(x, axes=(1, 2, 0))  # Shape: (x, y, t)
            n1, n2, n3 = x.shape
            NN = norm_imgc.shape[-1]

            # Load or generate sampling mask
            if R != 1:
                try:
                    mask = np.loadtxt("mask/dir/if/exists.txt" % (NN, 25, R, sd), dtype=int, delimiter=",")
                except:
                    mask = VISTA(dim=[NN, 1, norm_imgc.shape[1]], acc=R, sd=sd).generate_mask()
            else:
                mask = np.ones((batch_imgc.shape[-2], batch_imgc.shape[-1]), dtype=np.float64)

            mask = np.expand_dims(mask, 0)  # Shape: (1, ky, 25)
            mask = mask.astype(np.float64)
            mask = mask.repeat(n1, axis=0)
            mask = np.fft.fftshift(mask, axes=(0, 1))

            # Load optical flow estimation
            flo_path = f'flo/estimation/dir/from/MOPNet/R{R}/{subject}_flo_slice{z}.npy'
            flo = np.load(flo_path)
            print(f'Loaded flow: {flo.shape}, Image: {x.shape}, Mask: {mask.shape}')

            # Define forward and adjoint motion operators
            A_motion = fhp3D_motion.ForwardMotionOp(mask=mask, flo=flo)
            At_motion = fhp3D_motion.AdjointMotionOp(mask=mask, flo=flo)

            # Define derivative operators for TV
            step_size = [1, 1, 0.303]
            D = defDDT.ForwardOp(step_size=step_size)
            Dt = defDDT.Dive(step_size=step_size)

            # Initial guess using direct IFFT
            b = A_motion(x)
            x_init = At_motion(b)
            x_temp = np.transpose(x_init, axes=(1, 0, 2))

            # Compute singular values for low-rank initialization
            _, sq, _ = givefastSVD(np.reshape(x_temp, newshape=(n1 * n2, n3)))
            beta1 = 1 / np.max(sq)
            beta2 = 1 / np.max(np.abs(x_init))
            beta1rate = 50
            beta2rate = 25
            outer_iter = 5
            inner_iter = 3

            # Run motion-constrained reconstruction
            recon, cost = minSNandTVMotion(
                A_motion, At_motion, D, Dt, x_init, b, beta1, beta2,
                outer_iter=outer_iter, inner_iter=inner_iter
            )

            # Save magnitude of reconstruction
            recon = np.abs(recon)
            if plot:
                plt.imshow(recon[:, :, n3//2], cmap='gray')
                plt.axis('off')
                plt.show()

            np.save(save_recon_path, recon)

        except Exception as e:
            print(f'Error reconstructing {subject}_slice{z}: {e}')
            print("Flo contains NaN:", np.isnan(flo).any())
            print("Image contains NaN:", np.isnan(batch_imgc).any())
            list_errors.append(e)
            list_ids.append(f'{subject}_slice{z}')

# === Summary ===
print('Reconstruction completed for R=', R)
print('Errors occurred in the following slices:')
print(list_ids)

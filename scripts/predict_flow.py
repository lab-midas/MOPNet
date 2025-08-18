import os
import glob
import json
import h5py
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# Import project-specific modules
from models.MoPSegNet import Joint_MOPSegNet
from data.utils import crop, img_preprocessing_batch, get_neighboring_frames
# import flow_vis  # Ensure this is imported for visualization

# Ensure reproducible CUDA behavior
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"

# =======================
# User-defined paths
# =======================
FLO_SAVE_DIR = "dir/MOPNet/motion_v02"  # Directory to save predicted motion fields
CKPT_PATH = "MOPNet/logs/fm_seg/last.pth"  # Path to trained model checkpoint
RECON_SAVE_DIR = "recon/save/dir"  # Directory to save reconstructions
CSV_FILE_PATH = "dir/csv/subjects/file.csv"  # CSV file containing subject IDs
JSON_CONFIG_PATH = "configs/train_registration_only_accelerated_data.json"  # Model configuration file
DATA_H5_DIR = "dir/dataset/cine/h5"
PREV_RECON_DIR = "dir/recon"

# =======================
# Parameters
# =======================
R_list = [24]  # List of acceleration factors
normalize = True
num_group_frames = 3
img_size = [224, 224]  # Target image size for preprocessing
sd = 1  # Not currently used in this script

# =======================
# Utility functions
# =======================
def generate_lists(t1, t2, n=25):
    """Generate frame indices for motion prediction context."""
    def get_wrapped_index(i):
        return i % n

    f0 = [get_wrapped_index(t1 - 3), get_wrapped_index(t1 - 2), get_wrapped_index(t1 - 1)]
    f1 = [get_wrapped_index(t1 - 1), get_wrapped_index(t1), get_wrapped_index(t1 + 1)]
    f2 = [get_wrapped_index(t1 + 1), get_wrapped_index(t2), get_wrapped_index(t2 + 1)]
    return np.array(f0), np.array(f1), np.array(f2)

# =======================
# Load subject list
# =======================
df = pd.read_csv(CSV_FILE_PATH)
subjects = df.subject.tolist()
print(f"Loaded {len(subjects)} subjects from CSV.")

# =======================
# Load model
# =======================
with open(JSON_CONFIG_PATH, 'r') as file:
    config = json.load(file)

model = Joint_MOPSegNet(config["model"])
checkpoint = torch.load(CKPT_PATH)
model.load_state_dict(checkpoint['state_dict'])
model.cuda()
model.eval()  # Set model to evaluation mode

# =======================
# Main loop over R values and subjects
# =======================
for R in R_list:
    print(f"\nStarting processing for R = {R}")

    for subject in tqdm(subjects, desc="Subjects"):

        print(f"\n### Predicting motion for subject: {subject}")

        # Load normalized images depending on R
        if R == 1:
            h5_path = os.path.join(DATA_H5_DIR, f"{subject}.h5")
            with h5py.File(h5_path, 'r') as f:
                norm_imgc = np.abs(f['dImgC'][:]).astype(np.float32)
        else:
            recon_files = sorted(glob.glob(os.path.join(PREV_RECON_DIR, f"R{R}", f"{subject}_slice*.npy")))
            norm_imgc = [np.load(f) for f in recon_files]
            norm_imgc = np.transpose(np.stack(norm_imgc), (0, 3, 1, 2)).astype(np.float32)

        print(f"Loaded data for {subject}, shape: {norm_imgc.shape}")
        n_slices, n_frames, MM, NN = norm_imgc.shape
        data = np.abs(norm_imgc)

        # Prepare output array for motion fields
        flo_out = np.zeros((n_slices, n_frames, n_frames, MM, NN, 2), dtype=np.float32)

        # Create directory for saving predicted flows
        if FLO_SAVE_DIR:
            os.makedirs(os.path.join(FLO_SAVE_DIR, f"R{R}", subject), exist_ok=True)

        # =======================
        # Loop over frame pairs
        # =======================
        for f1 in tqdm(range(n_frames), desc="Frames"):
            for f2 in range(n_frames):
                if f1 == f2:
                    continue

                # Generate context frame indices
                t0, t1, t2 = generate_lists(f1, f2)

                # Preprocess reference, forward, and backward motion images
                ref = img_preprocessing_batch(data[:, t1], num_group_frames, img_size, normalize)
                fwd_mov = img_preprocessing_batch(data[:, t2], num_group_frames, img_size, normalize)
                bwd_mov = img_preprocessing_batch(data[:, t0], num_group_frames, img_size, normalize)

                # Build neighboring frame context
                idx1, idx2 = get_neighboring_frames(n_frames, t2)
                context = np.stack([
                    img_preprocessing_batch(data[:, idx1], num_group_frames, img_size, normalize),
                    img_preprocessing_batch(data[:, t1], num_group_frames, img_size, normalize),
                    img_preprocessing_batch(data[:, idx2], num_group_frames, img_size, normalize)
                ], axis=0)

                # Convert to torch tensors and move to GPU
                with torch.no_grad():
                    ref_th = torch.from_numpy(ref[:, :, None]).float().cuda()
                    fwd_mov_th = torch.from_numpy(fwd_mov[:, :, None]).float().cuda()
                    bwd_mov_th = torch.from_numpy(bwd_mov[:, :, None]).float().cuda()
                    context_th = torch.from_numpy(context).float().cuda()

                    # Predict motion using the model
                    flow_predictions, *_ = model(ref_th, fwd_mov_th, bwd_mov_th, context_th, test_mode=True)

                # Rearrange dimensions for saving
                flo = np.transpose(flow_predictions.cpu().numpy(), (0, 1, 2, 4, 5, 3))[:, 1, 0]

                # Crop predicted flows to original image size
                flo_cropped = np.stack([crop(flo[s], (MM, NN, 2)) for s in range(n_slices)])

                # Optionally visualize (requires flow_vis)
                # plt.imshow(flow_vis.flow_to_color(flo_cropped))
                # plt.show()

                # Store predicted flows
                flo_out[:, f1, f2] = flo_cropped

        # Save predicted flows per slice
        if FLO_SAVE_DIR:
            for z in range(n_slices):
                save_flo_path = os.path.join(FLO_SAVE_DIR, f"R{R}", subject, f"{subject}_flo_slice{z}.npy")
                np.save(save_flo_path, flo_out[z])

print("Motion prediction complete.")

import sys
import os
import h5py
#os.environ['CUDA_VISIBLE_DEVICES'] = "3"
sys.path.append("/home/raghoul1/MOPNet/src")
import numpy as np
import pandas as pd
import torch
import flow_vis
import json
import glob
import matplotlib as plt
from models.MoPSegNet import Joint_MOPSegNet
from data.utils import crop, img_preprocessing_batch, get_neighboring_frames
from tqdm import tqdm
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"


def generate_lists(t1, t2, n=25):
    def get_wrapped_index(i):
        return i % n

    f0 = [get_wrapped_index(t1 - 3), get_wrapped_index(t1 - 2), get_wrapped_index(t1 - 1)]
    f1 = [get_wrapped_index(t1-1), get_wrapped_index(t1), get_wrapped_index(t1 + 1)]
    f2 = [get_wrapped_index(t1+1), get_wrapped_index(t2), get_wrapped_index(t2+1)]

    return np.array(f0), np.array(f1), np.array(f2)


#%%
flo_save_dir = '/home/raghoul1/MOPNet/results/predictions/UKT/MOPNet/motion_v02'
ckpt_path = "/home/raghoul1/MOPNet/logs/UKT_R24_cv1_no_denoiser_lr5e5_reg_1e3/fm_seg/last.pth"
#ckpt_path = "/home/raghoul1/VideoFlow2/checkpoints/UKT/UKT_all_data_recon_R20_fm_reg/checkpoint-epoch9-iter9999.pth"
df1 = pd.read_csv('/home/raghoul1/VideoFlow2/data/UKT/training2.csv')
df2 = pd.read_csv('/home/raghoul1/VideoFlow2/data/UKT/testing2.csv')
df = pd.concat((df1,df2))
subjects = df.subject.tolist()

#subjects = ['Sub0100']
print(len(subjects))
R_list=[24]
normalize = True
num_group_frames = 3
img_size = [224, 224]
sd = 1
json_file_path = f"/home/raghoul1/MOPNet/src/configs/train_reg_acc.json"
with open(json_file_path, 'r') as file:
    config = json.load(file)
model = Joint_MOPSegNet(config["model"])
checkpoint = torch.load(ckpt_path)
state_dict = checkpoint['state_dict']
model.load_state_dict(state_dict)
model.cuda()
#%%
for R in R_list:
    print('\n starting R ', R)
    for subject in tqdm(subjects):
        print(f'\n### predicting {subject} motion')
        if R==1:
            with h5py.File(f'/home/raghoul1/dataset/cine/h5/{subject}.h5', 'r') as f:
                norm_imgc = np.abs(f['dImgC'][:]).astype(np.float32)
        else:
            n_slices = len(glob.glob(f'/home/raghoul1/MOPNet/results/predictions/UKT/MOPNet/recon_v01/R{R}/{subject}_slice*.npy'))
            norm_imgc = [np.load(f'/home/raghoul1/MOPNet/results/predictions/UKT/MOPNet/recon_v01/R{R}/{subject}_slice{ix}.npy') for ix in range(n_slices)]
            norm_imgc = np.transpose(np.stack(norm_imgc), (0, 3, 1, 2)).astype(np.float32)
        print('loaded data R=', R, 'for ', subject, 'shape ', norm_imgc.shape)
        n_slices, n_frames, MM, NN = norm_imgc.shape
        #es_index = int(df[df['subject'] == subject]['ES'].iloc[0])
        #ed_index = int(df[df['subject'] == subject]['ED'].iloc[0])

        data= np.abs(norm_imgc)
        flo_out = np.zeros((n_slices,n_frames, n_frames, MM, NN, 2), dtype=np.float32)
        if flo_save_dir:
            os.makedirs(os.path.join(flo_save_dir, f'R{R}', subject), exist_ok=True)

        for f1 in tqdm(range(n_frames)):
                for f2 in range(n_frames):
                    if f1!=f2:
                         t0, t1, t2 = generate_lists(f1, f2)
                         #idx=0 if f1 < f2 else 1
                         ref = img_preprocessing_batch(data[:,t1], num_group_frames, img_size, normalize)
                         fwd_mov = img_preprocessing_batch(data[:,t2], num_group_frames, img_size, normalize)
                         bwd_mov = img_preprocessing_batch(data[:,t0], num_group_frames, img_size, normalize)

                         idx1 , idx2 = get_neighboring_frames(n_frames, t2)
                         context = np.stack((img_preprocessing_batch(data[:,idx1], num_group_frames, img_size, normalize),
                                                     img_preprocessing_batch(data[:,t1], num_group_frames, img_size, normalize),
                                                     img_preprocessing_batch(data[:,idx2], num_group_frames, img_size, normalize)), axis=0)
                         with torch.no_grad():
                             ref_th = torch.from_numpy(ref[:,:,None]).float().cuda()
                             fwd_mov_th = torch.from_numpy(fwd_mov[:,:,None]).float().cuda()
                             bwd_mov_th = torch.from_numpy(bwd_mov[:,:,None]).float().cuda()
                             context_th = torch.from_numpy(context).float().cuda()

                             flow_predictions, _, _, _, _, _ = model(ref_th, fwd_mov_th, bwd_mov_th, context_th, test_mode=True)

                         #print(flow_predictions.shape)

                         flo = np.transpose(flow_predictions.cpu().detach().numpy(),(0,1,2,4,5,3))[:,1,0] # 2:final / idx:fwd or bwd
                         #print(flo.shape)
                         del(flow_predictions)

                         flo_cropped = np.stack([crop(flo[s], (MM, NN,2)) for s in range(n_slices)])
                         #print(flo_cropped.shape)
                         plt.imshow(flow_vis.flow_to_color(flo_cropped))  # , alpha=0.2)
                         plt.show()
                         
                         plt.imshow(flow_vis.flow_to_color(np.load(f'/home/raghoul1/Documents/GMA_results/VISTA/{subject}/trR1_teR1/flow_s{z}.npy')[es_index, ed_index]))  # , alpha=0.2)
                         plt.show()
                         #if np.isnan(flo_cropped).any():
                         #    print(np.min(ref), np.max(ref))
                         flo_out[:,f1,f2] = flo_cropped
        #if flo_save_dir:
        #    for z in range(n_slices):
        #        save_flo_path = os.path.join(flo_save_dir, f'R{R}', subject, f'{subject}_flo_slice{z}.npy')
        #        np.save(save_flo_path, flo_out[z])


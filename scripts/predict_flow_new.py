
import sys
import os
import h5py
import nibabel as nib
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import json

sys.path.append("/home/students/studpradh1/Code/MOPNet_final/")

from models.MoPSegNet import Joint_MOPSegNet
from data.utils import crop, img_preprocessing_batch, get_neighboring_frames
from tqdm import tqdm
from data.data_loader_feature_extraction import params
# from eval.strain import get_subjects_csv


def generate_lists(t1, t2, n):
    def get_wrapped_index(i):
        ''' wraps the index in a circular manner'''
        return i % n

    f0 = [get_wrapped_index(t1 - 3), get_wrapped_index(t1 - 2), get_wrapped_index(t1 - 1)] # backward seq.
    f1 = [get_wrapped_index(t1-1), get_wrapped_index(t1), get_wrapped_index(t1 + 1)] # reference seq.
    f2 = [get_wrapped_index(t1+1), get_wrapped_index(t2), get_wrapped_index(t2 + 1)] # forward seq.

    return np.array(f0), np.array(f1), np.array(f2)

def calc_flow_fields_frames(model, data, n_slices, n_frames, MM, NN, num_group_frames, img_size, normalize, idx=0, f2=None, ft=0, fgn=1):
    try:
        flo_out = np.zeros((n_slices, n_frames, MM, NN, 2), dtype=np.float32)  # Slc x Tf x MM x NN x 2
          
        for f1 in tqdm(range(n_frames)):  # all frames (tf1=all frames, tf2=ED)
            if f2 is not None:  # this is ED frame
                print(f"executing for frames F1:{f1}, F2:{f2}")
                if f1 != f2:  # ideally ES & ED should not be same anyway
                    t0, t1, t2 = generate_lists(f1, f2, n_frames) # returns array of index of frames, each of t0,t1,t2 is an array of 3 indices
                    # image pre-process: only zpads and crops the input raw image to required model img dimensions for each of group of frames, slice by slice, then stacks them
                    ref = img_preprocessing_batch(data[:,t1], num_group_frames, img_size, normalize)
                    fwd_mov = img_preprocessing_batch(data[:,t2], num_group_frames, img_size, normalize)
                    bwd_mov = img_preprocessing_batch(data[:,t0], num_group_frames, img_size, normalize)
                                    
                    idx1 , idx2 = get_neighboring_frames(n_frames, t2)
                    context = np.stack((img_preprocessing_batch(data[:,idx1], num_group_frames, img_size, normalize),
                                        img_preprocessing_batch(data[:,t1], num_group_frames, img_size, normalize),
                                        img_preprocessing_batch(data[:,idx2], num_group_frames, img_size, normalize)), axis=0)
                    # print("after context")
                    with torch.no_grad():
                        ref_th = torch.from_numpy(ref[:,:,None]).float().cuda() # (Slc x num_group_frames x 1 x MM x NN)
                        fwd_mov_th = torch.from_numpy(fwd_mov[:,:,None]).float().cuda() # (Slc x num_group_frames x 1 x MM x NN)
                        bwd_mov_th = torch.from_numpy(bwd_mov[:,:,None]).float().cuda() # (Slc x num_group_frames x 1 x MM x NN)
                        context_th = torch.from_numpy(context).float().cuda()

                        flow_predictions, _, _, _, _, _ = model(ref_th, fwd_mov_th, bwd_mov_th, context_th, test_mode=True)
                        # flow_predictions >>> (Slc x num_group_frames x 2 x 2 x MM x NN)

                        flo_fwd = np.transpose(flow_predictions.cpu().detach().numpy(),(0,1,2,4,5,3))[:,fgn,idx] # 1: reference frame,  idx:fwd flow
                        flo_bwd = np.transpose(flow_predictions.cpu().detach().numpy(),(0,1,2,4,5,3))[:,fgn,1-idx] # 1: reference frame,  1-idx:bwd flow
                        
                        # check for which flow_type is selected
                        if ft == 0:  # fwd flow
                            flo = flo_fwd  # (Slc x Tf x MM x NN x 2)
                            print("flow_type: Forward")
                        elif ft == 1:  # bwd flow
                            flo = flo_bwd  # (Slc x Tf x MM x NN x 2)
                            print("flow_type: Backward")
                        
                        # flo after transpose: (Slc x num_group_frames x 2{fwd, bwd flow} x MM x NN x 2{u,v fields}) , we select reference frame 1,
                        # print("flo.shape >>", flo.shape) # (Slc x MM x NN x 2)
                        del(flow_predictions)
                        
                        # crop, resize, stack the flow fields for all slices in a image
                        flo_cropped = np.stack([crop(flo[s], (MM, NN,2)) for s in range(n_slices)])
                        print("flo_cropped.shape >>",flo_cropped.shape) # (Slc x MM x NN x 2)
                        flo_out[:,f1] = flo_cropped  # Flo_out shape (slc x tf x MM x NN x 2), flo_cropped # (Slc x MM x NN x 2)
                        
        print("flo_out.shape >>", flo_out.shape)
        return flo_out  # final output shape: (slc x MM x NN x 2) 
    except Exception as e:
        print(f"Error in calc_flow_fields_frames: {e}")
        return None
    
def calc_flow_fields_es(model, data, n_slices, n_frames, MM, NN, num_group_frames, img_size, normalize, idx=0, f1=None, f2=None, ft=0, fgn=1):
    # flo_out_fwd = np.zeros((n_slices, MM, NN, 2), dtype=np.float32)  # Slc x MM x NN x 2
    # flo_out_bwd = np.zeros((n_slices, MM, NN, 2), dtype=np.float32)  # Slc x MM x NN x 2
    try:
        if f1 is not None:  # this is ED frame
            if f2 is not None: # this is ES frame
                print(f"executing for frames F1:{f1}, F2:{f2}")
                if f1 != f2:  # ideally ES & ED should not be same anyway
                    t0, t1, t2 = generate_lists(f1, f2, n_frames) # returns array of index of frames, each of t0,t1,t2 is an array of 3 indices
                    # image pre-process: only zpads and crops the input raw image to required model img dimensions for each of group of frames, slice by slice, then stacks them
                    ref = img_preprocessing_batch(data[:,t1], num_group_frames, img_size, normalize)
                    fwd_mov = img_preprocessing_batch(data[:,t2], num_group_frames, img_size, normalize)
                    bwd_mov = img_preprocessing_batch(data[:,t0], num_group_frames, img_size, normalize)
                                    
                    idx1 , idx2 = get_neighboring_frames(n_frames, t2)
                    context = np.stack((img_preprocessing_batch(data[:,idx1], num_group_frames, img_size, normalize),
                                        img_preprocessing_batch(data[:,t1], num_group_frames, img_size, normalize),
                                        img_preprocessing_batch(data[:,idx2], num_group_frames, img_size, normalize)), axis=0)
                    # print("after context")
                    with torch.no_grad():
                        ref_th = torch.from_numpy(ref[:,:,None]).float().cuda() # (Slc x num_group_frames x 1 x MM x NN)
                        fwd_mov_th = torch.from_numpy(fwd_mov[:,:,None]).float().cuda() # (Slc x num_group_frames x 1 x MM x NN)
                        bwd_mov_th = torch.from_numpy(bwd_mov[:,:,None]).float().cuda() # (Slc x num_group_frames x 1 x MM x NN)
                        context_th = torch.from_numpy(context).float().cuda()

                        flow_predictions, _, _, _, _, _ = model(ref_th, fwd_mov_th, bwd_mov_th, context_th, test_mode=True)
                        # flow_predictions >>> (Slc x num_group_frames x 2 x 2 x MM x NN)
                        
                        print("flow_group_num:", fgn)
                        # flo after transpose: (Slc x num_group_frames x 2{fwd, bwd flow} x MM x NN x 2{u,v fields}) , we select reference frame 1,
                        flo_fwd = np.transpose(flow_predictions.cpu().detach().numpy(),(0,1,2,4,5,3))[:,fgn,idx] # 1: reference frame,  idx:fwd flow
                        flo_bwd = np.transpose(flow_predictions.cpu().detach().numpy(),(0,1,2,4,5,3))[:,fgn,1-idx] # 1: reference frame,  1-idx:bwd flow
                    
                        # check for which flow_type is selected
                        if ft == 0:  # fwd flow
                            flo = flo_fwd  # (Slc x MM x NN x 2)
                            print("flow_type: Forward")
                        elif ft == 1:  # bwd flow
                            flo = flo_bwd  # (Slc x MM x NN x 2)
                            print("flow_type: Backward")
                        
                        del(flow_predictions)
                        
                        # crop, resize, stack the flow fields for all slices in a image
                        flo_cropped = np.stack([crop(flo[s], (MM, NN,2)) for s in range(n_slices)])
                        flo_out = flo_cropped # (Slc x MM x NN x 2)
                                            
                        # flo_cropped_fwd = np.stack([crop(flo_fwd[s], (MM, NN,2)) for s in range(n_slices)])
                        # flo_cropped_bwd = np.stack([crop(flo_bwd[s], (MM, NN,2)) for s in range(n_slices)])
                        # print("flo_cropped_fwd.shape >>",flo_cropped_fwd.shape) # (Slc x MM x NN x 2)
                        # print("flo_cropped_bwd.shape >>",flo_cropped_bwd.shape) # (Slc x MM x NN x 2)            
                        # flo_out_fwd = flo_cropped_fwd  # shape: (slc x tf x MM x NN x 2)
                        # flo_out_bwd = flo_cropped_bwd
                        # return flo_out_fwd, flo_out_bwd  # final output shape: (slc x MM x NN x 2) 
                        print("flo_out.shape >>",flo_out.shape) # (Slc x MM x NN x 2)
                        return flo_out  # final output shape: (slc x MM x NN x 2)
    except Exception as e:
        print(f"Error in calc_flow_fields_es: {e}")
        return None

def fetch_flow_fields(sub_id, database, flow_type = 0, flow_grp_num = 1, phase="es", R=1, ED=None, ES=None, save_flo=False):
    print(f"Getting Motion-Flow Fields for {database} Data")
    img_dir_path = params["database_paths"][f"{database.lower()}_data_path_raw"]
    
    normalize = True
    num_group_frames = params["model_configs"]["num_group_frames"]  # 3
    img_size = params["model_configs"]["img_size"]  # [224, 224]

    with open(params["model_configs"]["model_config_json_path"], 'r') as file:
        config = json.load(file)

    model = Joint_MOPSegNet(config["model"])
    checkpoint = torch.load(params["model_configs"]["ckpt_path"])
    state_dict = checkpoint['state_dict']
    model.load_state_dict(state_dict)
    model.cuda()
    
    subject_id = sub_id + "_sa.nii.gz"   # sub_id: "1001128_2" or "100003_Cine-SSFP-SAX", subject_id: "1001128_2_sa.nii.gz" or "100003_Cine-SSFP-SAX_sa.nii.gz"
    subject_name = sub_id  # subject_name: "1001128_2" or "100003_Cine-SSFP-SAX"
    try: 
        print(f'\n### predicting {subject_id} motion')
        if R==1:
            norm_imgc = ''
            # nako data >> 256 x 256 x 12 x 25
            # ukbb data >> 210 x 208 x 11 x 50
            img_path = os.path.join(img_dir_path, subject_id)  # raw image path
            norm_imgc = np.abs(nib.load(img_path).get_fdata()).astype(np.float32)
            norm_imgc = np.transpose(norm_imgc, (2, 3, 0, 1))
                
            print('loaded data R=', R, 'for ', subject_name, 'shape ', norm_imgc.shape)
            n_slices, n_frames, MM, NN = norm_imgc.shape
            # print(f"n_slices: {n_slices}, n_frames: {n_frames}, MM: {MM}, NN: {NN}")

            data = np.abs(norm_imgc)  # 4D data (Slc x tf x MM x NN)
                
            # Flowfield calculations from model, once for each phase ED & ES
            # idx will decide the flow direction, fwd or bwd, idx =0 for fwd, 1 for bwd
            idx=0 if ED < ES else 1  # ED < ES means we move from ED to ES, so fwd flow(idx=0), else bwd flow(idx=1)
            print(f"ED: {ED}, ES: {ES}, idx: {idx}")
            
            # decide the flow type (always go from ED to ES) i.e strain = 0 at ED but NOT at ES
            flow_type = 0 if ED < ES else 1  # so we always go from ED >> ES, and save the flow in that direction
            
            if phase == "es":
                flo_out = calc_flow_fields_es(model, data, n_slices, n_frames, MM, NN, num_group_frames, img_size, normalize, 
                           idx, f1=ES, f2=ED, ft=flow_type, fgn=flow_grp_num) # (slc x MM x NN x 2)
            else:
                flo_out = calc_flow_fields_frames(model, data, n_slices, n_frames, MM, NN, num_group_frames, img_size, normalize, 
                               idx, f2=ED, ft=flow_type, fgn=flow_grp_num) # (slc x Tf x MM x NN x 2)
                
            make_dir_path = os.path.join(params["save_path"], params["model_configs"]["flo_save_dir"], f'{database.lower()}', f'R{R}', subject_name)
            if save_flo:
                os.makedirs(make_dir_path, exist_ok=True)
                save_flo_path = os.path.join(make_dir_path, f'{subject_name}_flo.npz')
                flo_out_save = flo_out.astype(np.float32)
                flo_dict = {f"flo_{phase}": flo_out_save}
                np.savez_compressed(save_flo_path, **flo_dict)  # save the flow-fields forward
                print(f"flow-fields saved for {subject_name}, COMPLETE")
            return flo_out  # final output shape: 
    except Exception as e:
        print(f"Error in fetch_flow_fields for {subject_name}: {e}")
        return None

def extract_flow_fields(img_dir_path, R_list, database, save=False, flow_type = 0, flow_grp_num = 1, phase="es"):
    """
    Extracts flow fields for the given database. Flow fields can be calculated for 1 single cardic phase or all phases with respect to ED.
    Args:
        img_dir_path (str): Path to the directory containing the raw images, mentioned in the params file.
        R_list (list): List of R values to process (R=1)
        database (str): Name of the database (e.g., "NAKO", "UKBB").
        flow_type (str): Type of flow to extract (0: forward or 1: backward).
        flow_grp_num (int): Which group (bwd:0, fwd:2 or ref:2) to consider for flow extraction. Default is ref:1
        phase (str): Phase to extract flow for. "es" or "all". Default is "es". For es only ES phase is considered, for all all phases are considered.
    """
    
    print(f"Extracting Motion-Flow Fields for {database} Data")
    
    normalize = True
    num_group_frames = params["model_configs"]["num_group_frames"]  # 3
    img_size = params["model_configs"]["img_size"]  # [224, 224]

    with open(params["model_configs"]["model_config_json_path"], 'r') as file:
        config = json.load(file)

    model = Joint_MOPSegNet(config["model"])
    checkpoint = torch.load(params["model_configs"]["ckpt_path"])
    state_dict = checkpoint['state_dict']
    model.load_state_dict(state_dict)
    model.cuda()
    
    for R in R_list:
        print('\n starting R ', R)
        try:
            subject_list = sorted(os.listdir(img_dir_path))
            subjects_dict = {sub["sub_id"]: sub for sub in get_subjects_csv(database)}
            
            for subject_id in tqdm(subject_list[:2]):  # subject_id = "1001128_2_sa.nii.gz" or "100003_Cine-SSFP-SAX_sa.nii.gz"
                subject_name = subject_id.replace('.nii.gz', "")  # subject_name = "1001128_2_sa" or "100003_Cine-SSFP-SAX_sa"

                # get ES & ED frame numbers
                ED = subjects_dict[subject_name.replace("_sa", "")]["ED"]
                ES = subjects_dict[subject_name.replace("_sa", "")]["ES"]
                
                save_flo_path = os.path.join(params["model_configs"]["flo_save_dir"], f'{database.lower()}', f'R{R}', subject_name, f'{subject_name}_flo.npz')
                
                if os.path.exists(save_flo_path):  # check if flow-fields already exist for both ed & es, then skip
                    print(f"flow-fields already exist for {subject_name}, skipping...")
                    continue
                
                try: 
                    print(f'\n### predicting {subject_id} motion')
                    if R==1:
                        norm_imgc = ''
                        # nako data >> 256 x 256 x 12 x 25
                        # ukbb data >> 210 x 208 x 11 x 50
                        img_path = os.path.join(img_dir_path, subject_id)
                        norm_imgc = np.abs(nib.load(img_path).get_fdata()).astype(np.float32)
                        norm_imgc = np.transpose(norm_imgc, (2, 3, 0, 1))
                            
                        print('loaded data R=', R, 'for ', subject_name, 'shape ', norm_imgc.shape)
                        n_slices, n_frames, MM, NN = norm_imgc.shape
                        # print(f"n_slices: {n_slices}, n_frames: {n_frames}, MM: {MM}, NN: {NN}")

                        data = np.abs(norm_imgc)  # 4D data (Slc x tf x MM x NN)
                        make_dir_path = os.path.join(params["model_configs"]["flo_save_dir"], f'{database.lower()}', f'R{R}', subject_name)
                        if save and params["model_configs"]["flo_save_dir"]:
                            os.makedirs(make_dir_path, exist_ok=True)
                            
                        # Flowfield calculations from model, once for each phase ED & ES
                        # idx will decide the flow direction, fwd or bwd, idx =0 for fwd, 1 for bwd
                        idx=0 if ED < ES else 1  # ED < ES means we move from ED to ES, so fwd flow(idx=0), else bwd flow(idx=1)
                        print(f"ED: {ED}, ES: {ES}, idx: {idx}")
                        
                        if phase == "es":
                            flo_out = calc_flow_fields_es(model, data, n_slices, n_frames, MM, NN, num_group_frames, img_size, normalize, 
                                                                           idx, f1=ES, f2=ED, ft=flow_type, fgn=flow_grp_num)
                        else:
                            flo_out = calc_flow_fields_frames(model, data, n_slices, n_frames, MM, NN, num_group_frames, img_size, normalize, 
                                                                               idx, f1=ES, ft=flow_type, fgn=flow_grp_num)
                        
                        if flo_out is None:
                            print(f"Flow fields are None, skipping {subject_name}...")
                            continue
                        
                        if save and params["model_configs"]["flo_save_dir"]:
                            flo_out_save = flo_out.astype(np.float32)
                            flo_dict = {f"flo_{phase}": flo_out_save}
                            np.savez_compressed(save_flo_path, **flo_dict)  # save the flow-fields forward
                            print(f"flow-fields saved for {subject_name}, COMPLETE")
                            
                except Exception as e:
                    print(f"Error in predicting motion for {subject_name}: {e}")
                    print("Skipping to next subject ...")
                    print("logging the error & ID to file ..")
                    with open(f"error_IDs_{database}-MotionFlow_test.txt", "a") as f:
                        f.write(f"Suject: >> {subject_name}; error >> {e}\n")
                    continue
                    
        except Exception as e:
            print(f"Error in overall module for {database} >>> {e}")
            print("Skipping to next subject ...")
            continue
        
    print(f"Motion-Flow extraction for all subjects, {database}, COMPLETE SUCCESS")  

if __name__ == "__main__":
    # extract flow for NAKO data
    start_time = time.time()
    extract_flow_fields(params["database_paths"]["nako_data_path_raw"], params["model_configs"]["R_list"], "NAKO", save=True, phase="all", flow_type=1) 
    end_time = time.time()
    print(f"Total time taken for predictFlowNew for NAKO for phase ES: {(end_time - start_time)/60} min")
    
    # extract flow for UKBB data
    start_time = time.time()
    extract_flow_fields(params["database_paths"]["ukbb_data_path_raw"], params["model_configs"]["R_list"], "UKBB", save=True, phase="all", flow_type=1)  
    end_time = time.time()
    print(f"Total time taken for predictFlowNew for UKBB for phase ES: {(end_time - start_time)/60} min")
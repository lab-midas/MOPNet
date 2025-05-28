import numpy as np
import os, csv
import pandas as pd
from collections import OrderedDict
import nibabel as nib
from scipy.ndimage.measurements import center_of_mass
from .utils_strain import roll_to_center, Tensor
from data.data_loader_feature_extraction import params
from .plots import plot_AHA
import matplotlib.pyplot as plt
from scripts.predict_flow_new import fetch_flow_fields

class MyocardialStrain():
    """ The base class (DeepStrain) for calculating the myocardial strain """

    def __init__(self, mask, flow):
        self.mask = mask # 3D array representing the myocardial region
        self.flow = flow

        assert len(mask.shape) == 3  # MM x NN x Slc
        assert len(flow.shape) == 4  # MM x NN x Slc x 2
        assert mask.shape == flow.shape[:3]
        assert flow.shape[-1] == 2  # 2D flow field, has only vertical and horizontal components

    def calculate_strain(self, img_label=2): # need to take the mayo_label as input NOT LV label
        cx, cy, cz = center_of_mass(self.mask == img_label)
        nx, ny, nz = self.mask.shape

        self.flow_rot = roll_to_center(self.flow, cx, cy)  # flow: (MM x NN x Slc x 2)
        self.mask_rot = roll_to_center(self.mask, cx, cy)  # mask: (MM x NN x Slc)

        ux, uy = np.array_split(self.flow_rot, 2, -1)   # each ux and uy is of dim: MM x NN x Slc
        Uxx, Uxy, Uxz = np.gradient(np.squeeze(ux)) 
        Uyx, Uyy, Uyz = np.gradient(np.squeeze(uy))
        Uzx, Uzy, Uzz = np.gradient(np.zeros(self.flow_rot.shape[:-1])) # since no flow in z direction, U will be zeros of same dimension

        F = Tensor(Uxx, Uxy, Uxz, Uyx, Uyy, Uyz, Uzx, Uzy, Uzz)  # 2x3

        F.identity_add() # 2x3
        F = F.dot(F.transpose(), F) # 2x2
        F.identity_subtract() # 2x2

        self.Err, self.Ecc, self.Erc, self.Ecr = convert_to_polar(mask=self.mask_rot,
                                                                  E=0.5 * F.asmat()[:, :, :, :2, :2])

def polar_grid(nx=128, ny=128):
    """
       Creates a polar grid with angle (phi) and radial distance (r).

       Args:
           nx: Number of points along x-axis.
           ny: Number of points along y-axis.

       Returns:
           phi: Angular coordinates in degrees.
           r: Radial distance from the origin.
       """
    x, y = np.meshgrid(np.linspace(-nx // 2, nx // 2, nx), np.linspace(-ny // 2, ny // 2, ny))
    phi = (np.rad2deg(np.arctan2(y, x)) + 180).T
    r = np.sqrt(x ** 2 + y ** 2 + 1e-8)
    return phi, r

def convert_to_polar(mask, E):
    """
       Converts Cartesian strain tensors to polar components (Err, Ecc, etc.).

       Args:
           mask: 3D segmentation mask.
           E: 5D strain tensor array (MM x NN x slices x 2 x 2).

       Returns:
           Err, Ecc, Erc, Ecr: Strain components in polar coordinates.
       """

    phi = polar_grid(*E.shape[:2])[0] # (MM,NN)

    Err = np.zeros(mask.shape)
    Ecc = np.zeros(mask.shape)
    Erc = np.zeros(mask.shape)
    Ecr = np.zeros(mask.shape)
    for k in range(mask.shape[-1]):
        cos = np.cos(np.deg2rad(phi))
        sin = np.sin(np.deg2rad(phi))
        # Extract tensor components
        Exx, Exy, Eyx, Eyy = E[:, :, k, 0, 0], E[:, :, k, 0, 1], E[:, :, k, 1, 0], E[:, :, k, 1, 1]
        # Compute polar strain components using transformations
        Err[:, :, k] += cos * (cos * Exx + sin * Exy) + sin * (cos * Eyx + sin * Eyy)
        Ecc[:, :, k] += -sin * (-sin * Exx + cos * Exy) + cos * (-sin * Eyx + cos * Eyy)
        Erc[:, :, k] += cos * (-sin * Exx + cos * Exy) + sin * (-sin * Eyx + cos * Eyy)
        Ecr[:, :, k] += -sin * (cos * Exx + sin * Exy) + cos * (cos * Eyx + sin * Eyy)


    # fig, ax = plt.subplots(1,2)
    # ax[0].imshow(Ecc[:,:,4])
    # ax[1].imshow(Err[:,:,4])
    # plt.show()

    return Err, Ecc, Erc, Ecr

def get_es_ed_frames(file_dir_path, extract_frames = False, read_frames = False):
    """ This methods calculates the ES & ED frame number based on the minimum & maximum volumes of the 3D MRI image \
    by scanning all the time frames of the 4D MRI image.
    """
    if extract_frames: # when true, it will create the csv with frame information in it
        subject_list = sorted(os.listdir(file_dir_path))
        for subject_id in subject_list:
            try:
                data = OrderedDict()
                data.update({"sub_id": subject_id})
                nz_pixel_num_list = list()
                img_dir_path = os.path.join(file_dir_path, subject_id)
                data.update({"img_dir": img_dir_path})
                
                if os.path.isdir(img_dir_path): # its a directory when its a valid subject/data point
                    img_seg_full = nib.load(os.path.join(img_dir_path, "seg_sa.nii.gz")).get_fdata()
                    img_shape = img_seg_full.shape[:-1]
                    
                data.update({"x": img_shape[0], "y": img_shape[1], "slc": img_shape[2]})
                tot_frames = img_seg_full.shape[-1]
                data.update({"frames": tot_frames})
                for frame in range(tot_frames):
                    img_frame = img_seg_full[..., frame]
                    
                    # calculate non-zero pixels (those pixels that have only values 1,2,3 not 0 which is BG)
                    id_nz = np.nonzero(np.any(img_frame != 0, axis=(0, 1)))[0]  # Get non-zero slices first, then get indices of those slices
                    pixels_seg = np.sum(img_frame[:, :, id_nz] == 1, axis=(0, 1, 2)) # count total pixels for LV that have values in them in ES phase
                    nz_pixel_num_list.append(pixels_seg)
                
                es_index = nz_pixel_num_list.index(min(nz_pixel_num_list))  # ES has minimum LV vol, so least num of pixels
                ed_index = nz_pixel_num_list.index(max(nz_pixel_num_list))  # ED has maximum LV vol, so max num of pixels

                data.update({"ES": es_index})
                data.update({"ED": ed_index})
                write_subject_data_to_file(data)
                print(f"subject data to csv: SUCCESS, for subject:{subject_id}")
                
            except Exception as e:
                print(f"Error in get_es_ed_frames: {e}, for subject: {subject_id}")
                continue
        
def verify_es_ed_index(es_id, ed_id, pix_list):
    """ Test method NOT is use """
    
    es_index = pix_list.index(min(pix_list))  # ES has minimum LV vol, so least num of pixels
    ed_index = pix_list.index(max(pix_list))  # ED has maximum LV vol, so max num of pixels
    
    if ed_index == ed_id:
        # both methods have same index, hence verified, do nothing just return
        pass
    # else:
    #     ed_index = ed_id
    
    if es_index == es_id:
        # both methods have same index, hence verified, do nothing just return
        pass
    # else:
    #     es_index = es_id
        
    return es_index, ed_index

def write_subject_data_to_file(subject_data):
    """ Write the list of all the subjects of NAKO & UKBB into corressponding files. This file is written everytime calc_strain = True"""
    if "nako" in subject_data["img_dir"].lower():
        data_base = "nako"
    else:
        data_base = "ukbb"
        
    # store: subject_name, img_size(x, y, slice), total_frames, ES, ED, img_dir_path into csv file
    file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"SubjectList_{data_base}.csv")
    field_names = [key for key, _ in subject_data.items()]
    file_exists = os.path.exists(file_path) and os.path.getsize(file_path) > 0
    with open(file_path, 'a', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames = field_names)
        if not file_exists:
            writer.writeheader()
        writer.writerow(dict(subject_data))

def get_subjects_csv(database):
    """ Reads the list of subjects (NAKO & UKBB) from the already written .csv file. """
    # read: subject_name, img_size(x, y, slice), total_frames, ES, ED, img_dir_path from csv file
    df = pd.read_csv(os.path.join(params["save_path"], f'SubjectList_{database}.csv'))
    subject_list = df.to_dict('records')
    return subject_list

def check_equality_nparrays(flo, flo_new):
    """ Test method to compare the values of the arrays """
    if np.array_equal(flo, flo_new):
        print("Arrays are not equal")
        return True
    return False

def get_flow_fields(subject_id, database, phase="all", load_flo=True, ED=None, ES=None, save_flo=False):   
    """
    Get the flow fields for a given subject and phase.  
    Args:
        subject_id: ID of the subject.
        database: Database name (e.g., "nako" or "ukbb").
        phase: Phase of the flow field either "es"(for single flow 4D) or "all"(for all frame flow 5D) (default is "es"). 
    """
    try:
        
        if load_flo:  # means flow is already saved in the directory, need to load it
            # load the flow field from the numpy file in zipped format
            flow_field = np.load(os.path.join(params["save_path"], 
                                              params["model_configs"]["flo_save_dir"],
                                              f'{database}', "R1", subject_id, f'{subject_id}_flo.npz'))
            flo = flow_field[f"flo_{phase.lower()}"]  # flo_es: (Slc x MM x NN x 2), # flo_all: (Slc x Tf x MM x NN x 2)  
            if phase == "es": # flo: 4D
                flo = np.transpose(flo, (1, 2, 0, 3)) # (MM x NN x slc x 2)
            else:  # flo: 5D
                flo = np.transpose(flo, (2, 3, 0, 4, 1)) # (MM x NN x slc x 2 x Tf)
            del(flow_field)
            return flo
        
        else:  # means flow is not saved in the directory, need to calculate it
            flow_field = fetch_flow_fields(subject_id, database, phase="all", ED=ED, ES=ES, save_flo=save_flo)
            flo = flow_field  # flo_es: (Slc x MM x NN x 2), # flo_all: (Slc x Tf x MM x NN x 2)   
            if phase == "es": # flo: 4D
                flo = np.transpose(flo, (1, 2, 0, 3)) # (MM x NN x slc x 2)
            else:  # flo: 5D
                flo = np.transpose(flo, (2, 3, 0, 4, 1)) # (MM x NN x slc x 2 x Tf)
            del(flow_field)
            return flo
    
    except Exception as e:
        print(f"Error in get_flow_fields for {subject_id}: {e}")
        return None

def write_strain_data_to_file(subject_strain_data, db):
    """ Write the strain data for each subject into the StrainFeautues.scv for both NAKO & UKBB"""
    if "nako" in db.lower():
        data_base = "nako"
    else:
        data_base = "ukbb"
        
    strain_csv_file = f"StrainFeatures_{data_base}.csv"
        
    # store: subject_ID, radial strain, circumferential strain, time frame 
    file_path = os.path.join(params["save_path"], strain_csv_file)
    field_names = [key for key, _ in subject_strain_data.items()]
    file_exists = os.path.exists(file_path) and os.path.getsize(file_path) > 0
    with open(file_path, 'a', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames = field_names)
        if not file_exists:
            writer.writeheader()
        writer.writerow(dict(subject_strain_data))

def read_strain_data_from_csv(path, database):
    """ Read the strain data for each subject from the earlier written StrainFeatures .csv file and formualtes them into a list and return the list. """
    # read: subject_name, img_size(x, y, slice), total_frames, ES, ED, img_dir_path from csv file
    df = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'StrainFeatures_{database}.csv'))
    records = df.to_dict('records')
    record_dict = {record["Subject_ID"]:record for record in records}
    return record_dict

def get_subjects_strain_csv(database):
    """ Reads the list of subjects (NAKO & UKBB) from the already written strain features .csv file. """
    # read: subject_name, img_size(x, y, slice), total_frames, ES, ED, img_dir_path from csv file
    df = pd.read_csv(os.path.join(params["save_path"], f'StrainFeatures_{database}.csv'))
    subject_list = df.to_dict('records')
    for subject in subject_list:
        # convert string to list of floats
        subject["RadialStrain"] = [float(data.strip()) for data in subject["RadialStrain"].replace("[","").replace("]", "").split(",")]
        subject["CircumferentialStrain"] = [float(data.strip()) for data in subject["CircumferentialStrain"].replace("[","").replace("]", "").split(",")]
        subject["TimeFrame"] = [int(data.strip()) for data in subject["TimeFrame"].replace("[","").replace("]", "").split(",")]
   
    return subject_list

def roll_masks_to_center(mask, roll_label):
    """ Rolls the mask to center the specified label (e.g., myocardium) in the mask."""
    # centre the es and ed masks
    cx, cy, cz = center_of_mass(mask == roll_label)
    mask_rolled = roll_to_center(mask, cx, cy)
    return mask_rolled

def compute_strain_es(flo, mask_ed, ES, strain_save_path, database, calc_strain):
    """ Computes the strain for the ES phase using the flow fields and mask for the ED phase. 
        If calc_strain is True, it computes the strain and saves it to npz files.
        If calc_strain is False, it reads the strain data from saved npz files.
    """
    try:
        
        if calc_strain:
        
            Myo_label = 2  # for myocardium, not LV or RV
            
            # print("executing for tf:", time_frame)
            strain = MyocardialStrain(mask=mask_ed, flow=flo[...]) # mask >> (MM x NN x slc), flow: ED phase: >> (MM x NN x slc x 2)

            # strain = MyocardialStrain(mask=mask_ed, flow=flo[..., time_frame]) # mask >> (MM x NN x slc), flow: ED phase: >> (MM x NN x slc x 2)
            strain.calculate_strain(img_label=Myo_label) # need to give myo label not LV label, so that it can crop based on the centre of myocardium label

            strain.Err[strain.mask_rot != Myo_label] = 0.0 # set all the pixels that are not in the myocardium to 0
            strain.Ecc[strain.mask_rot != Myo_label] = 0.0 # Err, Ecc are 3D: (MM x NN x slc)


            GRS = 100 * strain.Err[strain.mask_rot == Myo_label].mean()
            GCS = 100 * strain.Ecc[strain.mask_rot == Myo_label].mean()
            
            err_tensor_dict = {f"tf_{ES}": strain.Err}
            ecc_tensor_dict = {f"tf_{ES}": strain.Ecc}
            # print(GRS, GCS)
                    
            # save the Err and Ecc tensors to npy files 
            if os.path.exists(strain_save_path):
                print(f"Directory {strain_save_path} already exists. Skipping creation.") 
            else:
                os.makedirs(strain_save_path, exist_ok=True)
                
            np.savez_compressed(os.path.join(strain_save_path, f"Err.npz"), **err_tensor_dict)
            np.savez_compressed(os.path.join(strain_save_path, f"Ecc.npz"), **ecc_tensor_dict)
            return strain.Err, strain.Ecc  # (MM x NN x slc)
        
        else: # read from saved data
            err_es = np.load(os.path.join(strain_save_path, f"Err.npz"))[f"tf_{ES}"]
            ecc_es = np.load(os.path.join(strain_save_path, f"Ecc.npz"))[f"tf_{ES}"]
            return err_es, ecc_es  # (MM x NN x slc)
        
        
    except Exception as e:
        print(f"Error in compute_strain_all: {e}")  
        return None, None
    
    
def compute_strain_all(flo, mask_ed, ES, strain_save_path, strain_data_sub, database, calc_strain):
    """ Computes the strain for all time frames using the flow fields and mask for the ED phase. 
        If calc_strain is True, it computes the strain and saves it to npz files.
        If calc_strain is False, it reads the strain data from saved npz files.
    """
    try:
        
        if calc_strain:
            # this will re write/append the StrainFeatures csv file with new data: Use Cautiously
            
            Radial = np.zeros((*mask_ed.shape, flo.shape[-1]))  # (MM, NN, slc, tf)
            Circumferential = np.zeros((*mask_ed.shape, flo.shape[-1]))  # (MM, NN, slc, tf)
            df_out = {'RadialStain': [], 'CircumferentialStrain': [], 'TimeFrame': []}
            err_tensor_dict = {}
            ecc_tensor_dict = {}
            
            Myo_label = 2  # for myocardium, not LV or RV
            
            for time_frame in range(flo.shape[-1]):  # loop through all the time frames
                # print("executing for tf:", time_frame)
                strain = MyocardialStrain(mask=mask_ed, flow=flo[..., time_frame]) # mask >> (MM x NN x slc), flow: ED phase: >> (MM x NN x slc x 2)

                # strain = MyocardialStrain(mask=mask_ed, flow=flo[..., time_frame]) # mask >> (MM x NN x slc), flow: ED phase: >> (MM x NN x slc x 2)
                strain.calculate_strain(img_label=Myo_label) # need to give myo label not LV label, so that it can crop based on the centre of myocardium label

                strain.Err[strain.mask_rot != Myo_label] = 0.0 # set all the pixels that are not in the myocardium to 0
                strain.Ecc[strain.mask_rot != Myo_label] = 0.0 # Err, Ecc are 3D: (MM x NN x slc)

                Radial[:, :, :, time_frame] += strain.Err  # (MM, NN, slc, tf)
                Circumferential[:, :, :, time_frame] += strain.Ecc  # (MM, NN, slc, tf)

                GRS = 100 * strain.Err[strain.mask_rot == Myo_label].mean()
                GCS = 100 * strain.Ecc[strain.mask_rot == Myo_label].mean()
                # print(GRS, GCS)
                
                df_out['RadialStain'] += [GRS]
                df_out['CircumferentialStrain'] += [GCS]
                df_out['TimeFrame'] += [time_frame]
                
                err_tensor_dict[f"tf_{time_frame}"] = strain.Err
                ecc_tensor_dict[f"tf_{time_frame}"] = strain.Ecc
            
            strain_data_sub.update({"RadialStrain": df_out['RadialStain']})
            strain_data_sub.update({"CircumferentialStrain": df_out['CircumferentialStrain']})
            strain_data_sub.update({"TimeFrame": df_out['TimeFrame']})
            
            write_strain_data_to_file(strain_data_sub, database)  # fill the csv files with strain data
            
            # save the Err and Ecc tensors to npy files 
            if os.path.exists(strain_save_path):
                print(f"Directory {strain_save_path} already exists. Skipping creation.") 
            else:
                os.makedirs(strain_save_path, exist_ok=True)
                
            np.savez_compressed(os.path.join(strain_save_path, f"Err.npz"), **err_tensor_dict)
            np.savez_compressed(os.path.join(strain_save_path, f"Ecc.npz"), **ecc_tensor_dict)
            
            return Radial[..., ES], Circumferential[..., ES]
        
        else: # read from saved data
            err_es = np.load(os.path.join(strain_save_path, f"Err.npz"))[f"tf_{ES}"]
            ecc_es = np.load(os.path.join(strain_save_path, f"Ecc.npz"))[f"tf_{ES}"]
            return err_es, ecc_es  # (MM x NN x slc)
        
    except Exception as e:
        print(f"Error in compute_strain_all: {e}")  
        return None, None
    

def extract_strain_features(database, logger = None, calc_strain=False, plot=False, phase="all", 
                            save_polarmap=False, load_flo=True, 
                            save_flo=False, sub_tot_num=None):
    print("extracting strain features for database:", database.upper())
    
    subject_list = get_subjects_csv(database)
    # decide the total number of subjects to process
    if sub_tot_num is not None:  # if not given, then process all the subjects in the csv file
        subject_list = subject_list[:sub_tot_num]  # limit the number of subjects to process
    
    Myo_label = 2
    # strain_data_list = []
    for subject in subject_list: # loop through all the subjects in the csv file
        strain_data_sub = OrderedDict()
        try:
            ED = subject["ED"]
            ES = subject["ES"]
            strain_data_sub.update({"Subject_ID": subject["sub_id"]})
            strain_data_sub.update({"ED": ED})
            strain_data_sub.update({"ES": ES})
            
            strain_save_path = os.path.join(params["save_path"], 
                                            params["model_configs"]["strain_path"],
                                            database, subject["sub_id"])

            mask_ed = nib.load(os.path.join(subject["img_dir"], "seg_sa.nii.gz")).get_fdata()[..., ED]  # segmented image for ED phase >> (MM, NN, slc)
            mask_es = nib.load(os.path.join(subject["img_dir"], "seg_sa.nii.gz")).get_fdata()[..., ES]  # segmented image for ED phase >> (MM, NN, slc)
            mask_es = roll_masks_to_center(mask_es, Myo_label)  # roll the es mask to the center of the myocardium
                        
            # load the flow fields for the subject for ED phase
            flo = get_flow_fields(subject["sub_id"], database, phase=phase, ED=ED, ES=ES, load_flo=load_flo, save_flo=save_flo)  # flo: (MM x NN x slc x 2) or (MM x NN x slc x Tf x 2) based on the phase
            if flo is None:
                print(f"NO flow fields, skipping this subject ...")
                continue
                
            if phase == "es": # only strain computatuon and save; MOSTLY NOT USED
                # only signle flow field for ED phase, flow: (MM x NN x slc x 2)
                Err_es, Ecc_es = compute_strain_es(flo, mask_ed, ES, strain_save_path, database, calc_strain)  # Err, Ecc: (MM x NN x slc)
            else: # phase=all, it will also write strain csv files alsong with strain computation & save; USUALLY USED
                # multiple flow fields for all the time frames, flow: (MM x NN x slc x 2 x Tf)
                Err_es, Ecc_es = compute_strain_all(flo, mask_ed, ES, strain_save_path, strain_data_sub, database, calc_strain) # Err, Ecc: (MM x NN x slc)

            plot_AHA(Err_es, Ecc_es, mask=mask_es, database=database, subject_name=subject["sub_id"], start_plot=plot, save_polarmap=save_polarmap)
            print("plot SUCCESS")
            print("strain extraction SUCCESS for subject:", subject["sub_id"])
        
        except Exception as e:
            print(f"Error in extract_strain_features >> {e}")
            print(f"skipping this subject ... :{subject['sub_id']}")
            continue
            
    print("strain extraction COMPLETE for all subjects for database:", database.upper())


if __name__ == '__main__':
    pass
    # get_es_ed_frames()
    # extract_strain_features("nako")
    # extract_strain_features("ukbb")

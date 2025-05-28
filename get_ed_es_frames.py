import os
import numpy as np
from eval.strain_test import get_subjects_csv
from data.data_loader_feature_extraction import params

file_read_path = "/home/students/studpradh1/Code/MOPNet/motion_v06"
dir_save_path = "/home/students/studpradh1/Code/MOPNet/motion_v07"

def extract_es_es_frames(database, img_dir_path):
    try:
        subject_list = sorted(os.listdir(img_dir_path))  # load subject subjects
        subjects_dict = {sub["sub_id"]: sub for sub in get_subjects_csv(database)}
        for subject_id in subject_list:
            try:
                subject_name = subject_id.replace('.nii.gz', "")
                
                # paths
                file_save_path = os.path.join(dir_save_path, f'{database.lower()}', f'R1', subject_name)

                save_flo_ed_path = os.path.join(file_save_path, f'{subject_name}_flo_ed.npy')
                save_flo_es_path = os.path.join(file_save_path, f'{subject_name}_flo_es.npy')
                
                if os.path.exists(save_flo_ed_path) and os.path.exists(save_flo_es_path):  # check if flow-fields already exist for both ed & es, then skip
                    print(f"flow-fields already exist for {subject_name}, skipping...")
                    continue
                
                os.makedirs(file_save_path, exist_ok=True)

                # get ES & ED frame numbers
                ED = subjects_dict[subject_name.replace("_sa", "")]["ED"]
                ES = subjects_dict[subject_name.replace("_sa", "")]["ES"]
                total_frames = subjects_dict[subject_name.replace("_sa", "")]["frames"]
                    
                # load existing data with all frames
                data_read_path = os.path.join(file_read_path, f'{database.lower()}', f'R1', subject_name, f'{subject_name}_flo.npy')
                data = np.load(data_read_path)  # (slc x tf x tf x MM x NN x 2)
                
                # extract ED and ES frames
                if len(data.shape) == 6 and data.shape[1] == total_frames and data.shape[2] == total_frames:  
                    ed_data = data[:, ED, :, :, :, :]  # (Slc x tf x MM x NN x 2)
                    es_data = data[:, ES, :, :, :, :]  # (Slc x tf x MM x NN x 2)                
                    
                    # save extracted data
                    np.save(save_flo_ed_path, ed_data)
                    np.save(save_flo_es_path, es_data)
                    del(data, ed_data, es_data)
                    
            except Exception as e:
                print(f"Error processing frames for {subject_name}: {e}")
                continue
                
    except Exception as e:
        print(f"Error extracting ED/ES: {e}")
        pass
        
def array_equal(arr1, arr2):
    """
    Check if two numpy arrays are equal.
    """
    if np.array_equal(arr1, arr2):
        print("Arrays are equal")
    else:
        print("Arrays are not equal")

        
if __name__ == "__main__":
    extract_es_es_frames("nako", params["database_paths"]["nako_data_path_raw"])
    extract_es_es_frames("ukbb", params["database_paths"]["ukbb_data_path_raw"])

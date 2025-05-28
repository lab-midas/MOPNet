import os
import nibabel as nib
import yaml
from data.data_test import err_id_nako_lbnf, err_id_ukbb_lbnf, err_id_ukbb_1v 
from data.nako_ukb_load_data import nii_zipped_sa_heart_nako

def load_params():
    config_file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "params.yml")
    with open(config_file_path, 'r') as file:
        params = yaml.safe_load(file)
    return params

def load_nako_ukbb_data(logger, file_dir_path, raw_flag=False):
    patient_ids = sorted(os.listdir(file_dir_path))
    
    if raw_flag:
        pass
    else:
         
        # patient_ids = [patient_id for patient_id in patient_ids if patient_id.endswith("2") and int(patient_id.split("_")[0]) > 4685989]
        # patient_ids = [patient_id for patient_id in patient_ids if patient_id in err_id_ukbb_1v]
        for patient_id in patient_ids:
            logger.info(f"Load data for patient: {patient_id}")
            img_path = os.path.join(file_dir_path, patient_id)
            loaded_data = dict()
            # add database name based on the path
            if "nako" in file_dir_path.lower():
                loaded_data["db"] = "NAKO"
            elif "ukb" in file_dir_path.lower():
                loaded_data["db"] = "UKBB"
            else:
                loaded_data["db"] = "UNKNOWN"
                
            try:
                if os.path.isdir(img_path):
                    loaded_data["patient_id"] = patient_id
                    loaded_data["img_sa_ED_path"] = os.path.join(img_path, "sa_ED.nii.gz")  # paths necessary for pyradiomics
                    loaded_data["img_sa_ES_path"] = os.path.join(img_path, "sa_ES.nii.gz")  
                    loaded_data["img_sa_seg_ED_path"] = os.path.join(img_path, "seg_sa_ED.nii.gz")
                    loaded_data["img_sa_seg_ES_path"] = os.path.join(img_path, "seg_sa_ES.nii.gz")
                    loaded_data["img_sa_ED"] = nib.load(loaded_data["img_sa_ED_path"])  # raw image: 256 x 256 x 12
                    loaded_data["img_sa_ES"] = nib.load(loaded_data["img_sa_ES_path"])  # raw image: 256 x 256 x 12
                    loaded_data["img_sa_seg_ED"] = nib.load(loaded_data["img_sa_seg_ED_path"])  # 256 x 256 x 12
                    loaded_data["img_sa_seg_ES"] = nib.load(loaded_data["img_sa_seg_ES_path"])  # 256 x 256 x 12
                    logger.info(f"Load data, SUCCESS")
                    yield loaded_data
            except Exception as e:
                logger.error(f"Error in loading data for patient {patient_id}: {e}")
                with open("error_IDs_not_exist.txt", "a") as f:
                    f.write(f"Patient >> {patient_id}; error >> {e}\n")
                continue

def convert_nako_dicom_to_nifti(file_dir_path, out_file_path):
    patient_ids = sorted(os.listdir(file_dir_path)) 
    for patient_id in patient_ids:
        img_path = os.path.join(file_dir_path, patient_id)
        if os.path.exists(img_path):
            img = nii_zipped_sa_heart_nako(zip_file=img_path, output_dir=out_file_path, add_id=False, csv='', verbose=True)
            print(f"Converted {patient_id} to nifti")

params = load_params()

if __name__ == "__main__":
    convert_nako_dicom_to_nifti("/mnt/qdata/rawdata/NAKO_706/NAKO_706_MRT/Cine-SSFP-SAX", "/home/students/studpradh1/Code/MOPNet/data/nako")
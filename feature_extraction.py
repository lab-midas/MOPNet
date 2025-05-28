import os
import csv
import SimpleITK as sitk
import nibabel as nib
import numpy as np
import sys
import pprint
import argparse
from data.data_test import err_id_nako_oi, err_id_ukbb_oi
from eval.eval_ventricular_function import extract_shape_related_features, extract_volumes
from data.data_loader_feature_extraction import load_nako_ukbb_data, params
from eval.logger import set_logger
from collections import OrderedDict
from eval.strain import extract_strain_features, get_es_ed_frames, get_subjects_strain_csv


def extract_shape_features(logger, loaded_data): 
    """ Extracts the shape-related cardiac features from the images (raw + segmented)"""
    
    shape_features = OrderedDict()  # dictionary to store shape features
    shape_features["patient_id"] = loaded_data["patient_id"]

    logger.info("Extracting shape-related features: Diameter, Volumes (PyRadiomics)")
    extract_shape_related_features(logger, loaded_data, shape_features, dia=True, vol=True)
    extract_volumes(loaded_data["img_sa_seg_ED"], loaded_data["img_sa_seg_ES"], shape_features)
    return shape_features

def extract_features(features_to_extract, 
                     nako_enabled=False, ukbb_enabled=False, 
                     calc_strain=True, plot=True, phase="all", 
                     save_polarmap=False, load_flo=False, save_flo=False, sub_tot_num=None):
    """ This is the based method that extracts/calculates the shape & strain features for both NAKO & UKBB datasets """
    logger = set_logger("feature_extractor_log")
    if nako_enabled:
        # extract features for NAKO data
        logger.info("Extracting Features for NAKO data")
        logger.info("Load NAKO DATABASE")
        if "strain" in features_to_extract:
            extract_strain_features("nako", logger, calc_strain=calc_strain, 
                                    plot=plot, phase=phase, save_polarmap=save_polarmap, 
                                    load_flo=load_flo, save_flo=save_flo, sub_tot_num=sub_tot_num)
            
        elif "shape" in features_to_extract:
            
            for loaded_data in load_nako_ukbb_data(logger, params["database_paths"]["nako_data_path"]):
                try:
                    fix_orthonormal_issues(loaded_data, "nako") # if error ID then perform some handling here
                        
                    # calculate shape related features for NAKO data
                    shape_features = extract_shape_features(logger, loaded_data)
                    write_features_to_file("NAKO", shape_features)
                except Exception as e:
                    logger.error(f"Error in extract_features: shape; for NAKO Patient {loaded_data['patient_id']}: {e}")
                    with open("error_IDs_NAKO-shape.txt", "a") as f:
                        f.write(f"Patient >> {loaded_data['patient_id']}; error >> {e}\n")
                    continue
        
        logger.info("Extracting features for NAKO DATABASE, SUCCESS")
    
    if ukbb_enabled:
        # extract features for UKBIOBANK data
        logger.info("Extracting Features for UKBB data")
        logger.info("Load UKBB DATABASE")
        if "strain" in features_to_extract:
            extract_strain_features("ukbb", logger, calc_strain=calc_strain, 
                                    plot=plot, phase=phase, save_polarmap=save_polarmap, 
                                    load_flo=load_flo, save_flo=save_flo, sub_tot_num=sub_tot_num)
        elif "shape" in features_to_extract:  
              
            for loaded_data in load_nako_ukbb_data(logger, params["database_paths"]["ukbb_data_path"]):
                try: 
                    fix_orthonormal_issues(loaded_data, "ukbb") # if error ID then perform some handling here
                    
                    # calculate shape related features for UKBIOBANK data
                    shape_features = extract_shape_features(logger, loaded_data)
                    write_features_to_file("UKBB", shape_features)
                except Exception as e:  
                    logger.error(f"Error in extracting features for UKBB Patient {loaded_data['patient_id']}: {e}")
                    with open("error_IDs_UKBB-shape.txt", "a") as f:
                        f.write(f"Patient >> {loaded_data['patient_id']}; error >> {e}\n")
                    continue
            
        logger.info("Extracting features for UKBB DATABASE, SUCCESS")
    
    logger.info("Feature Extraction ALL COMPLETE")

def write_features_to_file(data_base, data):
    """ Write features of error subject id """
    file_path = os.path.join(params["save_path"], f"ShapeFeatures_{data_base}.csv")
    field_names = [key for key, _ in data.items()]
    file_exists = os.path.exists(file_path) and os.path.getsize(file_path) > 0
    with open(file_path, 'a', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames = field_names)
        if not file_exists:
            writer.writeheader()
        writer.writerow(dict(data))

def fix_affine(input_path, output_path):
    """ Fixes the affine matrix of a NIfTI image to ensure it is orthonormal """
    # Load image with nibabel
    nii_img = nib.load(input_path)
    data = nii_img.get_fdata()
    affine = nii_img.affine

    # Perform SVD on the rotation part to get the nearest orthonormal matrix
    U, s, Vt = np.linalg.svd(affine[:3, :3])
    fixed_rotation = np.dot(U, Vt)
    
    # Build a new affine matrix while preserving the translation (offset)
    fixed_affine = affine.copy()
    fixed_affine[:3, :3] = fixed_rotation

    # Create and save the new NIfTI image
    fixed_img = nib.Nifti1Image(data, fixed_affine, nii_img.header)
    # os.makedirs(os.path.dirname(output_path), exist_ok=True)
    nib.save(fixed_img, output_path)

def fix_orthonormal_issues(loaded_data, data_base):
    """ Fixes orthonormal issues in the NIfTI images for problematic patient IDs in NAKO and UKBB datasets."""
    
    if loaded_data["patient_id"] in err_id_nako_oi or loaded_data["patient_id"] in err_id_ukbb_oi:
    
        for i in ["ED", "ES"]:
            # Read the problematic NIfTI image and segmentation
            # img_org_raw = sitk.ReadImage(loaded_data[f"img_sa_{i}_path"])
            # img_org_seg = sitk.ReadImage(loaded_data[f"img_sa_seg_{i}_path"])
            
            write_path_raw = f"temp/images-{data_base}/{loaded_data['patient_id']}_{i}.nii.gz"
            write_path_seg = f"temp/images-{data_base}/{loaded_data['patient_id']}_{i}_seg.nii.gz"
            
            if not os.path.exists(write_path_raw) or not os.path.exists(write_path_seg):
                fix_affine(loaded_data[f"img_sa_{i}_path"], write_path_raw)
                fix_affine(loaded_data[f"img_sa_seg_{i}_path"], write_path_seg)
            
            # read and load the fixed NIfTI image and segmentation, also change the paths temporarily
            loaded_data[f"img_sa_{i}"] = nib.load(write_path_raw)
            loaded_data[f"img_sa_seg_{i}"] = nib.load(write_path_seg)
            loaded_data[f"img_sa_{i}_path"] = write_path_raw
            loaded_data[f"img_sa_seg_{i}_path"] = write_path_seg
        
def build_args():
    """
    This function builds the argument parser for the feature extraction script.
    It defines various command-line arguments that can be used to control the feature extraction process.
    The arguments include options for enabling NAKO and UKBB datasets, calculating strain features, plotting results,
    specifying the phase for strain extraction, saving polar maps, loading and saving flow fields, and selecting features to extract.
    """
    parser = argparse.ArgumentParser(description="Cardiac MRI feature extraction pipeline")

    """ Add arguments to the parser for feature extraction """
    parser.add_argument(
        "--nako_enabled",  # if true, the NAKO data will be used for feature extraction
        action="store_true", 
        help="Enable NAKO data feature extraction")    
    parser.add_argument(
        "--ukbb_enabled",  # if true, the UKBB data will be used for feature extraction
        action="store_true", 
        help="Enable UKBB data feature extraction")
    parser.add_argument(
        "--calc_strain",  # if true, the strain features will be calculated and written to the csv file (StrainFeatures.csv)
        action="store_true", 
        help="Enable NAKO data feature extraction")
    parser.add_argument(
        "--plot",  # if true, the AHA plots will be plotted and saved in path /eva/AHA
        action="store_true", 
        help="Enable plotting of strain features")
    parser.add_argument(
        "--phase",  # phase for strain extraction, can be 'es' or 'all', if "all", then flow is calculated all frame (..., ED), else only for 'es' frame (ES, ED)
        type=str, 
        default="all", 
        help="Phase for strain extraction. It can be 'es' or 'all' (default: all)")
    parser.add_argument(
        "--save_polarmap",  # if true, the polar map will be explicitly stored in path /eva/STRAIN
        action="store_true", 
        help="Save polar map of strain features.")
    parser.add_argument(
        "--load_flo",  # if true, the flow fields will be loaded from path i.e. /motion_v06/, it will not be calculated again
        action="store_true", 
        help="Load flow fields for strain extraction")
    parser.add_argument(
        "--save_flo",  # if true, the flow fields will be saved in path i.e. /motion_v06/ after calculation
        action="store_true", 
        help="Save flow fields for strain extraction")
    parser.add_argument(
        '--features',  # list of features to extract, e.g. "strain", "shape"
        type=str,
        nargs='+',  # '+' means one or more values
        help='List of features to extract (e.g., --features strain shape)')
    parser.add_argument(
        '--totalsub',  # list of features to extract, e.g. "strain", "shape"
        type=int, 
        default=None,  # default is None, meaning all subjects will be processed
        help='Total number of Subjects to process (default: None)',)
    
    return parser

if __name__ == "__main__":
    """ Main function to run the feature extraction script """
    parser = build_args()
    args = parser.parse_args()
    
    nako_enabled = args.nako_enabled
    ukbb_enabled = args.ukbb_enabled
    calc_strain = args.calc_strain
    plot = args.plot
    phase = args.phase
    save_polarmap = args.save_polarmap
    load_flo = args.load_flo
    save_flo = args.save_flo
    sub_tot_num = args.totalsub if args.totalsub else None
    features_to_extract = args.features if args.features else ["strain", "shape"]
    # extract features for NAKO and UKBB datasets
    
    # print("Received arguments:", sys.argv)
    pprint.pprint(vars(args))
    
    extract_features(features_to_extract, nako_enabled=nako_enabled, ukbb_enabled=ukbb_enabled, 
                     calc_strain=calc_strain, plot=plot, phase=phase,  
                     save_polarmap=save_polarmap, load_flo=load_flo, save_flo=save_flo,
                     sub_tot_num=sub_tot_num)
    
    # python script.py --nako_enabled --ukbb_enabled --calc_strain --plot --phase all --save_polarmap --load_flo --save_flo --features strain shape

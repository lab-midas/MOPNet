import numpy as np
from radiomics import featureextractor
from data.data_loader_feature_extraction import params

mm_to_ml_const = 1e-3

def initilaize_feature_extractor():
    # Initialize feature extractor
    # data_loader.params["pyradiomics"]["setting"]["label"] = label
    extractor = featureextractor.RadiomicsFeatureExtractor(**params["pyradiomics"]["setting"])
    extractor.disableAllFeatures()
    # logger.info("Feature extractor initialized")
    return extractor

def extract_volumes(img_sa_seg_ED, img_sa_seg_ES, shape_features):
    
    # extracts the volumes for LV as ES & ED, Ejection Fraction, for the given images masks
    img_sa_seg_ED_data = img_sa_seg_ED.get_fdata()
    img_sa_seg_ES_data = img_sa_seg_ES.get_fdata()
    voxel_size = img_sa_seg_ED.header.get_zooms()
    vol_dict = calculate_volumes(img_sa_seg_ED_data, img_sa_seg_ES_data, np.array(voxel_size))
    shape_features.update(vol_dict)

def extract_shape_related_features(logger, loaded_data, shape_features, dia=True, vol=True):
    
    # shape_features["diameters"] = dict()
    # shape_features["volumes"] = dict()
    
    # initialize the feature extractor for the given class (LV, RV)
    extractor = initilaize_feature_extractor()
    extractor.enableFeaturesByName(shape = params["pyradiomics"]["featureClass"]["shape"])
    
    for cls, lb in params["class_labels"].items():
        
        try:
            # fill features values for ED
            fill_values(logger, extractor, loaded_data, shape_features, cls, "ED", lb, dia=dia, vol=vol)
            
            # fill features values for ES
            fill_values(logger, extractor, loaded_data, shape_features, cls, "ES", lb, dia=dia, vol=vol)
            
            
            # # extract shape features for ED
            # feature_vector_ED = extractor.execute(loaded_data["img_sa_ED_path"], loaded_data["img_sa_seg_ED_path"], label=lb)
            
            # # extract shape features for ES
            # feature_vector_ES = extractor.execute(loaded_data["img_sa_ES_path"], loaded_data["img_sa_seg_ES_path"], label=lb)
            
            # # extract diameters and volumes
        
            # if dia: # if diameter needed
            #     logger.info("Extracting diameters for {}".format(cls))
            #     # extract diameters for ES
            #     shape_features.update({f"{cls}ES3D": feature_vector_ES["original_shape_Maximum3DDiameter"].item()})  # maximum diameter in 3D
            #     shape_features.update({f"{cls}ES2DDS": feature_vector_ES["original_shape_Maximum2DDiameterSlice"].item()})  # diamter in the axial plane (plane that cuts the
            #     shape_features.update({f"{cls}ES2DDR": feature_vector_ES["original_shape_Maximum2DDiameterRow"].item()})
            #     shape_features.update({f"{cls}ES2DDC": feature_vector_ES["original_shape_Maximum2DDiameterColumn"].item()})
            #     # extract diameters for ED
            #     shape_features.update({f"{cls}ED3D": feature_vector_ED["original_shape_Maximum3DDiameter"].item()})
            #     shape_features.update({f"{cls}ED2DDS": feature_vector_ED["original_shape_Maximum2DDiameterSlice"].item()})  # diamter in the axial plane (plane that cuts the body into upper-lower halves)
            #     shape_features.update({f"{cls}ED2DDR": feature_vector_ED["original_shape_Maximum2DDiameterRow"].item()})  # diameter in the sagittal plane (plane that cuts the body into left-right halves)
            #     shape_features.update({f"{cls}ED2DDC": feature_vector_ED["original_shape_Maximum2DDiameterColumn"].item()})  # diameter in the coronal plane (plane that cuts the body into front-back halves)
                
            # if vol:
            #     logger.info("Extracting volumes for {}".format(cls))
            #     # extract volumes for ES
            #     shape_features.update({f"{cls}ES_MV": np.sum(feature_vector_ES["original_shape_MeshVolume"]) * mm_to_ml_const})  # Mesh volume is derived from triangulated surface, so its an array, its more accurate than Voxel Volume
            #     shape_features.update({f"{cls}ES_VV": (feature_vector_ES["original_shape_VoxelVolume"]) * mm_to_ml_const})  # Voxel Volume is approximate volume
            #     # extract volumes for ED
            #     shape_features.update({f"{cls}ED_MV": np.sum(feature_vector_ED["original_shape_MeshVolume"]) * mm_to_ml_const})
            #     shape_features.update({f"{cls}ED_VV": (feature_vector_ED["original_shape_VoxelVolume"]) * mm_to_ml_const})
            #     # caclculate Ejection Fraction & Stroke Volume
            #     shape_features.update({f"{cls}_SV": shape_features[f"{cls}ED_MV"] - shape_features[f"{cls}ES_MV"]})
            #     shape_features.update({f"{cls}_EF": (shape_features[f"{cls}_SV"]/ shape_features[f"{cls}ED_VV"]) * 100})
                
        except Exception as e:
            # if f"label ({lb}) not present in mask" in str(e).lower():
            #     # features for the label are not available, fill null values
            #     fill_empty_values(shape_features, cls)
            #     logger.info(f"Fill empty values for {cls}, label: {lb}")
            # logger.error(f"Error in extracting shape-related features for {cls}")
            # with open(f"error_IDs_{loaded_data['db']}.txt", "a") as f:
            #     f.write(f"Patient >> {loaded_data['patient_id']}; error >> {e}\n")
            continue
        
def fill_values(logger, extractor, loaded_data, shape_features, cls, cph, lb, dia=True, vol=True):
    
    try:
    
        # extract shape features for cardiac phase (cph = ED, ES) and class (cls = LV, RV)
        feature_vector = extractor.execute(loaded_data[f"img_sa_{cph}_path"], loaded_data[f"img_sa_seg_{cph}_path"], label=lb)
        
        if dia: # if diameter needed
            logger.info("Extracting diameters for {}".format(cls))
            shape_features.update({f"{cls}{cph}3D": feature_vector["original_shape_Maximum3DDiameter"].item()})  # maximum diameter in 3D
            shape_features.update({f"{cls}{cph}2DDS": feature_vector["original_shape_Maximum2DDiameterSlice"].item()})  # diamter in the axial plane (plane that cuts the body into upper-lower halves)
            shape_features.update({f"{cls}{cph}2DDR": feature_vector["original_shape_Maximum2DDiameterRow"].item()})  # diameter in the sagittal plane (plane that cuts the body into left-right halves)
            shape_features.update({f"{cls}{cph}2DDC": feature_vector["original_shape_Maximum2DDiameterColumn"].item()})  # diameter in the coronal plane (plane that cuts the body into front-back halves)
            
        if vol: # if volume needed
            logger.info("Extracting volumes for {}".format(cls))
            shape_features.update({f"{cls}{cph}_MV": np.sum(feature_vector["original_shape_MeshVolume"]) * mm_to_ml_const})  # Mesh volume is derived from triangulated surface, so its an array, its more accurate than Voxel Volume
            shape_features.update({f"{cls}{cph}_VV": (feature_vector["original_shape_VoxelVolume"]) * mm_to_ml_const})  # Voxel Volume is approximate volume

            # calculate Ejection Fraction & Stroke Volume
            if f"{cls}ED_MV" in shape_features.keys() and f"{cls}ES_MV" in shape_features.keys(): # if both ED and ES volumes are available, the only EF & SV can be calculated
                shape_features.update({f"{cls}_SV": shape_features[f"{cls}ED_MV"] - shape_features[f"{cls}ES_MV"]})
                shape_features.update({f"{cls}_EF": (shape_features[f"{cls}_SV"]/ shape_features[f"{cls}ED_VV"]) * 100})
            else:
                shape_features.update({f"{cls}_SV": ''})
                shape_features.update({f"{cls}_EF": ''})
            
    except Exception as e:
            if f"label ({lb}) not present in mask" in str(e).lower():
                # features for the label are not available, fill null values
                fill_empty_values(shape_features, cls, cph)
                logger.info(f"Fill empty values for {cls}, label: {lb}")
            logger.error(f"Error in extracting shape-related features for {cls}")
            with open(f"error_IDs_{loaded_data['db']}.txt", "a") as f:
                f.write(f"Patient >> {loaded_data['patient_id']}; error >> {e}; cph: {cph}, cls: {cls}\n")
    
    
def fill_empty_values(shape_features, cls, cph):
    
    # fill diameters for ES as Empty
    shape_features.update({f"{cls}{cph}3D": ''})  # maximum diameter in 3D
    shape_features.update({f"{cls}{cph}2DDS": ''})  # diamter in the axial plane (plane that cuts the
    shape_features.update({f"{cls}{cph}2DDR": ''})
    shape_features.update({f"{cls}{cph}2DDC": ''})
    
    # fill volumes for ES as Empty
    shape_features.update({f"{cls}{cph}_MV": ''})  # Mesh volume is derived from triangulated surface, so its an array, its more accurate than Voxel Volume
    shape_features.update({f"{cls}{cph}_VV": ''})  # Voxel Volume is approximate volume

    # caclculate Ejection Fraction & Stroke Volume, empty values
    shape_features.update({f"{cls}_SV": ''})
    shape_features.update({f"{cls}_EF": ''})
                

def calculate_volumes(vol_seg_ed, vol_seg_es, pixdim):
    """
        Calculate volumes and derived metrics (LVESV, LVEDV, LVSV, LVEF) for ground truth and predictions.

        Parameters:
            vol_seg_ed (np.ndarray): Ground truth End-Diastolic phase volumes, with shape (ZZ, MM, NN), 1: LV and 3: RV
            vol_seg_es (np.ndarray): Ground truth End-Systolic phase volumes.
            pixdim (np.ndarray): Pixel dimensions in mm (length 4, with [time, x, y, z]).

        Returns:
            dict: Dictionary containing calculated volumes for ground truth and predictions.
    """

    vol_dict = {}
    
    if len(pixdim) != 4:
        pixdim = np.append(pixdim, [1])  # Add time dimension if not present

    # Extract spatial dimensions and calculate volume per voxel in ml
    volume_per_pix = pixdim[0] * pixdim[1] * pixdim[2] * mm_to_ml_const # Convert mm³ to ml

    # Filter zero slices for all inputs
    # any_op = np.any(vol_seg_es != 0, axis=(0, 1))
    # nz_op = np.nonzero(any_op)
    id_es_non_zero = np.nonzero(np.any(vol_seg_es != 0, axis=(0, 1)))[0]  # Get non-zero slices first, then get indices of those slices
    id_ed_non_zero = np.nonzero(np.any(vol_seg_ed != 0, axis=(0, 1)))[0]
    vol_seg_es = vol_seg_es[:, :, id_es_non_zero]
    vol_seg_ed = vol_seg_ed[:, :, id_ed_non_zero]

    # Calculate metrics for ground truth and predictions for RIGHT VENTRICLE
    # logger.info(f"Calculating volume metrics")
    vol_dict['LVESV'] = np.sum(vol_seg_es == 1, axis=(0, 1, 2)) * volume_per_pix  # Left Ventricle End-Systolic Volume
    vol_dict['LVEDV'] = np.sum(vol_seg_ed == 1, axis=(0, 1, 2)) * volume_per_pix  # Left Ventricle End-Diastolic Volume
    if vol_dict['LVEDV'] and vol_dict['LVESV']:
        vol_dict['LVSV'] = vol_dict['LVEDV'] - vol_dict['LVESV']  # Left Ventricle Stroke Volume
        vol_dict['LVEF'] = vol_dict['LVSV'] / vol_dict['LVEDV'] * 100  # Left Ventricle Ejection Fraction
    else:
        vol_dict['LVSV'] = ""
        vol_dict['LVEF'] = ""

    # Calculate metrics for ground truth and predictions for RIGHT VENTRICLES
    vol_dict['RVESV'] = np.sum(vol_seg_es == 3, axis=(0, 1, 2)) * volume_per_pix  # Right Ventricle End-Systolic Volume
    vol_dict['RVEDV'] = np.sum(vol_seg_ed == 3, axis=(0, 1, 2)) * volume_per_pix  # Right Ventricle End-Diastolic Volume
    
    if vol_dict['RVEDV'] and vol_dict['RVESV']:
        vol_dict['RVSV'] = vol_dict['RVEDV'] - vol_dict['RVESV']  # Right Ventricle Stroke Volume
        vol_dict['RVEF'] = vol_dict['RVSV'] / vol_dict['RVEDV'] * 100  # Right Ventricle Ejection Fraction
    else:
        vol_dict['RVSV'] = ""
        vol_dict['RVEF'] = ""
        
    vol_dict['myoc_ESV'] = np.sum(vol_seg_es == 2, axis=(0, 1, 2)) * volume_per_pix  # Myocardial volume/thickness at ES
    vol_dict['myoc_EDV'] = np.sum(vol_seg_ed == 2, axis=(0, 1, 2)) * volume_per_pix  # Myocardial volume/thickness at ED
    
    if vol_dict['myoc_EDV'] and vol_dict['myoc_ESV']:
        vol_dict['myoc_expand_vol'] = vol_dict['myoc_ESV'] - vol_dict['myoc_EDV']  
        vol_dict['myoc_expand_%'] = vol_dict['myoc_expand_vol'] / vol_dict['myoc_EDV'] * 100  # Myocardial expansion percentage from ED to ES
    else:
        vol_dict['myoc_expand_vol'] = ""
        vol_dict['myoc_expand_%'] = ""
    
    return vol_dict

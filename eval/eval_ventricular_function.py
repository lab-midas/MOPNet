import numpy as np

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

    # Extract spatial dimensions and calculate volume per voxel in ml
    volume_per_pix = pixdim[1] * pixdim[2] * pixdim[3] * 1e-3 # Convert mm³ to ml

    # Filter zero slices for all inputs
    id_es_non_zero = np.nonzero(np.any(vol_seg_es != 0, axis=(1, 2)))[0]
    id_ed_non_zero = np.nonzero(np.any(vol_seg_ed != 0, axis=(1, 2)))[0]
    vol_seg_es = vol_seg_es[id_es_non_zero]
    vol_seg_ed = vol_seg_ed[id_ed_non_zero]

    # Calculate metrics for ground truth and predictions
    vol_dict['LVESV'] = np.sum(vol_seg_es == 1, axis=(0, 1, 2)) * volume_per_pix
    vol_dict['LVEDV'] = np.sum(vol_seg_ed == 1, axis=(0, 1, 2)) * volume_per_pix
    vol_dict['LVSV'] = vol_dict['LVEDV'] - vol_dict['LVESV']
    vol_dict['LVEF'] = vol_dict['LVSV'] / vol_dict['LVEDV'] * 100

    vol_dict['RVESV'] = np.sum(vol_seg_es == 3, axis=(0, 1, 2)) * volume_per_pix
    vol_dict['RVEDV'] = np.sum(vol_seg_ed == 3, axis=(0, 1, 2)) * volume_per_pix
    vol_dict['RVSV'] = vol_dict['RVEDV'] - vol_dict['RVESV']
    vol_dict['RVEF'] = vol_dict['RVSV'] / vol_dict['RVEDV'] * 100

    return vol_dict


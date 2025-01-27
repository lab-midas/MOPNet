import numpy as np
import hausdorff
import cv2
from math import sqrt


def dice_score(vol1, vol2, num_classes=4):
    dice_scores = []
    for i in range(1,num_classes):
        vol1_class = (vol1 == i).astype(np.uint8)
        vol2_class = (vol2 == i).astype(np.uint8)
        intersection = np.sum(vol1_class * vol2_class)
        sum_vol1_class = np.sum(vol1_class)
        sum_vol2_class = np.sum(vol2_class)
        dice = (2.0 * intersection) / (sum_vol1_class + sum_vol2_class + 1e-7)
        dice_scores.append(dice)
    return dice_scores


def hausdorff_distance(vol1, vol2, num_classes=4, dx=1.9*sqrt(2)):
    hdd_scores = []
    dim, x, y = vol1.shape
    for i in range(1,num_classes):
        vol1_class = (vol1 == i).astype(np.uint8)
        vol2_class = (vol2 == i).astype(np.uint8)
        hdd = dx*hausdorff.hausdorff_distance(vol1_class.reshape(dim*x, y), vol2_class.reshape(dim*x, y) , distance='euclidean')
        hdd_scores.append(hdd)
    return hdd_scores


def mean_distance(vol1, vol2, num_classes=4, dx=1.9*sqrt(2)):
    md_distances = []
    Z, X, Y = vol1.shape
    for k in range(1,num_classes):
        vol1_class = (vol1 == k).astype(np.uint8)
        vol2_class = (vol2 == k).astype(np.uint8)
        table_md = []
        for z in range(Z):
            # Binary mask at this slice
            slice_A = vol1_class[z, :, :].astype(np.uint8)
            slice_B = vol2_class[z, :, :].astype(np.uint8)
            # The distance is defined only when both contours exist on this slice
            if np.sum(slice_A) > 0 and np.sum(slice_B) > 0:
                # Find contours and retrieve all the points
                contours, _ = cv2.findContours(slice_A, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                pts_A = contours[0]
                for i in range(1, len(contours)):
                    pts_A = np.vstack((pts_A, contours[i]))
                contours, _ = cv2.findContours(slice_B, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                pts_B = contours[0]
                for i in range(1, len(contours)):
                    pts_B = np.vstack((pts_B, contours[i]))

                # Distance matrix between point sets
                M = np.zeros((len(pts_A), len(pts_B)))
                for i in range(len(pts_A)):
                    for j in range(len(pts_B)):
                        M[i, j] = np.linalg.norm(pts_A[i, 0] - pts_B[j, 0])

                # Mean distance
                md = 0.5 * (np.mean(np.min(M, axis=0)) + np.mean(np.min(M, axis=1))) * dx
                table_md += [md]

        # Return the mean distance and Hausdorff distance across 2D slices
        mean_md = np.mean(table_md) if table_md else None
        md_distances.append(mean_md)
    return md_distances
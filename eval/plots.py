import os
import json
from scipy.interpolate import make_interp_spline
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.ndimage import rotate
from scipy.ndimage import gaussian_filter
from scipy.interpolate import interp1d
from scipy.ndimage.measurements import center_of_mass
from .utils_strain import roll_to_center, _rescale_linear, _polar_grid, _inpter2, _get_lv2rv_angle, _roll_to_center
from tqdm import tqdm
from .bullseye_plot import plot_bullseye
from data.data_loader_feature_extraction import params

def plot_Err_Ecc(data_list):
    x = np.arange(len(data_list[0])) / (len(data_list[0]) - 1)
    fig, ax = plt.subplots(1, figsize=(5, 4))
    x_new = np.linspace(x.min(), x.max(), 1000)  # 300 points for a smoother curve
    # Create a cubic spline interpolation of the data
    colors = ['red', 'blue', 'violet', 'green', 'yellow', 'orange']
    labels = ['Radial', 'Circumferential']
    for i, data in enumerate(data_list):
        spline = make_interp_spline(x, data, k=3)
        y_smooth = spline(x_new)
        max_idx_data = np.argmax(np.abs(data))
        max_x_data = x[max_idx_data]
        max_val_data = data[max_idx_data]
        ax.plot(x_new, y_smooth, color=colors[i], label=labels[i])
        # Mark the max of data1 and min of data2 on the plot
        ax.scatter(max_x_data, max_val_data, color=colors[i], marker='o', zorder=5, label='')
    # ax.set_ylim(-0.09,0.24)
    ax.set_xlim(-0.0, 1.0)
    sns.set(font_scale=1.2)
    ax.legend()


def plot_E_on_img(img, mask_es, ES, Myo_label, slice_z, E, map):
    img_es = np.transpose(img[:, ES], (1, 2, 0))
    cx, cy, cz = center_of_mass(mask_es == 1)
    img_es = roll_to_center(img_es, cx, cy)
    mask_roll = roll_to_center(mask_es, cx, cy)
    mask_E = E[:, :, :, ES].mean(2)
    mask_E[mask_roll[..., ES] != Myo_label] = 0
    plt.imshow(img_es[..., slice_z], cmap='gray')
    plt.imshow(np.ma.masked_where(mask_E != Myo_label, mask_E), cmap=map)
    plt.axis('off')
    plt.colorbar()
    plt.show()
    

def convert_to_aha4d(tensor, mask):
    """
       Transforms 3D tensor into AHA standardized coordinate system. The tensor can be Err or Ecc.
       (this is same as project_to_aha_polar_map function in PolarMap class, without _project_to_aha_polar_map function)

       Args:
           tensor: 3D strain tensor array Err or Ecc.
           mask: 3D segmentation mask.

       Returns:
           Processed tensor and mask in AHA coordinates.
       """

    Tensor = tensor.copy()
    Mask = mask.copy()

    Tensor[Mask != 2, :] = 0  # Set non-myocardial regions to zero in the tensor

    # rotate to have RV center of mass on the right
    angle = _get_lv2rv_angle(Mask)
    Tensor = rotate(Tensor, -angle, reshape=False, order=0)
    Mask = rotate(Mask, -angle, reshape=False, order=1).clip(0, 3).round()

    # roll to center
    cx, cy = center_of_mass(Mask > 1)[:2]
    Tensor = np.flipud(np.rot90(_roll_to_center(Tensor, cx, cy)))
    Mask = np.flipud(np.rot90(_roll_to_center(Mask, cx, cy)))

    # remove slices that do not contain tissue labels
    ID = Mask.sum(axis=(0, 1)) > 0
    Mask = Mask[:, :, ID]
    Tensor = Tensor[:, :, ID]

    return Tensor, Mask


class PolarMap():

    def __init__(self, Err, Ecc, mask):
        """ Plot Err and Ecc in a PolarMap using a segmentation of the heart as reference.
            Assuming mask==2 yields the myocardium labels.
        """

        self.Err = Err
        self.Ecc = Ecc
        self.mask = mask
        self.V_err = None
        self.V_ecc = None
        
    def save_polar_map(self, save_npy_path, subject_name=None, database=None, data=None):
        
        V_err = self.V_err.copy()
        V_ecc = self.V_ecc.copy()
        
        # save V_err/V_ecc is the polar map for Err
        if os.path.exists(os.path.join(save_npy_path, f"{data}.npy")):
            print(f"{data}.npy already exists. Skipping.") 
        else:
            np.save(os.path.join(save_npy_path, f"{data}.npy"), locals()[data])
            

    def project_to_aha_polar_map(self, save_npy_path, label=2, subject_name=None, database=None, save_polarmap=False):
        """  Projects the strain data onto an AHA polar map."""
        try:
            
            # Projects strain data onto an AHA polar map
            Err = self.Err.copy()
            Ecc = self.Ecc.copy()
            mask = self.mask.copy()

            # Filters strain tensors to include only the myocardium (label=2)
            Err[mask != label] = 0
            Ecc[mask != label] = 0

            #plt.imshow(mask[:, :, 6])
            #plt.show()

            # rotate to have RV center of mass on the right
            angle = _get_lv2rv_angle(mask)
            Ecc = rotate(Ecc, -angle, reshape=False, order=0)
            Err = rotate(Err, -angle, reshape=False, order=0)
            mask = rotate(mask, -angle, reshape=False, order=1).clip(0, 3).round()
        

            # roll to center ( no need to flipud and rot90, as the image is already rotated)
            # cx, cy = center_of_mass(mask > 1)[:2]
            # Ecc = np.flipud(np.rot90(_roll_to_center(Ecc, cx, cy)))
            # Err = np.flipud(np.rot90(_roll_to_center(Err, cx, cy)))
            # mask = np.flipud(np.rot90(_roll_to_center(mask, cx, cy)))


            # remove slices that do not contain tissue labels
            ID = mask.sum(axis=(0, 1)) > 0
            mask = mask[:, :, ID]
            Err = Err[:, :, ID]  # remove slices that do not contain tissue labels
            Ecc = Ecc[:, :, ID]
            Err = Err.transpose((2, 0, 1))  # (slc x MM x NN)  but only non-zero slices
            Ecc = Ecc.transpose((2, 0, 1))  # (slc x MM x NN)  but only non-zero slices

            # Uses interpolation to resample strain values over polar grid coordinates
            print("calculating V_err ... for radial strain")
            if save_polarmap and os.path.exists(os.path.join(save_npy_path, f"V_err.npy")):
                print(f"V_err.npy already exists. Skipping.") 
            elif save_polarmap: # file does not exist
                self.V_err = self._project_to_aha_polar_map(Err)  # returns Polar Map adapted to AHA coordinates 3D array (nz, nphi/dphi, nrad)
                np.save(os.path.join(save_npy_path, f"V_err.npy"), self.V_err)

            print("calculating V_ecc ... for circumferential strain")
            if save_polarmap and os.path.exists(os.path.join(save_npy_path, f"V_ecc.npy")):
                print(f"V_ecc.npy already exists. Skipping.") 
            elif save_polarmap:
                self.V_ecc = self._project_to_aha_polar_map(Ecc) # returns Polar Map adapted to AHA coordinates 3D array (nz, nphi/dphi, nrad)
                np.save(os.path.join(save_npy_path, f"V_ecc.npy"), self.V_ecc)  # (nz, nphi/dphi, nrad)
            
            # plt.subplot(121);plt.imshow(V_err[6,:,:], cmap='RdBu'); plt.title('AHA GRS')
            # plt.subplot(122);plt.imshow(V_ecc[6,:,:], cmap='RdBu_r'); plt.title('AHA GCS')
            # plt.savefig('V_err_ecc_nz6.png')
            # plt.close()
            
        except Exception as e:
            print(f"Error in project_to_aha_polar_map for {subject_name}: {e}")
            print("Skipping to next subject ...")
            pass
            

    def _project_to_aha_polar_map(self, E, nphi=360, nrad=100, dphi=1):
        """
            Projects the strain tensor onto an AHA-compliant polar map.

            Args:
                E: 3D strain tensor with shape (nz, height, width), where nz is the number of slices.
                nphi: Number of angular divisions for the polar grid (default: 360, corresponding to 1-degree resolution).
                nrad: Number of radial divisions for the polar grid (default: 100).
                dphi: Angular step size for the polar map segmentation (default: 1 degree).

            Returns:
                V: A 3D array with dimensions (nz, nphi/dphi, nrad) containing the strain values projected
                   onto the polar grid for each slice.
            """
        try:
            nz = E.shape[0]  # num. of short axis slices in the 3D tensor (typically from base to apex)(only non-zero slices) E >> (slc x MM x NN)
            angles = np.arange(0, nphi, dphi)
            V = np.zeros((nz, angles.shape[0], nrad))

            for rj in range(nz):
                # Upsample the 2D strain map of the current slice
                Err_q  = _inpter2(E[rj],20)

                # Get the polar grid (angles and radii) for the current slice
                PHI, R = _polar_grid(*Err_q.shape)
                PHI = PHI.ravel()
                R   = R.ravel()

                # Loop over each angular segment, for each slice, it will run 360 times
                for k, pmin in tqdm(enumerate(angles)):
                    pmax = pmin + dphi / 2.0  # Define the angular range for the current segment

                    # Get values for angle segment
                    PHI_SEGMENT = (PHI >= pmin) & (PHI <= pmax)
                    Rk = R[PHI_SEGMENT] # Radii within the angular segment
                    PHIk = PHI[PHI_SEGMENT] # Angles within the angular segment
                    Vk = Err_q.ravel()[PHI_SEGMENT] # Corresponding strain values

                    # Filter out zero-valued strain components
                    Rk = Rk[np.abs(Vk) != 0]
                    Vk = Vk[np.abs(Vk) != 0]

                    if len(Vk) == 0:  # Skip if no valid strain values in the segment
                        continue  # this might not be the best

                    # Rescale the radii to match the current slice range
                    Rk = _rescale_linear(Rk, rj, rj + 1)

                    # Define finer radial sampling for the polar grid
                    r = np.arange(rj, rj + 1, 1.0 / nrad)

                    # Interpolate strain values for finer radial resolution
                    f = interp1d(Rk, Vk, fill_value="extrapolate")
                    v = f(r)

                    # Accumulate the interpolated values into the polar map array
                    V[rj, k] += v
        except Exception as e:
            print(f"Error in _project_to_aha_polar_map: {e}")
            V = None
            pass
        return V

    def construct_polar_map(self, tensor, start=30, stop=70, sigma=12, field=None):
        """
            Constructs a polar map from a 3D tensor by applying filtering

            Args:
                tensor: 3D numpy array representing the input tensor (e.g., strain tensor or other data).
                start: Starting index for slicing along the third dimension (default: 30).
                stop: Ending index for slicing along the third dimension (default: 70).
                sigma: Standard deviation for the Gaussian filter (default: 12).

            Returns:
                E: Processed 2D array representing the polar map.
                mu: List containing the mean value of the sliced tensor and the computed 17-segment means.
        """
        try:
            # tensor >> (nz, nphi/dphi, nrad)
          
            if tensor is not None:
                E = tensor.copy()
                # mu = E[:, :, :].mean()
                mu = E[:, :, start:stop].mean()

                nz = E.shape[0]
                E = np.concatenate(np.array_split(E[:, :, start:stop], nz), axis=-1)[0]

                # Calculate the width of each segment in the merged array
                old = E.shape[1] / nz

                # Apply Gaussian filtering to each segment along the merged array
                for j in range(nz - 1):
                    xi = int(old // 2 + j * old) #  Start index of the current segment
                    xj = int(old + old // 2 + j * old) # End index of the current segment

                    # Apply Gaussian filter twice to smooth the current segment
                    E[:, xi:xj] = gaussian_filter(E[:, xi:xj], sigma=sigma, mode='wrap')
                    E[:, xi:xj] = gaussian_filter(E[:, xi:xj], sigma=sigma, mode='wrap')

                # Split the processed array back into `nz` slices along the second dimension
                E = np.stack(np.array_split(E, nz, axis=1))

                # Apply Gaussian filtering to the entire 3D array
                E = gaussian_filter(E, sigma=sigma, mode='wrap')
                E = gaussian_filter(E, sigma=sigma, mode='wrap')

                # Rearrange the slices into 4 parts (e.g., for AHA 17-segment model processing)
                E = [E[0][None]] + [E[1:3]] + np.array_split(E[3:], 2, axis=0)

                # Compute the mean of each part to consolidate the data
                E = [np.mean(E[i], axis=0) for i in range(4)]
                E = np.concatenate(E, axis=1)
                old = E.shape[1] / 4
                # Apply Gaussian filtering to segments of the concatenated map
                for j in range(3):
                    xi = int(old // 2 + j * old)
                    xj = int(old + old // 2 + j * old)
                    E[:, xi:xj] = gaussian_filter(E[:, xi:xj], sigma=sigma, mode='wrap')
                    E[:, xi:xj] = gaussian_filter(E[:, xi:xj], sigma=sigma, mode='wrap')
                # Final Gaussian filtering of the entire polar map
                E = gaussian_filter(E, sigma=sigma, mode='wrap')
                E = gaussian_filter(E, sigma=sigma, mode='wrap')

                mu = [mu] + self._get_17segments(E)
            else:
                print(f"Tensor is None for field {field}. Skipping this subject...")
                E = None
                mu = None

        except Exception as e:
            print(f"Error in construct_polar_map for field {field}: {e}")
            E = None
            mu = None

        return E, mu

    def _get_17segments(self, data):
        """
            Computes the 17-segment model by dividing input data into anatomical segments and calculating their means.

            Args:
                data: 2D or 3D array representing the polar map or similar data.

            Returns:
                c: List of mean values for the 17 segments.
            """

        # Split the data into 4 concentric regions along the last axis
        c1, c2, c3, c4 = np.array_split(data, 4, axis=-1)
        c2 = np.roll(c2, -45, 0)
        # c2 = np.roll(c2,-90,0)

        # Divide the regions into angular segments and compute their means
        c4 = [np.mean(ci) for ci in np.array_split(c4, 6, axis=0)]
        c4 = list(np.roll(np.array(c4), -1))
        c3 = [np.mean(ci) for ci in np.array_split(c3, 6, axis=0)]
        c3 = list(np.roll(np.array(c3), -1))
        c2 = [np.mean(ci) for ci in np.array_split(c2, 4, axis=0)]
        # c2 = list(np.roll(np.array(c2),-1))
        c1 = [np.mean(c1)]

        c = c4 + c3 + c2 + c1

        return c

    def _get_17segments_RC(self, data1, data2):

        def _rc(a, b):
            # return np.mean(np.abs((b-a)/b)*100)
            return np.mean(((b - a) / b) * 100)

        c1_1, c2_1, c3_1, c4_1 = np.array_split(data1, 4, axis=-1)
        c1_2, c2_2, c3_2, c4_2 = np.array_split(data2, 4, axis=-1)

        c4 = [_rc(ci1, ci2) for ci1, ci2 in zip(np.array_split(c4_1, 6, axis=0),
                                                np.array_split(c4_2, 6, axis=0))]
        c4 = list(np.roll(np.array(c4), -1))

        c3 = [_rc(ci1, ci2) for ci1, ci2 in zip(np.array_split(c3_1, 6, axis=0),
                                                np.array_split(c3_2, 6, axis=0))]
        c3 = list(np.roll(np.array(c3), -1))

        c2 = [_rc(ci1, ci2) for ci1, ci2 in zip(np.array_split(c2_1, 4, axis=0),
                                                np.array_split(c2_2, 4, axis=0))]
        c2 = list(np.roll(np.array(c2), -1))
        c1 = [_rc(c1_1, c1_2)]

        c = c4 + c3 + c2 + c1

        return c


def plot_AHA(Err_es, Ecc_es, mask, database, subject_name, start_plot=False, save_polarmap=False):
    try:  
        
        if start_plot:
            # initialize the PolarMap class
            polar_map = PolarMap(Err_es, Ecc_es, mask)
            
            save_path = os.path.join(os.getcwd(), params["database_paths"]["aha_plot_path"], database, subject_name) 
            if os.path.exists(save_path):
                print(f"Directory {save_path} already exists. Skipping creation.") 
            else:
                os.makedirs(save_path, exist_ok=True)
                        
            if not save_polarmap:  # load the saved polar map
                results = dict()
                results["V_err"] = np.nan_to_num(np.load(os.path.join(save_path, "V_err.npy")))
                results["V_ecc"] = np.nan_to_num(np.load(os.path.join(save_path, "V_ecc.npy")))
                
                E_rr, mu_err = polar_map.construct_polar_map(results["V_err"], start=30, stop=70, sigma=12, field="V_err")
                plot_bullseye(subject_name, E_rr, mu_err, savepath=os.path.join(save_path, "Err_bullseye"), cmap='inferno', label='GPRS (%)')
                
                E_cc, mu_ecc = polar_map.construct_polar_map(results["V_ecc"], start=30, stop=70, sigma=12, field="V_ecc")
                plot_bullseye(subject_name, E_cc, mu_ecc, savepath=os.path.join(save_path, "Ecc_bullseye"), cmap='viridis', label='GPCS (%)')
                
            else:  
                # project the Err, Ecc strain tensor into polar map
                polar_map.project_to_aha_polar_map(save_path, label=2, subject_name=subject_name, database=database, save_polarmap=save_polarmap) # 2 is the label for myocardium
                
                # construct the polar map & obtain 17 segments details for Err
                E_rr, mu_err = polar_map.construct_polar_map(np.nan_to_num(polar_map.V_err), start=30, stop=70, sigma=12, field="V_err")
                plot_bullseye(subject_name, E_rr, mu_err, savepath=os.path.join(save_path, "Err_bullseye"), cmap='inferno', label='GPRS (%)')
                
                E_cc, mu_ecc = polar_map.construct_polar_map(np.nan_to_num(polar_map.V_ecc), start=30, stop=70, sigma=12, field="V_ecc")
                plot_bullseye(subject_name, E_cc, mu_ecc, savepath=os.path.join(save_path, "Ecc_bullseye"), cmap='viridis', label='GPCS (%)')
            
            # construct the polar map & obtain 17 segments details for Ecc, Plot the bullseye plot
            
            

            
            
    
    except Exception as e:
        print(f"Error in plot_AHA for {subject_name}: {e}")
        print("Skipping to next subject ...")
        pass

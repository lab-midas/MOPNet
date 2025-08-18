# Based on DeepStrain Code: https://github.com/moralesq/DeepStrain
import numpy as np
from scipy.ndimage import rotate
from scipy.ndimage import gaussian_filter
from scipy.interpolate import interp1d
from scipy.ndimage.measurements import center_of_mass
import matplotlib.pyplot as plt
from tqdm import tqdm
from .utils_strain import roll_to_center, _roll_to_center, _rescale_linear, _get_lv2rv_angle, _inpter2, _polar_grid, Tensor


class MyocardialStrain():

    def __init__(self, mask, flow):
        self.mask = mask # 3D array representing the myocardial region
        self.flow = flow

        assert len(mask.shape) == 3
        assert len(flow.shape) == 4
        assert mask.shape == flow.shape[:3]
        assert flow.shape[-1] == 3

    def calculate_strain(self, lv_label=1):
        cx, cy, cz = center_of_mass(self.mask == lv_label)
        nx, ny, nz = self.mask.shape

        self.flow_rot = roll_to_center(self.flow, cx, cy)
        self.mask_rot = roll_to_center(self.mask, cx, cy)

        ux, uy, uz = np.array_split(self.flow_rot, 3, -1)
        Uxx, Uxy, Uxz = np.gradient(np.squeeze(ux))
        Uyx, Uyy, Uyz = np.gradient(np.squeeze(uy))
        Uzx, Uzy, Uzz = np.gradient(np.squeeze(uz))

        F = Tensor(Uxx, Uxy, Uxz, Uyx, Uyy, Uyz, Uzx, Uzy, Uzz)

        F.identity_add()
        F = F.dot(F.transpose(), F)
        F.identity_subtract()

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


def convert_to_aha4d(tensor, mask):
    """
       Transforms 4D tensor into AHA standardized coordinate system.

       Args:
           tensor: 4D strain tensor array.
           mask: 3D segmentation mask.

       Returns:
           Processed tensor and mask in AHA coordinates.
       """

    Tensor = tensor.copy()
    Mask = mask.copy()

    Tensor[Mask != 2, :] = 0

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

    def project_to_aha_polar_map(self, label=2):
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

        plt.imshow(mask[:, :, 6])
        plt.show()

        # roll to center
        #cx, cy = center_of_mass(mask > 1)[:2]
        #Ecc = np.flipud(np.rot90(_roll_to_center(Ecc, cx, cy)))
        #Err = np.flipud(np.rot90(_roll_to_center(Err, cx, cy)))
        #mask = np.flipud(np.rot90(_roll_to_center(mask, cx, cy)))

        #plt.imshow(mask[:, :, 6])
        #plt.show()

        # remove slices that do not contain tissue labels
        ID = mask.sum(axis=(0, 1)) > 0
        mask = mask[:, :, ID]
        Err = Err[:, :, ID]
        Ecc = Ecc[:, :, ID]
        Err = Err.transpose((2, 0, 1))
        Ecc = Ecc.transpose((2, 0, 1))

        # Uses interpolation to resample strain values over polar grid coordinates
        print('... radial strain')
        V_err = self._project_to_aha_polar_map(Err)
        print('... circumferential strain')
        V_ecc = self._project_to_aha_polar_map(Ecc)
        results = {'V_err': V_err, 'V_ecc': V_ecc, 'mask': mask}

        return results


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
        nz = E.shape[0]
        angles = np.arange(0, nphi, dphi)
        V      = np.zeros((nz, angles.shape[0], nrad))

        for rj in range(nz):
            # Upsample the 2D strain map of the current slice
            Err_q  = _inpter2(E[rj] ,20)

            # Get the polar grid (angles and radii) for the current slice
            PHI, R = _polar_grid(*Err_q.shape)
            PHI = PHI.ravel()
            R   = R.ravel()

            # Loop over each angular segment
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
                f = interp1d(Rk, Vk)
                v = f(r)

                # Accumulate the interpolated values into the polar map array
                V[rj, k] += v

        return V

    def construct_polar_map(self, tensor, start=30, stop=70, sigma=12):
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

        E = tensor.copy()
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


if __name__ == '__main__':
    MM, NN = 256,256
    ED = 24
    flo = np.random.rand(MM,NN,2)
    mask_ed = np.random.rand(MM,NN)
    Radial = np.zeros((*mask_ed.shape, flo.shape[-1]))
    Circumferential = np.zeros((*mask_ed.shape, flo.shape[-1]))
    df_out = {'RadialStain': [], 'CircumferentialStrain': [], 'TimeFrame': []}
    Myo_label = 2
    for time_frame in range(ED):
        strain = MyocardialStrain(mask=mask_ed, flow=flo[..., time_frame, ED])
        strain.calculate_strain(lv_label=1)

        strain.Err[strain.mask_rot != Myo_label] = 0.0
        strain.Ecc[strain.mask_rot != Myo_label] = 0.0

        Radial[:, :, :, time_frame] += strain.Err
        Circumferential[:, :, :, time_frame] += strain.Ecc

        GRS = strain.Err[strain.mask_rot == Myo_label].mean()
        GCS = strain.Ecc[strain.mask_rot == Myo_label].mean()
        print(GRS, GCS)

        df_out['RadialStain'] += [GRS]
        df_out['CircumferentialStrain'] += [GCS]
        df_out['TimeFrame'] += [time_frame]

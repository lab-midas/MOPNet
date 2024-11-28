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
        self.mask = mask
        self.flow = flow

        assert len(mask.shape) == 3
        assert len(flow.shape) == 4
        assert mask.shape == flow.shape[:3]
        assert flow.shape[-1] == 3

    def calculate_strain(self, lv_label=1):
        cx, cy, cz = center_of_mass(self.mask == lv_label)
        nx, ny, nz = self.mask.shape
        # print(cx, cy, cz)

        self.flow_rot = roll_to_center(self.flow, cx, cy)
        self.mask_rot = roll_to_center(self.mask, cx, cy)

        ux, uy, uz = np.array_split(self.flow_rot, 3, -1)
        import flow_vis
        # print('flo', self.flow_rot.shape)
        Uxx, Uxy, Uxz = np.gradient(np.squeeze(ux))
        Uyx, Uyy, Uyz = np.gradient(np.squeeze(uy))
        Uzx, Uzy, Uzz = np.gradient(np.squeeze(uz))

        F = Tensor(Uxx, Uxy, Uxz, Uyx, Uyy, Uyz, Uzx, Uzy, Uzz)

        F.identity_add()
        F = F.dot(F.transpose(), F)
        F.identity_subtract()
        # print(F.asmat().shape)
        self.Err, self.Ecc, self.Erc, self.Ecr = convert_to_polar(mask=self.mask_rot, E=0.5 * F.asmat()[:, :, :, :2, :2])


def polar_grid(nx=128, ny=128):
    x, y = np.meshgrid(np.linspace(-nx // 2, nx // 2, nx), np.linspace(-ny // 2, ny // 2, ny))
    phi = (np.rad2deg(np.arctan2(y, x)) + 180).T
    r = np.sqrt(x ** 2 + y ** 2 + 1e-8)
    return phi, r


def convert_to_polar(mask, E):
    phi = polar_grid(*E.shape[:2])[0] # (MM,NN)

    Err = np.zeros(mask.shape)
    Ecc = np.zeros(mask.shape)
    Erc = np.zeros(mask.shape)
    Ecr = np.zeros(mask.shape)
    for k in range(mask.shape[-1]):
        cos = np.cos(np.deg2rad(phi))
        sin = np.sin(np.deg2rad(phi))

        Exx, Exy, Eyx, Eyy = E[:, :, k, 0, 0], E[:, :, k, 0, 1], E[:, :, k, 1, 0], E[:, :, k, 1, 1]
        Err[:, :, k] += cos * (cos * Exx + sin * Exy) + sin * (cos * Eyx + sin * Eyy)
        Ecc[:, :, k] += -sin * (-sin * Exx + cos * Exy) + cos * (-sin * Eyx + cos * Eyy)
        Erc[:, :, k] += cos * (-sin * Exx + cos * Exy) + sin * (-sin * Eyx + cos * Eyy)
        Ecr[:, :, k] += -sin * (cos * Exx + sin * Exy) + cos * (cos * Eyx + sin * Eyy)

    # fig, ax = plt.subplots(1,2)
    # ax[0].imshow(Ecc[:,:,4])
    # ax[1].imshow(Err[:,:,4])
    # plt.show()

    return np.abs(Err), -np.abs(Ecc), Erc, Ecr


def convert_to_aha4d(tensor, mask):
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

        Err = self.Err.copy()
        Ecc = self.Ecc.copy()
        mask = self.mask.copy()

        Err[mask != label] = 0
        Ecc[mask != label] = 0

        # rotate to have RV center of mass on the right
        # angle = _get_lv2rv_angle(mask)
        # Ecc = rotate(Ecc, -angle, reshape=False, order=0)
        # Err = rotate(Err, -angle, reshape=False, order=0)
        # mask = rotate(mask, -angle, reshape=False, order=1).clip(0, 3).round()

        # roll to center
        # cx, cy = center_of_mass(mask > 1)[:2]
        # Ecc = np.flipud(np.rot90(_roll_to_center(Ecc, cx, cy)))
        # Err = np.flipud(np.rot90(_roll_to_center(Err, cx, cy)))
        # mask = np.flipud(np.rot90(_roll_to_center(mask, cx, cy)))

        #plt.imshow(Err[: ,: ,6])
        #plt.show()

        # remove slices that do not contain tissue labels
        ID = mask.sum(axis=(0, 1)) > 0
        mask = mask[:, :, ID]
        Err = Err[:, :, ID]
        Ecc = Ecc[:, :, ID]

        Err = Err.transpose((2, 0, 1))
        Ecc = Ecc.transpose((2, 0, 1))
        print('... radial strain')
        V_err = self._project_to_aha_polar_map(Err)
        print('... circumferential strain')
        V_ecc = self._project_to_aha_polar_map(Ecc)
        results = {'V_err': V_err, 'V_ecc': V_ecc, 'mask': mask}

        return results


    def _project_to_aha_polar_map(self, E, nphi=360, nrad=100, dphi=1):

        nz = E.shape[0]
        angles = np.arange(0, nphi, dphi)
        V      = np.zeros((nz, angles.shape[0], nrad))

        for rj in range(nz):

            Err_q  = _inpter2(E[rj] ,20)

            PHI, R = _polar_grid(*Err_q.shape)
            PHI = PHI.ravel()
            R   = R.ravel()

            for k, pmin in tqdm(enumerate(angles)):
                pmax = pmin + dphi / 2.0

                # Get values for angle segment
                PHI_SEGMENT = (PHI >= pmin) & (PHI <= pmax)
                Rk = R[PHI_SEGMENT]
                PHIk = PHI[PHI_SEGMENT]
                Vk = Err_q.ravel()[PHI_SEGMENT]

                Rk = Rk[np.abs(Vk) != 0]
                Vk = Vk[np.abs(Vk) != 0]

                if len(Vk) == 0:
                    continue  # this might not be the best
                Rk = _rescale_linear(Rk, rj, rj + 1)

                r = np.arange(rj, rj + 1, 1.0 / nrad)
                f = interp1d(Rk, Vk)
                v = f(r)

                V[rj, k] += v

        return V

    def construct_polar_map(self, tensor, start=30, stop=70, sigma=12):

        E = tensor.copy()
        mu = E[:, :, start:stop].mean()

        nz = E.shape[0]
        E = np.concatenate(np.array_split(E[:, :, start:stop], nz), axis=-1)[0]

        old = E.shape[1] / nz * 1.
        for j in range(nz - 1):
            xi = int(old // 2 + j * old)
            xj = int(old + old // 2 + j * old)
            E[:, xi:xj] = gaussian_filter(E[:, xi:xj], sigma=sigma, mode='wrap')
            E[:, xi:xj] = gaussian_filter(E[:, xi:xj], sigma=sigma, mode='wrap')

        E = np.stack(np.array_split(E, nz, axis=1))

        E = gaussian_filter(E, sigma=sigma, mode='wrap')
        E = gaussian_filter(E, sigma=sigma, mode='wrap')

        E = [E[0][None]] + [E[1:3]] + np.array_split(E[3:], 2, axis=0)

        E = [np.mean(E[i], axis=0) for i in range(4)]
        E = np.concatenate(E, axis=1)

        old = E.shape[1] / 4
        for j in range(3):
            xi = int(old // 2 + j * old)
            xj = int(old + old // 2 + j * old)
            E[:, xi:xj] = gaussian_filter(E[:, xi:xj], sigma=sigma, mode='wrap')
            E[:, xi:xj] = gaussian_filter(E[:, xi:xj], sigma=sigma, mode='wrap')

        E = gaussian_filter(E, sigma=sigma, mode='wrap')
        E = gaussian_filter(E, sigma=sigma, mode='wrap')

        mu = [mu] + self._get_17segments(E)

        return E, mu

    def _get_17segments(self, data):
        c1, c2, c3, c4 = np.array_split(data, 4, axis=-1)
        c2 = np.roll(c2, -45, 0)
        # c2 = np.roll(c2,-90,0)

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

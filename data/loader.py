import os.path
import pandas as pd
import torch.utils.data as data
import torch
import numpy as np
from random import shuffle
import h5py
import nibabel as nib
import random
from .utils import IFFTNc, crop, crop_center, zpad

try:
    from merlinpy.datapipeline.sampling import  VISTA
    print('successfully imported MERLIN')
except:
    print('MERLIN package is not installed')


class BaseDataset(data.Dataset):
    """Base Function to create new datatset"""

    def __init__(self, config, mode='train', group="pairwise", repeator=False):
        self.mode = mode
        self.data_root_dir = config['data_dir']
        self.kdata_root_dir = config['kdata_dir']
        self.csv = config['csv']
        self.R_list = config['R_list']
        self.mask_root_dir = config['mask_root_dir']
        self.data_amount = config['data_amount'] if mode == 'train' else 28
        self.sampling = config['sampling']
        self.data_head = config['data_head']
        self.segmentation = config['segmentation']
        self.recon_dir = config['recon_dir']
        self.num_group_frames = config['num_neighbouring'] if group == "groupwise" else 0
        self.repeator = repeator

        # initialize lists
        self.list_info = []
        self.img_list = []
        self.img_fully_list = []
        self.seg_ed_list = []
        self.seg_es_list = []

        # fill data lists
        if self.R_list == [1]:
            self.create_list_data_recon()
        else:
            self.create_list_data()

        print(len(self.list_info), 'is the list of the files length')

    def read_h5_file(self, path):
        with h5py.File(path, 'r') as f:
            return np.abs(f['dImgC'][:])

    def read_np_file(self, path):
        return np.load(path)

    def read_nib_file(self, path):
        return nib.load(path).get_fdata()

    def list_creation(self):
        data_info = pd.read_csv(self.csv)
        files_all = data_info.filename.tolist()

        if self.mode == 'train':
            shuffle(files_all)
            num_per_r = len(files_all) // len(self.R_list)

        else:
            num_per_r = len(files_all)

        r = len(files_all) % len(self.R_list)
        list_R_files = []
        offset = 0
        num_used = 0
        for ind, R in enumerate(self.R_list):
            begin = ind * num_per_r + offset
            end = (ind + 1) * num_per_r + offset
            if r:
                end += 1
                r -= 1
                offset += 1
            num_used += len(files_all[begin:end])
            list_R_files.append(files_all[begin:end])

        print('given files', len(files_all), 'used files', num_used)
        print('number of subjects per acceleration', num_per_r)
        print('dict_R_files', list_R_files)
        return list_R_files

    def create_list_data_h5(self):
        data_info = pd.read_csv(self.csv)
        files_all = data_info[self.data_head].tolist()  # filename

        if self.mode == 'train':
            shuffle(files_all)
            num_per_r = len(files_all) // len(self.R_list)

        else:
            num_per_r = len(files_all)

        r = len(files_all) % len(self.R_list)
        list_R_files = []
        offset = 0
        num_used = 0
        for ind, R in enumerate(self.R_list):
            begin = ind * num_per_r + offset
            end = (ind + 1) * num_per_r + offset
            if r:
                end += 1
                r -= 1
                offset += 1
            num_used += len(files_all[begin:end])
            list_R_files.append(files_all[begin:end])

        print('given files', len(files_all), 'used files', num_used)
        print('number of subjects per acceleration', num_per_r)
        print('dict_R_files', list_R_files)
        n = 0
        index_us = 0
        index_fully = 0
        for ind, files in enumerate(list_R_files):
            R = self.R_list[ind]
            print(f'reading R{R} files {files}')
            for ind, filename in enumerate(files):
                if n > self.data_amount - 1:
                    break
                f_name = filename.split('.')[0]

                path = f"{self.data_root_dir}/h5/{f_name}.h5"

                data_fully = self.read_h5_file(path)

                if R == 1:
                    data = np.abs(data_fully)
                else:
                    r_path = f"{self.data_root_dir}/{self.sampling}/R{R}/{f_name}_img.npy"
                    data = np.abs(self.read_np_file(r_path))

                data = np.abs(data)
                data_fully = np.abs(data_fully)
                n_slices, n_frames = data_fully.shape[:2]
                self.img_fully_list.append(data_fully)
                self.img_list.append(data)

                n = self.fill_list_train(n, n_slices, n_frames, index_us, index_fully)
                index_us += 1
                index_fully += 1

    def create_list_data(self):
        data_info = pd.read_csv(self.csv)
        files_all = data_info[self.data_head].values.tolist()

        if self.mode == 'train':
            shuffle(files_all)
            num_per_r = len(files_all) // len(self.R_list)

        else:
            num_per_r = len(files_all)

        r = len(files_all) % len(self.R_list)
        list_R_files = []
        offset = 0
        num_used = 0
        for ind, R in enumerate(self.R_list):
            begin = ind * num_per_r + offset
            end = (ind + 1) * num_per_r + offset
            if r:
                end += 1
                r -= 1
                offset += 1
            num_used += len(files_all[begin:end])
            list_R_files.append(files_all[begin:end])
        print('given files', len(files_all), 'used files', num_used)
        print('number of subjects per acceleration', num_per_r)

        index_us = 0
        index_fully = 0
        for ind, files in enumerate(list_R_files):
            n = 0
            R = self.R_list[ind]
            print(f'reading R{R} files: count = {len(files)}')
            for ind, data_detail in enumerate(files):
                ed = 0
                es = 0
                if n > self.data_amount - 1:
                    print(" max data amount reached")
                    break
                else:
                    data_fully = self.read_fully_data(data_detail)
                    n_slices, n_frames, MM, NN = data_fully.shape
                    if R == 1:
                        data = np.abs(data_fully)
                    else:
                        k_fully, smap = self.read_data(data_detail)
                        data = np.abs(self.read_accel_data(k_fully, smap, (n_slices, n_frames, MM, NN), R))

                    data = np.abs(data)
                    data_fully = np.abs(data_fully)
                    n_slices, n_frames = data_fully.shape[:2]
                    self.img_fully_list.append(data_fully)
                    self.img_list.append(data)
                    # if self.segmentation:
                    seg_ed, seg_es, ed, es = self.read_seg_data(data_detail)
                    self.seg_ed_list.append(seg_ed)
                    self.seg_es_list.append(seg_es)
                    if self.mode not in ['pred']:
                        n = self.fill_list_train(n, data_detail[0], n_slices, n_frames, index_us, index_fully, ed, es)
                    else:
                        dict_i = {'subject': data_detail[0], 'idx': index_fully, 'ed': ed, 'es': es}
                        self.list_info.append(dict_i)
                    index_us += 1
                    index_fully += 1

    def create_list_data_recon(self):
        data_info = pd.read_csv(self.csv)
        files_all = data_info[self.data_head].values.tolist()

        if self.mode == 'train':
            shuffle(files_all)
            num_per_r = len(files_all) // len(self.R_list)

        else:
            num_per_r = len(files_all)

        r = len(files_all) % len(self.R_list)
        list_R_files = []
        offset = 0
        num_used = 0
        for ind, R in enumerate(self.R_list):
            list_R_files.append(files_all)
        print('given files', len(files_all), 'used files', num_used)
        print('number of subjects per acceleration', num_per_r)

        index_us = 0
        index_fully = 0
        for ind, files in enumerate(list_R_files):
            n = 0
            R = self.R_list[ind]
            print(f'reading R{R} files: count = {len(files)}')
            for ind, data_detail in enumerate(files):
                if n > self.data_amount - 1:
                    print(" max data amount reached")
                    break
                else:
                    data_fully = self.read_fully_data(data_detail)
                    n_slices, n_frames, MM, NN = data_fully.shape

                    if R == 1:
                        data = np.abs(data_fully)
                    else:
                        print('reading_accelerated')
                        data = np.load(f'{self.recon_dir}/R{R}/{data_detail[0]}.npy')
                    data = np.abs(data)
                    data_fully = np.abs(data_fully)
                    n_slices, n_frames = data_fully.shape[:2]
                    self.img_fully_list.append(data_fully)
                    self.img_list.append(data)
                    # if self.segmentation:
                    seg_ed, seg_es, ed, es = self.read_seg_data(data_detail)
                    self.seg_ed_list.append(seg_ed)
                    self.seg_es_list.append(seg_es)
                    if self.mode not in ['pred']:
                        n = self.fill_list_train(n, data_detail[0], n_slices, n_frames, index_us, index_fully, ed, es)
                    else:
                        dict_i = {'subject': data_detail[0], 'idx': index_fully, 'ed': ed, 'es': es}
                        self.list_info.append(dict_i)
                    index_us += 1
                    index_fully += 1

    def read_fully_data(self, data_detail):
        raise NotImplementedError

    def read_data(self, data_detail):
        f_name = data_detail[0]
        with h5py.File(f"{self.kdata_root_dir}/h5/{f_name}.h5", 'r') as f:
            kspace = f['dKspace'][:]
            smaps = f['dMap'][:]
        return kspace, smaps

    def read_seg_data(self, data_detail):
        raise NotImplementedError

    def read_accel_data(self, k_space_fully, smap, shape_in, R):
        print('\nloading mask for R ', R)
        sd = random.randint(1, 20)
        nSlices, nFrames, _, NN = shape_in
        mask_last_name = 'mask_VISTA_%dx%d_acc%d_%d.txt' % (NN, nFrames, R, sd)
        mask_path = os.path.join(self.mask_root_dir, mask_last_name)
        if os.path.exists(mask_path):
            mask = np.loadtxt(mask_path, dtype=int, delimiter=",")
        else:
            mask = VISTA(dim=[NN, 1, nFrames], acc=R, sd=sd).generate_mask()
        mask = np.expand_dims(np.transpose(mask), (0, 1, 3))  # nSlices, 1, nFrames, 1, N
        mask = np.repeat(mask, repeats=nSlices, axis=0)
        masked_kspace = k_space_fully * mask
        coilimg = IFFTNc(masked_kspace, axes=(-2, -1))
        data = np.abs(np.sum(np.conj(smap) * coilimg, 1))
        return data

    def fill_list_train(self, n, subject, n_slices, n_frames, index_us, index_fully, ed=0, es=0):
        for z in range(n_slices):
            for t1 in range(n_frames):
                for t2 in range(n_frames):
                    if n > self.data_amount - 1:
                        break
                    else:
                        if t1 == t2:
                            continue
                        else:
                            dict = {}
                            dict['subject'] = subject
                            dict['img_us_idx'] = index_us
                            dict['img_idx'] = index_fully
                            dict['z'] = z
                            dict['t1'] = t1
                            dict['t2'] = t2
                            dict['ed'] = ed
                            dict['es'] = es
                            self.list_info.append(dict)
                            n += 1
        return n

    def __getitem__(self, index):
        subject_dict = self.list_info[index]
        data = self.img_list[subject_dict['img_us_idx']]
        data_fully = self.img_fully_list[subject_dict['img_idx']]

        z, t1, t2, ed, es = subject_dict['z'], subject_dict['t1'], subject_dict['t2'], subject_dict['ed'], subject_dict[
            'es']

        idx1, idx2 = self.get_neighboring_frames(data.shape[1], t2)
        info = [subject_dict['subject'], z, t1, t2, idx1, idx2]
        ref_fully, mov_fully = self.img_preprocessing(info, data_fully[z, t1]), self.img_preprocessing(info, data_fully[
            z, t2])

        ref_fully = torch.from_numpy(ref_fully[None]).float()
        mov_fully = torch.from_numpy(mov_fully[None]).float()
        context_full = np.stack((self.img_preprocessing(info, data_fully[z, idx1]),
                                 self.img_preprocessing(info, data_fully[z, t2]),
                                 self.img_preprocessing(info, data_fully[z, idx2])), axis=0)
        context_full = torch.from_numpy(context_full).float()

        ref, mov = self.img_preprocessing(info, data[z, t1]), self.img_preprocessing(info, data[z, t2])

        context = np.stack((self.img_preprocessing(info, data[z, idx1]),
                            self.img_preprocessing(info, data[z, t2]),
                            self.img_preprocessing(info, data[z, idx2])), axis=0)

        ref_s = self.seg_ed_list[subject_dict['img_idx']][z]
        mov_s = self.seg_es_list[subject_dict['img_idx']][z]
        seg_ref = self.img_preprocessing(info, ref_s, normalize=False)
        seg_mov = self.img_preprocessing(info, mov_s, normalize=False)

        ref = torch.from_numpy(ref[None]).float()
        mov = torch.from_numpy(mov[None]).float()
        context = torch.from_numpy(context).float()

        seg_ref = torch.from_numpy(seg_ref[None]).float()
        seg_mov = torch.from_numpy(seg_mov[None]).float()
        es_index = torch.tensor(0)

        return (ref, mov, context), (ref_fully, mov_fully, context_full, seg_ref, seg_mov, es_index)

    def img_preprocessing(self, img):
        return NotImplementedError

    def get_neighboring_frames(self, n_frames, t):
        return NotImplementedError

    def __rmul__(self, v):
        self.list_info = v * self.list_info
        return self

    def __len__(self):
        return len(self.list_info)


class MOP_Dataset_Propagator(BaseDataset):
    """Dataset Function for MOPNet and Joint version with propagation mode"""

    def __init__(self, config, mode='train', repeator=False):
        super().__init__(config, mode, group="groupwise", repeator=repeator)

    def custom_range_array(self, start, n_frames, end):
        result = []

        # First range from start to mid
        for i in range(start, n_frames):
            result.append(i)

        # Second range from 0 to end
        for i in range(0, end):
            result.append(i)

        return np.asarray(result)

    def fill_list_train(self, n, subject, n_slices, n_frames, index_us, index_fully, ed=0, es=0):
        for z in range(n_slices):
            if not self.repeator:
                for _ in range(n_frames):
                    if n > self.data_amount - 1:
                        break

                    ## forward
                    if ed < es:
                        avg = [1 if not (x <= ed or x >= es) else 0 for x in range(es)]
                        probabilty = [1 / sum(avg) if not (x <= ed or x >= es) else 0 for x in range(es)]
                        total_indices = np.sort(
                            np.random.choice(es, self.num_group_frames, replace=False, p=probabilty)).tolist()
                        t0 = np.array([ed, total_indices[0], total_indices[1]])
                        t1 = np.array(total_indices)
                        t2 = np.array([total_indices[1], total_indices[2], es])
                    else:
                        avg = [1 if not (x <= es or x >= ed) else 0 for x in range(ed)]
                        probabilty = [1 / sum(avg) if not (x <= es or x >= ed) else 0 for x in range(ed)]
                        total_indices = np.sort(
                            np.random.choice(ed, self.num_group_frames, replace=False, p=probabilty)).tolist()
                        t0 = np.array([es, total_indices[0], total_indices[1]])
                        t1 = np.array(total_indices)
                        t2 = np.array([total_indices[1], total_indices[2], ed])

                    seg_t0 = [np.nan for _ in range(len(t0))]
                    seg_t1 = [np.nan for _ in range(len(t1))]
                    seg_t2 = [np.nan for _ in range(len(t2))]

                    seg_t0_idxs = np.where(t0 == ed)
                    if seg_t0_idxs[0].size:
                        for i in seg_t0_idxs[0]:
                            seg_t0[i] = ed

                    seg_t1_idxs = np.where(t1 == ed)
                    if seg_t1_idxs[0].size:
                        for i in seg_t1_idxs[0]:
                            seg_t1[i] = ed

                    seg_t2_idxs = np.where(t2 == ed)
                    if seg_t2_idxs[0].size:
                        for i in seg_t2_idxs[0]:
                            seg_t2[i] = ed

                    seg_t0_idxs = np.where(t0 == es)
                    if seg_t0_idxs[0].size:
                        for i in seg_t0_idxs[0]:
                            seg_t0[i] = es

                    seg_t1_idxs = np.where(t1 == es)
                    if seg_t1_idxs[0].size:
                        for i in seg_t1_idxs[0]:
                            seg_t1[i] = es

                    seg_t2_idxs = np.where(t2 == es)
                    if seg_t2_idxs[0].size:
                        for i in seg_t2_idxs[0]:
                            seg_t2[i] = es

                    dict = {}
                    dict['subject'] = subject
                    dict['img_us_idx'] = index_us
                    dict['img_idx'] = index_fully
                    dict['z'] = z
                    dict['t0'] = t0.tolist()
                    dict['t1'] = t1.tolist()
                    dict['t2'] = t2.tolist()
                    dict['seg_t0'] = seg_t0
                    dict['seg_t1'] = seg_t1
                    dict['seg_t2'] = seg_t2
                    dict['ed'] = ed
                    dict['es'] = es
                    self.list_info.append(dict)
                    print(dict['t0'], dict['t1'], dict['t2'], seg_t0, seg_t1, seg_t2)

                    # backward
                    if ed < es:
                        list_fr = self.custom_range_array(es, n_frames, ed)
                        total_indices_idx = np.sort(
                            np.random.choice(len(list_fr), self.num_group_frames, replace=False))
                        total_indices = list_fr[total_indices_idx].tolist()
                        t0 = np.array([es, total_indices[0], total_indices[1]])
                        t1 = np.array(total_indices)
                        t2 = np.array([total_indices[1], total_indices[2], ed])
                    else:
                        list_fr = self.custom_range_array(ed, n_frames, es)
                        total_indices_idx = np.sort(
                            np.random.choice(len(list_fr), self.num_group_frames, replace=False)).tolist()
                        total_indices = list_fr[total_indices_idx]
                        t0 = np.array([ed, total_indices[0], total_indices[1]])
                        t1 = np.array(total_indices)
                        t2 = np.array([total_indices[1], total_indices[2], es])

                    seg_t0 = [np.nan for _ in range(len(t0))]
                    seg_t1 = [np.nan for _ in range(len(t1))]
                    seg_t2 = [np.nan for _ in range(len(t2))]

                    seg_t0_idxs = np.where(t0 == ed)
                    if seg_t0_idxs[0].size:
                        for i in seg_t0_idxs[0]:
                            seg_t0[i] = ed

                    seg_t1_idxs = np.where(t1 == ed)
                    if seg_t1_idxs[0].size:
                        for i in seg_t1_idxs[0]:
                            seg_t1[i] = ed

                    seg_t2_idxs = np.where(t2 == ed)
                    if seg_t2_idxs[0].size:
                        for i in seg_t2_idxs[0]:
                            seg_t2[i] = ed

                    seg_t0_idxs = np.where(t0 == es)
                    if seg_t0_idxs[0].size:
                        for i in seg_t0_idxs[0]:
                            seg_t0[i] = es

                    seg_t1_idxs = np.where(t1 == es)
                    if seg_t1_idxs[0].size:
                        for i in seg_t1_idxs[0]:
                            seg_t1[i] = es

                    seg_t2_idxs = np.where(t2 == es)
                    if seg_t2_idxs[0].size:
                        for i in seg_t2_idxs[0]:
                            seg_t2[i] = es

                    dict = {}
                    dict['subject'] = subject
                    dict['img_us_idx'] = index_us
                    dict['img_idx'] = index_fully
                    dict['z'] = z
                    dict['t0'] = t0.tolist()
                    dict['t1'] = t1.tolist()
                    dict['t2'] = t2.tolist()
                    dict['seg_t0'] = seg_t0
                    dict['seg_t1'] = seg_t1
                    dict['seg_t2'] = seg_t2
                    dict['ed'] = ed
                    dict['es'] = es
                    self.list_info.append(dict)
                    print(dict['t0'], dict['t1'], dict['t2'], seg_t0, seg_t1, seg_t2)

                    n += 2
            else:
                for _ in range(n_frames):
                    if n > self.data_amount - 1:
                        break

                    probabilty = [1 / (es - 1) if x not in [ed, es] else 0 for x in range(es)]
                    t0 = np.repeat(ed, self.num_group_frames)
                    t1 = np.random.choice(es, self.num_group_frames, replace=False, p=probabilty)
                    t2 = np.repeat(es, self.num_group_frames)
                    print(self.repeator, self.num_group_frames)
                    dict = {}
                    dict['subject'] = subject
                    dict['img_us_idx'] = index_us
                    dict['img_idx'] = index_fully
                    dict['z'] = z
                    dict['t0'] = t0.tolist()
                    dict['t1'] = t1.tolist()
                    dict['t2'] = t2.tolist()
                    dict['seg_t0'] = [ed for _ in range(len(t0))]
                    dict['seg_t1'] = [np.nan for _ in range(len(t1))]
                    dict['seg_t2'] = [es for _ in range(len(t2))]
                    dict['ed'] = ed
                    dict['es'] = es
                    self.list_info.append(dict)

                    n += 1

        return n

    def __getitem__(self, index):
        if self.mode not in ['pred']:
            subject_dict = self.list_info[index]
            data = self.img_list[subject_dict['img_us_idx']]
            data_fully = self.img_fully_list[subject_dict['img_idx']]
            z = subject_dict['z']
            t0 = subject_dict['t0']
            t1 = subject_dict['t1']
            t2 = subject_dict['t2']
            seg_ed_index = subject_dict['ed']
            seg_es_index = subject_dict['es']

            idx1, idx2 = self.get_neighboring_frames(data.shape[1], t1)
            ref_fully = self.img_preprocessing(data_fully[z, t1])
            fwd_mov_fully = self.img_preprocessing(data_fully[z, t2])
            bwd_mov_fully = self.img_preprocessing(data_fully[z, t0])
            context_fully = np.stack((self.img_preprocessing(data_fully[z, idx1]),
                                      self.img_preprocessing(data_fully[z, t1]),
                                      self.img_preprocessing(data_fully[z, idx2])), axis=0)

            ref = self.img_preprocessing(data[z, t1])
            fwd_mov = self.img_preprocessing(data[z, t2])
            bwd_mov = self.img_preprocessing(data[z, t0])
            context = np.stack((self.img_preprocessing(data[z, idx1]),
                                self.img_preprocessing(data[z, t1]),
                                self.img_preprocessing(data[z, idx2])), axis=0)

            seg_ed = self.img_preprocessing(self.seg_ed_list[subject_dict['img_idx']][z], normalize=False)
            seg_es = self.img_preprocessing(self.seg_es_list[subject_dict['img_idx']][z], normalize=False)

            if self.num_group_frames == 1:
                ref = torch.from_numpy(ref[None]).float()
                fwd_mov = torch.from_numpy(fwd_mov[None]).float()
                bwd_mov = torch.from_numpy(bwd_mov[None]).float()
                context = torch.from_numpy(context).float()

                ref_fully = torch.from_numpy(ref_fully[None]).float()
                fwd_mov_fully = torch.from_numpy(fwd_mov_fully[None]).float()
                bwd_mov_fully = torch.from_numpy(bwd_mov_fully[None]).float()
                context_fully = torch.from_numpy(context_fully).float()

                seg_ed = torch.from_numpy(seg_ed[None]).float()
                seg_es = torch.from_numpy(seg_es[None]).float()
            else:
                ref = torch.from_numpy(ref[:, None]).float()
                fwd_mov = torch.from_numpy(fwd_mov[:, None]).float()
                bwd_mov = torch.from_numpy(bwd_mov[:, None]).float()
                context = torch.from_numpy(context).float()

                ref_fully = torch.from_numpy(ref_fully[:, None]).float()
                fwd_mov_fully = torch.from_numpy(fwd_mov_fully[:, None]).float()
                bwd_mov_fully = torch.from_numpy(bwd_mov_fully[:, None]).float()
                context_fully = torch.from_numpy(context_fully).float()

                seg_ed = torch.from_numpy(seg_ed[None, None]).float()
                seg_es = torch.from_numpy(seg_es[None, None]).float()

            seg_bwd_idx = torch.tensor(subject_dict['seg_t0'])
            seg_ref_idx = torch.tensor(subject_dict['seg_t1'])
            seg_fwd_idx = torch.tensor(subject_dict['seg_t2'])

            return (ref, fwd_mov, bwd_mov, context), (ref_fully, fwd_mov_fully, bwd_mov_fully, context_fully, seg_ed, seg_es, seg_ed_index, seg_es_index,seg_bwd_idx, seg_ref_idx, seg_fwd_idx)

        else:
            subject_dict = self.list_info[index]
            data = self.img_list[subject_dict['idx']]
            data_fully = self.img_fully_list[subject_dict['idx']]
            subject = subject_dict['subject']
            seg_ed_index = subject_dict['ed']
            seg_es_index = subject_dict['es']
            seg_ed = self.seg_ed_list[subject_dict['idx']]
            seg_es = self.seg_es_list[subject_dict['idx']]
            return data, data_fully, subject, (seg_es, seg_ed), (seg_es_index, seg_ed_index)


class MOP_Dataset_Propagator(MOP_Dataset_Propagator):
    """Function to ACDC Groupwise Dataset for MOPNet"""
    def __init__(self, config, mode='train', repeator=False):
        super().__init__(config, mode, repeator)
        self.img_size = config['img_size']

    def read_fully_data(self, data_detail):
        (subject, filename, filepath, ed, es) = data_detail
        print("\n###### loading", subject)
        path = os.path.join(filepath, filename)
        data_fully = np.load(path)
        # data_fully = np.transpose(data_fully, (1, 0, 2, 3))
        print("loaded image shape: ", data_fully.shape)
        return data_fully

    def read_seg_data(self, data_detail):
        (subject, filename, filepath, ed, es) = data_detail
        # ed = f"0{ed}" if ed<10 else ed
        # es = f"0{es}" if es<10 else es
        seg_ed_path = os.path.join(filepath, f"{subject}_frame{ed}_gt.nii.gz")
        seg_es_path = os.path.join(filepath, f"{subject}_frame{es}_gt.nii.gz")
        seg_ed = self.read_nib_file(seg_ed_path)
        seg_es = self.read_nib_file(seg_es_path)
        # seg_ed = np.transpose(seg_ed, (2, 1, 0))
        # seg_es = np.transpose(seg_es, (2, 1, 0))
        print("loaded labels shape: ", seg_es.shape)
        return seg_ed, seg_es, int(ed), int(es)

    # def read_accel_data(self, data_detail):
    #    raise NotImplementedError

    def get_neighboring_frames(self, n_frames, n_t):
        id1, id2 = [], []
        for t in n_t:
            idx1, idx2 = t - 1, t + 1
            if t == 0:
                idx1 = n_frames - 1
            if t == (n_frames - 1):
                idx2 = 0
            id1.append(idx1)
            id2.append(idx2)
        return id1, id2

    def img_preprocessing(self, img, normalize=True):
        if img.ndim == 3 and img.shape[0] == self.num_group_frames and self.num_group_frames != 1:
            if img.shape[-1] < self.img_size[-1] or img.shape[-2] < self.img_size[-2]:
                img = zpad(img, (img.shape[0], *self.img_size))
            img = crop_center(img, self.img_size[0], self.img_size[1])
        elif img.ndim == 4:
            if img.shape[-1] < self.img_size[-1] or img.shape[-2] < self.img_size[-2]:
                img = zpad(img, (*img.shape[0:2], *self.img_size))
            img = crop_center(img, self.img_size[0], self.img_size[1])
        else:
            img = crop(img, self.img_size)

        if normalize:
            img = (img - np.min(img)) / (np.max(img) - np.min(img))

        return img
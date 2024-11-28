import os
import torch
import numpy as np
import nibabel as nib
import data as loader
import flow_vis
import pathlib
import matplotlib.pyplot as plt
import torch.nn.functional as F
from train.warp import warp_torch
from train.losses import DiceLossMultiClass, PhotometricLoss
from train.metrics import HausdorffDistanceMuLtiClass, SSIM
from einops import rearrange
from scipy.ndimage import distance_transform_edt as edt


def weight_map_seg(seg_map_og):
    """
    Visualize the weighting used in Joint MOPNet Segnet
    """
    decay_rate = 0.05
    if seg_map_og.ndim == 5:
        B, N, C, H, W = seg_map_og.shape
        seg_map_og = np.reshape(seg_map_og, (B * N, C, H, W))
    seg_map = np.copy(seg_map_og)
    seg_map[seg_map > 0] = 1
    seg_map_inv = ~seg_map.astype(bool)
    distance_map = edt(seg_map_inv)
    weight_map = np.exp(-decay_rate * distance_map)
    return weight_map

def increase_brightness(img, value=0.5):
    img = img.copy()
    max = np.max(img)
    value = max * value
    lim = max - value
    img[img > lim] = max
    img[img <= lim] += value
    return img


def add_quiver(ax, u, stride=8, offset=None, scale=40, color='y', **kwargs):
    if offset is None:
        offset = [0, 0]
    x, y = u.shape[:2]
    gridx, gridy = np.meshgrid(np.arange(0, y, stride), np.arange(0, x, stride))
    gridx, gridy = gridx + offset[0], gridy + offset[1]
    # to make it consistent with color wheel coordinate (and also many others), uy should be negative here
    ax.quiver(gridx, gridy, u[0:x:stride, :, :][:, 0:y:stride, :][:, :, 0],
              -u[0:x:stride, :, :][:, 0:y:stride, :][:, :, 1], color=color, scale_units='inches', scale=40,
              headwidth=3)

class SpatialTransformer(torch.nn.Module):
    def __init__(self):
        super(SpatialTransformer, self).__init__()

    def forward(self, src, flow, mode='bilinear'):
        if src.dim() == 5:
            [b_1, f_1, c_1, h_1, w_1] = src.shape
            src = torch.reshape(src, (b_1 * f_1, c_1, h_1, w_1))
        if flow.dim() == 5:
            [b, f, c, h, w] = flow.shape
            flow = torch.reshape(flow, (b * f, c, h, w))
            reshape = True
        else:
            reshape = False

        shape = flow.shape[2:]

        vectors = [torch.arange(0, s) for s in shape]
        grids = torch.meshgrid(vectors)
        grid = torch.stack(grids)  # y, x, z
        grid = torch.unsqueeze(grid, 0)  # add batch
        grid = grid.type(torch.FloatTensor)
        grid = grid.cuda()
        # grid = grid

        new_locs = grid + flow

        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]

        out = F.grid_sample(src, new_locs, mode=mode)

        if reshape:
            out = rearrange(out, '(b f) c h w -> b f c h w', b=b)

        return out


def get_neighboring_frames_pairwise(n_frames, t):
    idx1, idx2 = t - 1, t + 1
    if t == 0:
        idx1 = (n_frames - 1)
    if t == (n_frames - 1):
        idx2 = 0
    return idx1, idx2

def get_neighboring_frames_groupwise(n_frames, n_t):
    id1, id2 = [], []
    for t in n_t.tolist():
        idx1, idx2 = t - 1, t + 1
        if t == 0:
            idx1 = n_frames - 1
        if t == (n_frames - 1):
            idx2 = 0
        id1.append(idx1)
        id2.append(idx2)
    return id1, id2

def get_data(img, slice_num, t1, t2, mode, img_size):
    n_slices, n_frames, h, w = img.shape
    if mode == 'pairwise':
        idx1, idx2 = get_neighboring_frames_pairwise(n_frames, t2)
        ref, mov = img_preprocessing(img[slice_num, t1], img_size), img_preprocessing(img[slice_num, t2], img_size)
        context = np.stack((img_preprocessing(img[slice_num, idx1], img_size),
                            img_preprocessing(img[slice_num, t2], img_size),
                            img_preprocessing(img[slice_num, idx2], img_size)), axis=0)
        return ref, mov, context
    elif mode == 'groupwise':
        idx1, idx2 = get_neighboring_frames_groupwise(n_frames, t2)
        ref, mov = img_preprocessing_groupwise(img[slice_num, t1], 4, img_size), img_preprocessing_groupwise(img[slice_num, t2], 4, img_size)
        context = np.stack((img_preprocessing_groupwise(img[slice_num, idx1], 4, img_size),
                            img_preprocessing_groupwise(img[slice_num, t2], 4, img_size),
                            img_preprocessing_groupwise(img[slice_num, idx2], 4, img_size)), axis=1)
        return ref, mov, context
    elif mode == 'group_vf_mofnet':
        total_index = t2.copy()
        total_index.append(t1)
        total_index.sort()
        total_index = np.array(total_index)
        N = total_index.shape
        # print(total_index)
        t0 = total_index[0:N[0]-2]
        t1 = total_index[1:N[0]-1]
        t2 = total_index[2:N[0]]

        idx1, idx2 = get_neighboring_frames_groupwise(n_frames, t1)

        bwd_mov = img_preprocessing_groupwise(img[slice_num, t0], 3, img_size)
        ref = img_preprocessing_groupwise(img[slice_num, t1], 3, img_size)
        fwd_mov = img_preprocessing_groupwise(img[slice_num, t2], 3, img_size)
        context = np.stack((img_preprocessing_groupwise(img[slice_num, idx1], 3, img_size),
                            img_preprocessing_groupwise(img[slice_num, t1], 3, img_size),
                            img_preprocessing_groupwise(img[slice_num, idx2], 3, img_size)), axis=1)
        mov = np.stack((fwd_mov, bwd_mov), axis=0)
        return ref, mov, context

def img_preprocessing(img, img_size, normalize=True):
        img = loader.utils.crop(img, img_size)
        if normalize:
            img = (img - np.min(img)) / (np.max(img) - np.min(img))
        return img

def img_preprocessing_groupwise(img, num_group_frames, img_size, normalize=True):
    if img.ndim == 3 and img.shape[0] == num_group_frames and num_group_frames != 1:
        if img.shape[-1] < img_size[-1] or img.shape[-2] < img_size[-2]:
            img = loader.utils.zpad(img, (img.shape[0], *img_size))
        img = loader.utils.crop_center(img, img_size[0], img_size[1])
    elif img.ndim == 4:
        if img.shape[-1] < img_size[-1] or img.shape[-2] < img_size[-2]:
            img = loader.utils.zpad(img, (*img.shape[0:2], *img_size))
        img = loader.utils.crop_center(img, img_size[0], img_size[1])
    else:
        img = loader.utils.crop(img, img_size)

    if normalize:
        img = (img - np.min(img)) / (np.max(img) - np.min(img))
    return img

def load_data(data_type, config=None):
    """
    Function to provide data for evaluation
    """
    data_val = dict()

    data_path = config['test_subject']['data_path']
    seg_ref_path = config['test_subject']['seg_ref_path']
    seg_mov_path = config['test_subject']['seg_mov_path']
    slice_num = config['test_subject']['slice_num']
    img_size = config['test_data_loader']['img_size']
    img_fully = np.load(data_path)
    # img_fully = np.transpose(img_fully, (1, 0, 2, 3))

    seg_ref = nib.load(seg_ref_path).get_fdata()
    # seg_ref = np.transpose(seg_ref, (2, 1, 0))

    seg_mov = nib.load(seg_mov_path).get_fdata()
    # seg_mov = np.transpose(seg_mov, (2, 1, 0))

    if data_type == "pairwise":
        t1, t2 = 1, 14
        ref_img, mov_img, context_img = get_data(img_fully, slice_num, t1, t2, data_type, img_size)
        ref_img_fully, mov_img_fully, context_img_fully = get_data(img_fully, slice_num, t1, t2, data_type, img_size)
        seg_ref = img_preprocessing(seg_ref[slice_num], img_size, normalize=False)
        seg_mov = img_preprocessing(seg_mov[slice_num], img_size, normalize=False)
        data_val["ref_img"] = torch.from_numpy(ref_img)[None, None]
        data_val["ref_img_fully"] = torch.from_numpy(ref_img_fully)[None, None]
        data_val["mov_img"] = torch.from_numpy(mov_img)[None, None]
        data_val["context_img"] = torch.from_numpy(context_img)[None]
        data_val["mov_img_fully"] = torch.from_numpy(mov_img_fully)[None, None]
        data_val["context_img_fully"] = torch.from_numpy(context_img_fully)[None]
        data_val["t1"] = t1
        data_val["t2"] = t2
        data_val["es_index"] = 14
        data_val["seg_ref"] = torch.from_numpy(seg_ref)[None, None]
        data_val["seg_mov"] = torch.from_numpy(seg_mov)[None, None]
    elif data_type == "groupwise":
        t1 = 1
        t2 = np.array([3, 6, 9, 14])
        ref_img, mov_img, context_img = get_data(img_fully, slice_num, t1, t2, data_type, img_size)
        ref_img_fully, mov_img_fully, context_img_fully = get_data(img_fully, slice_num, t1, t2, data_type, img_size)
        seg_ref = torch.from_numpy(img_preprocessing_groupwise(seg_ref[slice_num], t1, img_size, normalize=False))
        seg_mov = torch.from_numpy(img_preprocessing_groupwise(seg_mov[slice_num], t2[-1], img_size, normalize=False))
        ref_img = torch.from_numpy(ref_img).float()
        ref_img_fully = torch.from_numpy(ref_img_fully).float()
        data_val["ref_img"] = torch.repeat_interleave(ref_img[None], 4, 0)[None, :, None]
        data_val["ref_img_fully"] = torch.repeat_interleave(ref_img_fully[None], 4, 0)[None, :, None]

        data_val["mov_img"] = torch.from_numpy(mov_img)[None, :, None]
        data_val["context_img"] = torch.from_numpy(context_img)[None]
        data_val["mov_img_fully"] = torch.from_numpy(mov_img_fully)[None, :, None]
        data_val["context_img_fully"] = torch.from_numpy(context_img_fully)[None]
        data_val["t1"] = t1
        data_val["t2"] = t2
        data_val["es_index"] = 14
        data_val["seg_ref"] = torch.repeat_interleave(seg_ref[None], 4, 0)[:, None]
        data_val["seg_mov"] = torch.repeat_interleave(seg_mov[None], 4, 0)[:, None]

    elif data_type == "group_vf_mofnet":
        t1 = 6
        t2 = [9, 11, 16, 20]
        ref_img, mov_img, context_img = get_data(img_fully, slice_num, t1, t2, data_type, img_size)
        ref_img_fully, mov_img_fully, context_img_fully = get_data(img_fully, slice_num, t1, t2, data_type, img_size)
        seg_ref = img_preprocessing_groupwise(seg_ref[slice_num], t1, img_size, normalize=False)
        seg_mov = img_preprocessing_groupwise(seg_mov[slice_num], t2[-1], img_size, normalize=False)

        data_val["ref_img"] = torch.from_numpy(ref_img).float()[None, :, None]
        data_val["ref_img_fully"] = torch.from_numpy(ref_img_fully).float()[None]
        data_val["mov_img"] = torch.from_numpy(mov_img).float()[None, :, :, None]
        data_val["context_img"] = torch.from_numpy(context_img).float()[None]
        data_val["mov_img_fully"] = torch.from_numpy(mov_img_fully).float()[None, :, :, None]
        data_val["context_img_fully"] = torch.from_numpy(context_img_fully).float()[None]
        data_val["t1"] = t1
        data_val["t2"] = t2
        data_val["es_index"] = 14
        data_val["seg_ref"] = torch.from_numpy(seg_ref).float()[None, None]
        data_val["seg_mov"] = torch.from_numpy(seg_mov).float()[None, None]

    return data_val

def evaluate_ckpt(name, data_type, config, model, ckpt_path):
    """
    Function to evaluate joint MOP-UNet model
    """
    results_dir = config['trainer']['results_dir']
    name_in = config['name']
    dataset = config['group']
    data_val = load_data(data_type, config)
    save_path = f"{results_dir}/{dataset}/{name_in}_{os.path.basename(os.path.dirname(ckpt_path))}/epoch_{name}/".replace(':', '_').replace(',', '_')
    evaluate_model_joint_mopsegnet(data_type, model, ckpt_path, data_val, save_path, visualize=True, segmentation=True)
    print(f"evaluation results: {save_path}")


def evaluate_model_joint_mopsegnet(data_type, model, ckpt_path, data_val, save_path, visualize=False,
                                   segmentation=False, gif_produce=False, name=""):
    """
    Function to run evaluation and get visual and metric results of Joint mop seg model
    """

    result = ""
    ## load checkpoint
    model.cuda()
    model.eval()
    checkpoint = torch.load(ckpt_path)
    state_dict = checkpoint['state_dict']
    model.load_state_dict(state_dict)

    pathlib.Path(save_path).mkdir(parents=True, exist_ok=True)
    stn = SpatialTransformer()

    ref_img = data_val["ref_img"].float().cuda()
    ref_img_fully = data_val["ref_img_fully"].float().cuda()
    context_img = data_val["context_img"].float().cuda()
    seg_ref = data_val["seg_ref"].cuda()
    seg_mov = data_val["seg_mov"].cuda()
    mov_img = data_val["mov_img"].float().cuda()
    ndim = ref_img.ndim
    seg_ndim = seg_ref.dim()
    if ndim == 4:
        fwd_mov_img = mov_img[:, :, 0]
        bwd_mov_img = mov_img[:, :, 1]
    else:
        fwd_mov_img = mov_img[:, 0]
        bwd_mov_img = mov_img[:, 1]

    if seg_ndim == 5:
        b, f, _, h, w = seg_ref.shape
        seg_ref = torch.reshape(seg_ref, (b * f, 1, h, w)).float().cuda()
        seg_mov = torch.reshape(seg_mov, (b * f, 1, h, w)).float().cuda()

    if segmentation:
        with torch.no_grad():
            flow_pr, _, motion_mean, pred_bwd_seg, pred_ref_seg, pred_fwd_seg = model(ref_img, fwd_mov_img, bwd_mov_img,
                                                                                      context_img, test_mode=True)
            fwd_flow_pr = flow_pr[:, :, 0, ...]
            bwd_flow_pr = flow_pr[:, :, 1, ...]

        seg_metric_result, seg_metric_list = seg_metric_calculation(data_type, pred_bwd_seg[0][None],
                                                                    pred_fwd_seg[-1][None], seg_ref, seg_mov)
        result += f"\n{seg_metric_result}"

    else:
        _, flow_pr, _, motion_mean = model(ref_img, fwd_mov_img, bwd_mov_img, context_img, test_mode=True)
        fwd_flow_pr = flow_pr[:, 0, ...]
        bwd_flow_pr = flow_pr[:, 1, ...]

    flow_1_5 = (-1 * stn(bwd_flow_pr[:, 0].clone(), bwd_flow_pr[:, 0].clone()))  # reversing backward flow  5->1 to 1->5
    flow_5_14 = fwd_flow_pr[:, -1].clone()
    flow_5_1 = bwd_flow_pr[:, 0].clone()
    flow_14_5 = (-1 * stn(fwd_flow_pr[:, -1].clone(),
                          fwd_flow_pr[:, -1].clone()))  # reversing backward flow  5->1 to 1->5

    fwd_warped_ref = warp_torch(ref_img, fwd_flow_pr)
    bwd_warped_ref = warp_torch(ref_img, bwd_flow_pr)
    ref_img_ed = bwd_mov_img[:, 0].clone()
    mov_img_es = bwd_mov_img[:, -1].clone()
    warped_ed_to_ref = warp_torch(ref_img_ed, flow_1_5)
    warped_ref_to_es = warp_torch(warped_ed_to_ref, flow_5_14)

    warped_seg_ed_to_ref = warp_torch(seg_ref, flow_1_5)
    warped_seg_ref_to_es = warp_torch(warped_seg_ed_to_ref, flow_5_14)
    warped_seg_es_to_ref = warp_torch(seg_mov, flow_14_5)
    warped_seg_ref_to_ed = warp_torch(warped_seg_es_to_ref, flow_5_1)

    fwd_reg_metric_result, fwd_reg_metric_list = reg_metric_calculation(data_type, ref_img, fwd_mov_img, fwd_warped_ref,
                                                                        seg_ref, seg_mov, warped_seg_ref_to_es, "fwd")
    result += f"\n{fwd_reg_metric_result}"

    bwd_reg_metric_result, bwd_reg_metric_list = reg_metric_calculation(data_type, ref_img, bwd_mov_img, bwd_warped_ref,
                                                                        seg_mov, seg_ref, warped_seg_ref_to_ed, "bwd")
    result += f"\n{bwd_reg_metric_result}"

    ed_es_reg_metric_result, ed_es_reg_metric_list = reg_metric_calculation("pairwise", ref_img_ed, mov_img_es,
                                                                            warped_ref_to_es, seg_ref, seg_mov,
                                                                            warped_seg_ref_to_es, "ed_es")
    result += f"\n{ed_es_reg_metric_result}"

    if visualize:
        ref_img = ref_img.cpu().detach().numpy().squeeze()
        fwd_mov_img = fwd_mov_img.cpu().detach().numpy().squeeze()
        bwd_mov_img = bwd_mov_img.cpu().detach().numpy().squeeze()
        seg_ref = seg_ref.cpu().detach().numpy().squeeze()
        seg_mov = seg_mov.cpu().detach().numpy().squeeze()

        warped_seg_fwd = warped_seg_ref_to_es.cpu().detach().numpy().squeeze()
        warped_seg_bwd = warped_seg_ref_to_ed.cpu().detach().numpy().squeeze()

        fwd_warped_ref = fwd_warped_ref.cpu().detach().numpy().squeeze()
        bwd_warped_ref = bwd_warped_ref.cpu().detach().numpy().squeeze()
        fwd_flow_pr = fwd_flow_pr.cpu().detach().numpy().squeeze()
        bwd_flow_pr = bwd_flow_pr.cpu().detach().numpy().squeeze()
        ref_img_ed = ref_img_ed.cpu().detach().numpy().squeeze()
        mov_img_es = mov_img_es.cpu().detach().numpy().squeeze()
        warped_ref_ed = warped_ref_to_es.cpu().detach().numpy().squeeze()
        warped_seg_ed = warped_seg_ref_to_ed.cpu().detach().numpy().squeeze()
        if ndim > 4:
            ref_img = ref_img[-1]
            fwd_mov_img = fwd_mov_img[-1]
            bwd_mov_img = bwd_mov_img[-1]
            fwd_warped_ref = fwd_warped_ref[-1]
            bwd_warped_ref = bwd_warped_ref[-1]
            fwd_flow_pr = fwd_flow_pr[-1]
            bwd_flow_pr = bwd_flow_pr[-1]

        ref_img_fully = ref_img
        fwd_mov_img_fully = fwd_mov_img
        bwd_mov_img_fully = bwd_mov_img

        # error calculation
        fwd_mov_ref_error = fwd_mov_img - ref_img
        fwd_mov_warp_error = fwd_mov_img - fwd_warped_ref
        bwd_mov_ref_error = bwd_mov_img - ref_img
        bwd_mov_warp_error = bwd_mov_img - bwd_warped_ref
        mov_ref_ed_error = mov_img_es - ref_img_ed
        mov_warp_ed_error = mov_img_es - warped_ref_ed

        # flow image generation
        fwd_flow = np.transpose(fwd_flow_pr, (1, 2, 0))
        bwd_flow = np.transpose(bwd_flow_pr, (1, 2, 0))
        fwd_flow_img = flow_vis.flow_to_color(fwd_flow, convert_to_bgr=False)
        bwd_flow_img = flow_vis.flow_to_color(bwd_flow, convert_to_bgr=False)

        if segmentation:

            pred_bwd_seg = F.softmax(pred_bwd_seg, dim=1)
            pred_ref_seg = F.softmax(pred_ref_seg, dim=1)
            pred_fwd_seg = F.softmax(pred_fwd_seg, dim=1)
            pred_bwd_seg = pred_bwd_seg.cpu().detach().numpy().squeeze()
            pred_ref_seg = pred_ref_seg.cpu().detach().numpy().squeeze()
            pred_fwd_seg = pred_fwd_seg.cpu().detach().numpy().squeeze()
            pred_bwd_seg = np.argmax(pred_bwd_seg[0], axis=0)
            pred_ref_seg = np.argmax(pred_ref_seg[-1], axis=0)
            pred_fwd_seg = np.argmax(pred_fwd_seg[-1], axis=0)
            fig, axes = plt.subplots(1, 5, figsize=(20, 4))
            font = 10
            axes[2].set_title(f'seg_es', fontsize=font)
            axes[1].set_title(f'pred_seg_bwd', fontsize=font)
            axes[0].set_title(f'seg_ed', fontsize=font)
            axes[3].set_title(f'pred_seg_fwd', fontsize=font)
            axes[4].set_title(f'pred_seg_ref', fontsize=font)

            axes[2].imshow(seg_ref)
            axes[1].imshow(pred_bwd_seg)
            axes[1].imshow(seg_mov)
            axes[3].imshow(pred_fwd_seg)
            axes[4].imshow(pred_ref_seg)

            for i in range(5):
                axes[i].axis('off')

            plt.savefig(f"{save_path}/output_{name}_segmentation.png")

            plt.close()
        else:
            pred_ref_seg = pred_bwd_seg = pred_fwd_seg = None

        if name != "":
            name_details = name.split("_")
            print(name_details)
            fwd_name = f"fwd_{name_details[0]}_{name_details[2]}_{name_details[3]}"
            bwd_name = f"bwd_{name_details[0]}_{name_details[2]}_{name_details[1]}"
        else:
            fwd_name = "fwd_"
            bwd_name = "bwd_"

        plot_prediction_frames(fwd_name, save_path, ref_img, fwd_mov_img, fwd_mov_img_fully, seg_ref, seg_mov,
                               fwd_warped_ref, fwd_mov_ref_error, fwd_mov_warp_error, warped_seg_fwd, fwd_flow,
                               fwd_flow_img,
                               segmentation=segmentation, pred_seg_ref=pred_ref_seg, pred_seg_mov=pred_fwd_seg,
                               gif_produce=gif_produce)

        plot_prediction_frames(bwd_name, save_path, ref_img, bwd_mov_img, bwd_mov_img_fully, seg_mov, seg_ref,
                               bwd_warped_ref, bwd_mov_ref_error, bwd_mov_warp_error, warped_seg_bwd, bwd_flow,
                               bwd_flow_img,
                               segmentation=segmentation, pred_seg_ref=pred_ref_seg, pred_seg_mov=pred_bwd_seg,
                               gif_produce=gif_produce)

        plot_prediction_frames(f"ed_es_{name}", save_path, ref_img_ed, mov_img_es, mov_img_es, seg_ref, seg_mov,
                               warped_ref_ed, mov_ref_ed_error, mov_warp_ed_error, warped_seg_ed, fwd_flow,
                               fwd_flow_img,
                               segmentation=False, pred_seg_ref=None, pred_seg_mov=None, gif_produce=gif_produce)

        with open(f"{save_path}/viz_result_{name}.txt", 'w') as file:
            file.write(result)

    return [fwd_reg_metric_list, bwd_reg_metric_list], seg_metric_list


def plot_prediction_frames(name, save_path, ref_img, mov_img, mov_img_fully, seg_ref, seg_mov,
                           warped_ref, mov_ref_error, mov_warp_ref_error, warped_seg_ref, flow, flow_img,
                           segmentation=False, pred_seg_ref=None, pred_seg_mov=None, gif_produce=False, color='y'):
    """
    Function to outputs from experiments
    """

    R = 1
    font = 20

    color_flow = (flow_img.copy() - np.min(flow_img)) / (np.max(flow_img) - np.min(flow_img))

    if gif_produce:
        img_details = name.split("_")
        plt_title = f'slice={img_details[-3]} t1={img_details[-2]} t2={img_details[-1]}'
        stride = 4  # 4
        colors_strided = color_flow[::stride, ::stride, :]

        # plt.imshow(increase_brightness(ref_img), cmap='gray')
        # add_quiver(plt, flow, stride, scale=40, color=colors_strided.reshape(-1, 3))
        # plt.title(plt_title, fontsize=font)
        # plt.axis('off')
        # plt.savefig(f"{save_path}/ref_img_{name}.png")
        # plt.close()

        # plt.imshow(increase_brightness(mov_img_fully), cmap='gray')
        # plt.title(plt_title, fontsize=font)
        # plt.axis('off')
        # plt.savefig(f"{save_path}/mov_img_{name}.png")
        # plt.close()

        plt.imshow(increase_brightness(mov_img), cmap='gray')
        add_quiver(plt, flow, stride, scale=40, color=colors_strided.reshape(-1, 3))
        plt.title(plt_title, fontsize=font)
        plt.axis('off')
        plt.savefig(f"{save_path}/mov_img_{name}.png")
        plt.close()

        plt.imshow(increase_brightness(ref_img), cmap='gray')
        plt.title(plt_title, fontsize=font)
        plt.axis('off')
        plt.savefig(f"{save_path}/ref_img_{name}.png")
        plt.close()

        plt.imshow(flow_img)
        plt.title(plt_title, fontsize=font)
        plt.axis('off')
        plt.savefig(f"{save_path}/flow_{name}.png")
        plt.close()

        if segmentation:
            weight_map = weight_map_seg(pred_seg_mov)
            plt.imshow(weight_map)
            plt.title(plt_title, fontsize=font)
            plt.axis('off')
            plt.savefig(f"{save_path}/weight_{name}.png")
            plt.close()

            plt.imshow(pred_seg_mov)
            plt.title(plt_title, fontsize=font)
            plt.axis('off')
            plt.savefig(f"{save_path}/seg_{name}.png")
            plt.close()

    else:
        stride = 4
        colors_strided = color_flow[::stride, ::stride, :]
        fig, axes = plt.subplots(1, 6, figsize=(20, 4))
        axes[0].set_title(f'Reference', fontsize=font)
        axes[1].set_title(f'{name} Moving+flow', fontsize=font)
        axes[2].set_title(f'{name} Warped', fontsize=font)
        axes[3].set_title(f'{name} Prediction', fontsize=font)
        axes[4].set_title(f'{name} Original error', fontsize=font)
        axes[5].set_title(f'{name} Photometric error', fontsize=font)  # Moving- fwd warp

        axes[0].imshow(increase_brightness(ref_img), cmap='gray')
        axes[1].imshow(increase_brightness(mov_img_fully), cmap='gray')
        add_quiver(axes[1], flow, stride, scale=40, color=colors_strided.reshape(-1, 3))
        axes[2].imshow(increase_brightness(warped_ref), cmap='gray')
        axes[3].imshow(flow_img)
        ax4 = axes[4].imshow(mov_ref_error, cmap='RdBu', vmin=-1, vmax=1)
        ax5 = axes[5].imshow(mov_warp_ref_error, cmap='RdBu', vmin=-1, vmax=1)

        for i in range(6):
            axes[i].axis('off')

        plt.savefig(f"{save_path}/output_{name}_reg.png")

        plt.close()

        fig, axes = plt.subplots(1, 2, figsize=(20, 4))
        axes[0].set_title(f'{name} Original error', fontsize=font)
        axes[1].set_title(f'{name} Photometric error', fontsize=font)  # Moving- fwd warp

        ax4 = axes[0].imshow(mov_ref_error, cmap='RdBu', vmin=-1, vmax=1)
        fig.colorbar(ax4, ax=axes[0], label='error')
        ax5 = axes[1].imshow(mov_warp_ref_error, cmap='RdBu', vmin=-1, vmax=1)
        fig.colorbar(ax5, ax=axes[1], label='error')

        for i in range(2):
            axes[i].axis('off')

        plt.savefig(f"{save_path}/output_{name}_reg_error.png")

        plt.close()

        fig, axes = plt.subplots(1, 4, figsize=(20, 4))
        axes[0].set_title(f'Reference', fontsize=font)
        axes[1].set_title(f'Moving+Flow', fontsize=font)
        axes[2].set_title(f'Warped ', fontsize=font)
        axes[3].set_title('Prediction', fontsize=font)

        axes[0].imshow(seg_ref)
        axes[1].imshow(seg_mov)
        add_quiver(axes[1], flow, stride, scale=40, color=colors_strided.reshape(-1, 3))
        axes[2].imshow(warped_seg_ref)
        axes[3].imshow(flow_img)

        for i in range(4):
            axes[i].axis('off')

        plt.savefig(f"{save_path}/output_{name}_reg_seg.png")

        plt.close()

        if segmentation:
            fig, axes = plt.subplots(1, 4, figsize=(20, 4))
            axes[0].set_title(f'GT Ref', fontsize=font)
            axes[2].set_title(f'Predicted Ref', fontsize=font)
            axes[1].set_title(f'GT Mov', fontsize=font)
            axes[3].set_title(f'Predicted Mov', fontsize=font)

            axes[0].imshow(seg_ref)
            axes[2].imshow(pred_seg_ref)
            axes[1].imshow(seg_mov)
            axes[3].imshow(pred_seg_mov)

            for i in range(4):
                axes[i].axis('off')

            plt.savefig(f"{save_path}/output_segmentation.png")

            plt.close()


def reg_metric_calculation(data_type, ref_img_fully, mov_img_fully, warped_ref, seg_ref, seg_mov, warped_seg, name=""):
    """
    Function to calculate registration metric
    """
    photometric_loss = PhotometricLoss(mode="L1")
    dice_loss_fn = DiceLossMultiClass(n_class=4, weight_type="Uniform", no_bg=False, softmax=False, eps=0,
                                      sub_loss_weights=[1, 1], source_one_hot=True, loss=False)
    hd_fn = HausdorffDistanceMuLtiClass(n_class=4, no_bg=False, softmax=False, source_one_hot=True)

    photo_before_warping = photometric_loss(mov_img_fully, ref_img_fully)
    photometric_after_warping = photometric_loss(mov_img_fully, warped_ref)

    before_dice_loss, before_avg_dice_loss = dice_loss_fn(seg_ref, seg_mov)
    after_dice_loss, after_avg_dice_loss = dice_loss_fn(warped_seg.round(), seg_mov)
    before_hd_dist = hd_fn(seg_ref, seg_mov)
    after_hd_dist = hd_fn(warped_seg.round(), seg_mov)
    result = f'photo_before_{name}warping: {photo_before_warping} photometric_after_{name}warping: {photometric_after_warping}'
    result += f'\nclass dice score before {name}warping: {before_dice_loss} , after {name}warping: {after_dice_loss}'
    result += f'\navg dice score before {name}warping: {before_avg_dice_loss} , after {name}warping: {after_avg_dice_loss}'
    result += f'\nclass hausdorff distance before {name}warping: {before_hd_dist} , after {name}warping: {after_hd_dist}'
    metrics_dict = dict()
    metrics_dict["avg_dice_loss"] = after_avg_dice_loss.item()
    metrics_dict["dice_class1"] = after_dice_loss[0]
    metrics_dict["dice_class2"] = after_dice_loss[1]
    metrics_dict["dice_class3"] = after_dice_loss[2]
    metrics_dict["dice_class4"] = after_dice_loss[3]

    return result, metrics_dict


def seg_metric_calculation(data_type, pred_seg_ref, pred_seg_mov, seg_ref, seg_mov, name=""):
    """
    Function to calculate segmentation metric
    """
    dice_loss_fn = DiceLossMultiClass(n_class=4, weight_type="Uniform", no_bg=False, softmax=True, eps=1e-6,
                                      sub_loss_weights=[1, 1], loss=False)
    hd_fn = HausdorffDistanceMuLtiClass(n_class=4, no_bg=False, softmax=True, source_one_hot=False)

    dice_loss_ref, avg_dice_loss_ref = dice_loss_fn(pred_seg_ref, seg_ref)
    dice_loss_mov, avg_dice_loss_mov = dice_loss_fn(pred_seg_mov, seg_mov)

    hd_dist_ref = hd_fn(pred_seg_ref, seg_ref)
    hd_dist_mov = hd_fn(pred_seg_mov, seg_mov)

    result = f"\nclass dice score for {name} reference = {dice_loss_ref} and target = {dice_loss_mov}"
    result += f'\navg dice score {name}warping: {avg_dice_loss_ref} , {name}warping: {avg_dice_loss_mov}'
    result += f'\nclass hausdorff score {name} ref: {hd_dist_ref}'
    result += f'\nclass hausdorff score {name} mov: {hd_dist_mov}'

    metrics_dict = dict()
    metrics_dict["avg_dice_score_ref"] = avg_dice_loss_ref.item()
    metrics_dict["avg_dice_score_mov"] = avg_dice_loss_mov.item()

    metrics_dict["dice_class1_ref"] = dice_loss_ref[0]
    metrics_dict["dice_class2_ref"] = dice_loss_ref[1]
    metrics_dict["dice_class3_ref"] = dice_loss_ref[2]
    metrics_dict["dice_class4_ref"] = dice_loss_ref[3]

    metrics_dict["dice_class1_mov"] = dice_loss_mov[0]
    metrics_dict["dice_class2_mov"] = dice_loss_mov[1]
    metrics_dict["dice_class3_mov"] = dice_loss_mov[2]
    metrics_dict["dice_class4_mov"] = dice_loss_mov[3]

    return result, metrics_dict

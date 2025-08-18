"""
This code provides some of the metrics for the evaluation of the model
"""
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from train.warp import mask_to_one_hot
from scipy.ndimage import distance_transform_edt as edt
from scipy import stats
from hausdorff import hausdorff_distance
from math import exp


def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
    return gauss/gauss.sum()


def create_window(window_size, channel=1):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window


def SSIM(img1, img2, window_size=11, window=None, size_average=True, full=False, val_range=None):
    # Value range can be different from 255. Other common ranges are 1 (sigmoid) and 2 (tanh).
    if val_range is None:
        if torch.max(img1) > 128:
            max_val = 255
        else:
            max_val = 1

        if torch.min(img1) < -0.5:
            min_val = -1
        else:
            min_val = 0
        L = max_val - min_val
    else:
        L = val_range

    padd = 0
    channel, height, width = img1.size()[-3:]
    if window is None:
        real_size = min(window_size, height, width)
        window = create_window(real_size, channel=channel).to(img1.device)

    mu1 = F.conv2d(img1, window, padding=padd, groups=channel)
    mu2 = F.conv2d(img2, window, padding=padd, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=padd, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=padd, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=padd, groups=channel) - mu1_mu2

    C1 = (0.01 * L) ** 2
    C2 = (0.03 * L) ** 2

    v1 = 2.0 * sigma12 + C2
    v2 = sigma1_sq + sigma2_sq + C2
    cs = v1 / v2  # contrast sensitivity

    ssim_map = ((2 * mu1_mu2 + C1) * v1) / ((mu1_sq + mu2_sq + C1) * v2)

    if size_average:
        cs = cs.mean()
        ret = ssim_map.mean()
    else:
        cs = cs.mean(1).mean(1).mean(1)
        ret = ssim_map.mean(1).mean(1).mean(1)

    if full:
        return ret, cs
    return ret





class DiceScoreCoefficient(nn.Module):
    """Multi-Class Dice score between two inputs of segmentation"""

    def __init__(self, n_classes, source_one_hot=False):
        super(DiceScoreCoefficient, self).__init__()
        self.n_classes = n_classes
        self.source_one_hot = source_one_hot
        self.confusion_matrix = torch.zeros((self.n_classes, self.n_classes)).cuda()

    def fast_hist(self, label_true, label_pred, labels):
        mask = (label_true >= 0) & (label_true < labels)
        hist = torch.bincount(labels * label_true[mask].long() + label_pred[mask], minlength=labels ** 2,
                              ).reshape(labels, labels)
        return hist

    def _dsc(self, mat):
        diag_all = torch.sum(torch.diag(mat))
        fp_all = torch.sum(mat, dim=1)
        fn_all = torch.sum(mat, dim=0)
        tp_tn = torch.diag(mat)
        f2 = torch.zeros((self.n_classes)).float()

        for i in range(self.n_classes):
            if (fp_all[i] != 0) and (fn_all[i] != 0):
                precision = float(tp_tn[i]) / float(fp_all[i])
                recall = float(tp_tn[i]) / float(fn_all[i])
                if (precision != 0) and (recall != 0):
                    f2[i] = (2.0 * precision * recall) / (precision + recall)
        return f2

    ### main ###
    def forward(self, output, target):
        output = torch.stack(output)
        target = torch.stack(target)
        if self.source_one_hot:
            seg = output
        else:
            seg = torch.argmax(output, dim=2).unsqueeze(dim=2)

        for lt, lp in zip(target, seg):
            self.confusion_matrix += self.fast_hist(lt.flatten(), lp.flatten(), self.n_classes)

        dsc = self._dsc(self.confusion_matrix)

        return dsc


class HausdorffDistanceMuLtiClass(nn.Module):
    """Hausdorff distance between two inputs of segmentation"""

    def __init__(self, n_class=None, alpha=2.0, no_bg=False, softmax=False, source_one_hot=False):
        super(HausdorffDistanceMuLtiClass, self).__init__()
        self.n_class = n_class
        self.no_bg = no_bg
        self.softmax = softmax  # if the source inputs are in 0~1 range
        self.source_one_hot = source_one_hot
        self.alpha = alpha

    def hd_distance(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:

        if np.count_nonzero(x) == 0 or np.count_nonzero(y) == 0:
            return np.array([np.Inf])

        indexes = np.nonzero(x)
        distances = edt(np.logical_not(y))

        return np.array(np.max(distances[indexes]))

    def forward(self, source, target):
        # print(source.shape, target.shape)
        assert source.shape[0] == target.shape[0]
        assert source.shape[-2:] == target.shape[-2:]

        source = source.clone()
        target = target.clone()

        if self.n_class is None:
            self.n_class = max(torch.unique(target).max(), torch.unique(source).max()).long().item() + 1

        shape = list(source.shape)

        if self.softmax:
            source = F.softmax(source, dim=1)
        if self.source_one_hot:
            # source = mask_to_one_hot(source.view(shape[0], 1, -1), self.n_class)
            source = mask_to_one_hot(source, self.n_class)
            shape[1] = self.n_class
        # else:
        #     # source = source.view(shape[0], shape[1], -1)
        # target = mask_to_one_hot(target.view(shape[0], 1, -1), self.n_class)
        target = mask_to_one_hot(target, self.n_class)

        classes = self.n_class
        # does not consider background
        if self.no_bg:
            source = source[:, 1:, :, :]
            target = target[:, 1:, :, :]
            classes -= 1

        hausdorff_distances = []
        for class_index in range(classes):
            class_hd = []
            for i in range(shape[0]):
                pred = source[i, class_index]
                tgt = target[i, class_index]
                class_hd.append(
                    hausdorff_distance(pred.cpu().detach().squeeze().numpy(), tgt.cpu().detach().squeeze().numpy(),
                                       distance='euclidean'))
            class_avg = np.mean(np.stack(class_hd), axis=0)
            hausdorff_distances.append(class_avg)

        return hausdorff_distances


def t_test(model_a_scores, model_b_scores):
    """Perform t-test assuming equal variances"""
    t_statistic, p_value = stats.ttest_ind(model_a_scores, model_b_scores, equal_var=True)
    alpha = 0.05
    return t_statistic, p_value, p_value < alpha



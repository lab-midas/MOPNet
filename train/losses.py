import torch
import torch.nn as nn
import torch.nn.functional as F
from train.warp import mask_to_one_hot


def gradient(data):
    D_dy = data[:, :, 1:] - data[:, :, :-1]
    D_dx = data[:, :, :, 1:] - data[:, :, :, :-1]
    return D_dx, D_dy


def smooth_grad_1st(flow, image=None, boundary_awareness=False, alpha=None):
    dx, dy = gradient(flow)
    dx, dy = dx.abs(), dy.abs()
    if boundary_awareness:
        img_dx, img_dy = gradient(image)
        weights_x = torch.exp(-torch.mean(torch.abs(img_dx), 1, keepdim=True) * alpha)
        weights_y = torch.exp(-torch.mean(torch.abs(img_dy), 1, keepdim=True) * alpha)
        loss_x = weights_x * dx / 2.
        loss_y = weights_y * dy / 2.
    else:
        loss_x = dx
        loss_y = dy
    return loss_x.mean() / 2. + loss_y.mean() / 2.


def smooth_grad_2nd(flo, image=None, boundary_awareness=False, alpha=None):
    dx, dy = gradient(flo)
    dx2, dxdy = gradient(dx)
    dydx, dy2 = gradient(dy)
    eps = 1e-6
    dx2, dy2 = torch.sqrt(dx2 ** 2 + eps), torch.sqrt(dy2 ** 2 + eps)
    if boundary_awareness:
        img_dx, img_dy = gradient(image)
        weights_x = torch.exp(-torch.mean(torch.abs(img_dx), 1, keepdim=True) * alpha)
        weights_y = torch.exp(-torch.mean(torch.abs(img_dy), 1, keepdim=True) * alpha)
        loss_x = weights_x[:, :, :, 1:] * dx2
        loss_y = weights_y[:, :, 1:, :] * dy2
    else:
        loss_x = dx2
        loss_y = dy2
    return loss_x.mean() / 2. + loss_y.mean() / 2.


class Grad2D(nn.Module):
    """function for average smoothness loss within an optical flow"""

    def __init__(self, mode=1, boundary_awareness=False, alpha=10):
        super(Grad2D, self).__init__()
        self.boundary_awareness = boundary_awareness
        self.alpha = alpha
        assert mode in [1, 2]
        if mode == 2:
            self.func_smooth = smooth_grad_2nd
        elif mode == 1:
            self.func_smooth = smooth_grad_1st

    def forward(self, flow_vec, image):
        return self.func_smooth(flow_vec, image, self.boundary_awareness, self.alpha).mean()


class PhotometricLoss(torch.nn.Module):
    """function for calculation photmetric loss between two images"""

    def __init__(self, mode='L1', weight_type="uniform"):
        super(PhotometricLoss, self).__init__()
        assert mode in ('L1', 'L2')
        self.mode = mode
        self.weight_type = weight_type
        if mode == 'L1':
            self.loss_fn = torch.nn.L1Loss(reduction='none')
        elif mode == 'L2':
            self.loss_fn = torch.nn.MSELoss(reduction='none')

    def forward(self, inputs, outputs, weights=None):
        if weights is None:
            weights = torch.ones_like(inputs)  # always uniform

        if self.mode == 'L1':
            loss = (inputs - outputs).abs()  # .mean()
        else:
            loss = self.loss_fn(inputs, outputs)
        loss = (loss * weights).mean()
        return loss



class DiceLoss(nn.Module):
    """Dice loss between two input segmentation"""

    def __init__(self, class_labels):
        super(DiceLoss, self).__init__()
        self.class_labels = class_labels

    def forward(self, inputs, targets, eps=1e-7):
        assert inputs.shape == targets.shape

        dims = (1, 2, 3)
        dice_scores = torch.zeros((len(self.class_labels),), device=inputs.device)
        for ind, class_label in enumerate(self.class_labels):
            print(class_label)
            input_binary = (inputs == class_label).float()
            target_binary = (targets == class_label).float()
            intersection = torch.sum(input_binary * target_binary, dim=dims)
            union = torch.sum(input_binary, dim=dims) + torch.sum(target_binary, dim=dims)
            dice = (2. * intersection + eps) / (union + eps)  # Adding epsilon to avoid division by zero
            dice_scores[ind] = dice.mean()  # over batch
        dice_loss = 1. - dice_scores.mean()  # over class
        return dice_loss


class DiceLossMultiClass(nn.Module):
    """MuLti Class Dice loss (if loss=True(default))/Score (if loss=False) from two inputs of segmentation"""

    def __init__(self, n_class=None, sub_loss_weights=[3, 3], weight_type='Simple', no_bg=False, softmax=False,
                 source_one_hot=False, eps=1e-7, loss=True):
        super(DiceLossMultiClass, self).__init__()
        self.weight_type = weight_type
        self.n_class = n_class
        self.eps = eps
        self.no_bg = no_bg
        self.softmax = softmax  # if the source inputs are in 0~1 range
        self.source_one_hot = source_one_hot
        self.sub_loss_weights = sub_loss_weights
        self.loss = loss

    def forward(self, source, target):
        assert source.shape[0] == target.shape[0]
        assert source.shape[-2:] == target.shape[-2:]
        source = source.clone()
        target = target.clone()

        if self.n_class is None:
            self.n_class = max(torch.unique(target).max(), torch.unique(source).max()).long().item() + 1

        shape = list(source.shape)

        if self.softmax:
            source = F.softmax(source, dim=1)

        # flat the spatial dimensions
        if self.source_one_hot:
            source = mask_to_one_hot(source.view(shape[0], 1, -1), self.n_class)
            shape[1] = self.n_class
        else:
            source = source.view(shape[0], shape[1], -1)
        target = mask_to_one_hot(target.view(shape[0], 1, -1), self.n_class)

        # does not consider background
        if self.no_bg:
            source = source[:, 1:, :]
            target = target[:, 1:, :]

        source_volume = source.sum(2)
        target_volume = target.sum(2)

        weights = torch.ones(shape[0], shape[1] - int(self.no_bg))
        weights = weights / weights.max()
        weights = weights.to(source.device)

        intersection = (source * target).sum(2)
        scores = (2. * (intersection.float()) + self.eps) / (
                (source_volume.float() + target_volume.float()) + 2 * self.eps)

        if self.loss:
            return 1 - (weights * scores).sum() / weights.sum()
        else:
            return scores.tolist()[0], (weights * scores).sum() / weights.sum()


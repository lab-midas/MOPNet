import torch.nn.functional as F
import torch

class Configs:
    def __init__(self, config) -> None:
        self.down_ratio = config["down_ratio"]
        self.feat_dim = config["feat_dim"]
        self.corr_levels = config["corr_levels"]
        self.mixed_precision = config["mixed_precision"]
        self.iters = config["iters"]
        self.corr_radius = config["corr_radius"]
        self.k_conv = config["k_conv"]
        self.PCUpdater_conv = config["PCUpdater_conv"]
        self.num_heads = config["num_heads"]
        self.feat_channels = config["feat_channels"]
        self.ctx_channels = config["ctx_channels"]
        self.mop = config["mop"]

def coords_grid(batch, ht, wd):
    coords = torch.meshgrid(torch.arange(ht), torch.arange(wd))
    coords = torch.stack(coords[::-1], dim=0).float()
    return coords[None].expand(batch, -1, -1, -1)

def upflow4(flow, mode='bilinear'):
    new_size = (4 * flow.shape[2], 4 * flow.shape[3])
    return 4 * F.interpolate(flow, size=new_size, mode=mode, align_corners=True)

def bilinear_sampler(img, coords, mask=False):
    """ Wrapper for grid_sample, uses pixel coordinates """
    H, W = img.shape[-2:]
    xgrid, ygrid = coords.split([1, 1], dim=-1)
    xgrid = 2 * xgrid / (W - 1) - 1
    ygrid = 2 * ygrid / (H - 1) - 1

    grid = torch.cat([xgrid, ygrid], dim=-1)
    img = F.grid_sample(img, grid, align_corners=True)

    if mask:
        mask = (xgrid > -1) & (ygrid > -1) & (xgrid < 1) & (ygrid < 1)
        return img, mask.float()

    return img
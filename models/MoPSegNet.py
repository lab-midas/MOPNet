import torch.nn as nn
from .utils import Configs
from .SegNet import Segmentator
from .MOPNet import MOPNet, MOPNetDenoiser

class Joint_MOPSegNet(nn.Module):
    """
    Image registration and segmentator have the individual feature encoder
    """
    def __init__(self, config):
        super(Joint_MOPSegNet, self).__init__()
        self.config = config
        self.reg_config = Configs(config["registrator"])
        self.reg_net = MOPNetDenoiser(self.reg_config) if config["registrator"]["Denoiser"] else MOPNet(self.reg_config)  # no denoiser in my case
        self.seg_net = Segmentator(config["segmentator"])

    def forward(self, ref_image, fwd_image, bwd_image, context_img, flow_init=None, test_mode=False, run_segmentation=False):
        """ Estimate optical flow between pair of frames """
        bwd_seg, ref_seg, fwd_seg = None, None, None
        if test_mode:  # test mode is true, No denoiser is used in my case
            flow_low, flow_predictions, context_image_up, motion_mean = self.reg_net(ref_image, fwd_image, bwd_image, context_img, flow_init=flow_init, test_mode=test_mode)
        else:
            flow_predictions, context_image_up, motion_mean = self.reg_net(ref_image, fwd_image, bwd_image, context_img, flow_init=flow_init, test_mode=test_mode)

        # run the segmentation network
        if run_segmentation: # is False in my case
            bwd_seg, ref_seg, fwd_seg = self.seg_net(bwd_image, ref_image, fwd_image)

        return flow_predictions, context_image_up, motion_mean, bwd_seg, ref_seg, fwd_seg
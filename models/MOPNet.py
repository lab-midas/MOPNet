import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import Aggregate, Attention
from .utils import upflow4, bilinear_sampler, coords_grid
from .encoder import BasicEncoder
from .corr import CorrBlock
from .denoiser import ResNet

autocast = torch.cuda.amp.autocast

class MOPNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self.hidden_dim = self.cfg.feat_dim
        self.context_dim = self.cfg.feat_dim

        # feature network, context network, and update block
        self.fnet = BasicEncoder(output_dim=256, norm_fn='instance', num_input_channels=self.cfg.feat_channels)
        self.cnet = BasicEncoder(output_dim=self.hidden_dim + self.context_dim, norm_fn='batch',
                                 num_input_channels=self.cfg.ctx_channels)
        self.update_block = SKUpdateBlock6_Deep_nopoolres_AllDecoder2(cfg=self.cfg, hidden_dim=128)
        self.att = Attention(dim=self.context_dim, heads=1, max_pos_size=160, dim_head=self.context_dim)

    def initialize_flow(self, img):
        """ Flow is represented as difference between two coordinate grids flow = coords1 - coords0"""
        N, C, H, W = img.shape
        coords0 = coords_grid(N, H // self.cfg.down_ratio, W // self.cfg.down_ratio).to(img.device)
        coords1 = coords_grid(N, H // self.cfg.down_ratio, W // self.cfg.down_ratio).to(img.device)
        # optical flow computed as difference: flow = coords1 - coords0
        return coords0, coords1

    def upsample_flow(self, flow, mask):

        N, _, H, W = flow.shape
        mask = mask.view(N, 1, 9, 4, 4, H, W)
        mask = torch.softmax(mask, dim=2)

        up_flow = F.unfold(4 * flow, [3, 3], padding=1)
        up_flow = up_flow.view(N, 2, 9, 1, 1, H, W)

        up_flow = torch.sum(mask * up_flow, dim=2)
        up_flow = up_flow.permute(0, 1, 4, 2, 5, 3)
        return up_flow.reshape(N, 2, 4 * H, 4 * W)

    def forward(self, ref_image, fwd_image, bwd_image, context_img, flow_init=None, upsample=True, test_mode=False):
        """ Estimate optical flow between pair of frames """

        # print(ref_image.shape, fwd_image.shape, bwd_image.shape, context_img.shape)

        reshape = False
        if ref_image.dim() == 5:
            reshape = True
            B, N, _, H, W = ref_image.shape
            ref_image = torch.reshape(ref_image, (B * N, self.cfg.feat_channels, H, W))
            fwd_image = torch.reshape(fwd_image, (B * N, self.cfg.feat_channels, H, W))
            bwd_image = torch.reshape(bwd_image, (B * N, self.cfg.feat_channels, H, W))
            context_img = torch.reshape(context_img, (B * N, self.cfg.ctx_channels, H, W))
        else:
            B, _, H, W = ref_image.shape

        ref_image = 2 * (ref_image) - 1.0
        context_img = 2 * (context_img) - 1.0
        fwd_image = 2 * (fwd_image) - 1.0
        bwd_image = 2 * (bwd_image) - 1.0

        ref_image = ref_image.contiguous()
        context_img = context_img.contiguous()
        fwd_image = fwd_image.contiguous()
        bwd_image = bwd_image.contiguous()

        hdim = self.hidden_dim
        cdim = self.context_dim

        # run the feature network
        with autocast(enabled=self.cfg.mixed_precision):
            ref_fmap = self.fnet(ref_image)
            fwd_fmap = self.fnet(fwd_image)
            bwd_fmap = self.fnet(bwd_image)
        ref_fmap = ref_fmap.float()
        fwd_fmap = fwd_fmap.float()
        bwd_fmap = bwd_fmap.float()

        forward_corr_fn = CorrBlock(ref_fmap, fwd_fmap, num_levels=self.cfg.corr_levels, radius=self.cfg.corr_radius)
        backward_corr_fn = CorrBlock(ref_fmap, bwd_fmap, num_levels=self.cfg.corr_levels, radius=self.cfg.corr_radius)

        # run the context network
        with autocast(enabled=self.cfg.mixed_precision):
            cnet = self.cnet(context_img)
            net, inp = torch.split(cnet, [hdim, cdim], dim=1)
            net = torch.tanh(net)
            inp = torch.relu(inp)
            attention = self.att(inp)

        forward_coords1, forward_coords0 = self.initialize_flow(ref_image)
        backward_coords1, backward_coords0 = self.initialize_flow(ref_image)

        flow_predictions = []  # forward flows followed by backward flows

        motion_hidden_state = None
        motion_mean = 0.0

        for itr in range(self.cfg.iters):

            forward_coords1 = forward_coords1.detach()
            backward_coords1 = backward_coords1.detach()

            forward_corr = forward_corr_fn(forward_coords1)
            backward_corr = backward_corr_fn(backward_coords1)

            forward_flow = forward_coords1 - forward_coords0
            backward_flow = backward_coords1 - backward_coords0

            with autocast(enabled=self.cfg.mixed_precision):
                net, motion_hidden_state, up_mask, delta_flow = self.update_block(net, motion_hidden_state, inp,
                                                                                  forward_corr, backward_corr,
                                                                                  forward_flow, backward_flow,
                                                                                  forward_coords0, attention, bs=B)

            # F(t+1) = F(t) + \Delta(t)
            up_mask_fwd, up_mask_bwd = torch.split(up_mask, [4 * 4 * 9, 4 * 4 * 9], dim=1)

            forward_coords1 = forward_coords1 + delta_flow[:, 0:2, ...]
            backward_coords1 = backward_coords1 + delta_flow[:, 2:4, ...]

            # upsample predictions
            if up_mask is None:
                flow_up_fwd = upflow4(forward_coords1 - forward_coords0)
                flow_up_bwd = upflow4(backward_coords1 - backward_coords0)

            else:
                flow_up_fwd = self.upsample_flow(forward_coords1 - forward_coords0, up_mask_fwd)
                flow_up_bwd = self.upsample_flow(backward_coords1 - backward_coords0, up_mask_bwd)

            flow_predictions.append(torch.stack([flow_up_fwd, flow_up_bwd], dim=1))

        if motion_hidden_state is not None:
            motion_mean = ((motion_hidden_state.clone().data ** 2).mean().item())

        if test_mode:
            if reshape:
                B, N, _, H, W
                flow_up = torch.reshape(flow_predictions[-1], (B, N, 2, 2, H, W))
            return torch.stack([forward_coords1 - forward_coords0, backward_coords1 - backward_coords0],
                               dim=1), flow_up, context_img, motion_mean

        return flow_predictions, context_img, motion_mean


class MOPNetDenoiser(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self.hidden_dim = self.cfg.feat_dim
        self.context_dim = self.cfg.feat_dim

        # feature network, context network, and update block
        self.fnet = BasicEncoder(output_dim=256, norm_fn='instance', num_input_channels=self.cfg.feat_channels)
        self.cnet = BasicEncoder(output_dim=self.hidden_dim + self.context_dim, norm_fn='batch',
                                 num_input_channels=self.cfg.ctx_channels)
        self.update_block = SKUpdateBlock6_Deep_nopoolres_AllDecoder2(cfg=self.cfg, hidden_dim=128)
        self.att = Attention(dim=self.context_dim, heads=1, max_pos_size=160, dim_head=self.context_dim)
        self.denoiser = ResNet(3)

    def initialize_flow(self, img):
        """ Flow is represented as difference between two coordinate grids flow = coords1 - coords0"""
        N, C, H, W = img.shape
        coords0 = coords_grid(N, H // self.cfg.down_ratio, W // self.cfg.down_ratio).to(img.device)
        coords1 = coords_grid(N, H // self.cfg.down_ratio, W // self.cfg.down_ratio).to(img.device)
        # optical flow computed as difference: flow = coords1 - coords0
        return coords0, coords1

    def upsample_flow(self, flow, mask):

        N, _, H, W = flow.shape
        mask = mask.view(N, 1, 9, 4, 4, H, W)
        mask = torch.softmax(mask, dim=2)

        up_flow = F.unfold(4 * flow, [3, 3], padding=1)
        up_flow = up_flow.view(N, 2, 9, 1, 1, H, W)

        up_flow = torch.sum(mask * up_flow, dim=2)
        up_flow = up_flow.permute(0, 1, 4, 2, 5, 3)
        return up_flow.reshape(N, 2, 4 * H, 4 * W)

    def forward(self, ref_image, fwd_image, bwd_image, context_img, flow_init=None, upsample=True, test_mode=False):
        """ Estimate optical flow between pair of frames """

        # print(ref_image.shape, fwd_image.shape, bwd_image.shape, context_img.shape)

        reshape = False
        if ref_image.dim() == 5:
            reshape = True
            B, N, _, H, W = ref_image.shape
            ref_image = torch.reshape(ref_image, (B * N, self.cfg.feat_channels, H, W))
            fwd_image = torch.reshape(fwd_image, (B * N, self.cfg.feat_channels, H, W))
            bwd_image = torch.reshape(bwd_image, (B * N, self.cfg.feat_channels, H, W))
            context_img = torch.reshape(context_img, (B * N, self.cfg.ctx_channels, H, W))
        else:
            B, _, H, W = ref_image.shape

        ref_image = 2 * (ref_image) - 1.0
        context_img = 2 * (context_img) - 1.0
        fwd_image = 2 * (fwd_image) - 1.0
        bwd_image = 2 * (bwd_image) - 1.0

        ref_image = ref_image.contiguous()
        context_img = context_img.contiguous()
        fwd_image = fwd_image.contiguous()
        bwd_image = bwd_image.contiguous()

        hdim = self.hidden_dim
        cdim = self.context_dim

        # run the feature network
        with autocast(enabled=self.cfg.mixed_precision):
            ref_fmap = self.fnet(ref_image)
            fwd_fmap = self.fnet(fwd_image)
            bwd_fmap = self.fnet(bwd_image)
        ref_fmap = ref_fmap.float()
        fwd_fmap = fwd_fmap.float()
        bwd_fmap = bwd_fmap.float()

        forward_corr_fn = CorrBlock(ref_fmap, fwd_fmap, num_levels=self.cfg.corr_levels, radius=self.cfg.corr_radius)
        backward_corr_fn = CorrBlock(ref_fmap, bwd_fmap, num_levels=self.cfg.corr_levels, radius=self.cfg.corr_radius)

        # run the context network
        with autocast(enabled=self.cfg.mixed_precision):
            context_image_up = self.denoiser(context_img)
            context_image_up =  (context_image_up - context_image_up.min()) / (context_image_up.max() - context_image_up.min())
            context_scaled = 2 * context_image_up - 1
            cnet = self.cnet(context_scaled)
            net, inp = torch.split(cnet, [hdim, cdim], dim=1)
            net = torch.tanh(net)
            inp = torch.relu(inp)
            attention = self.att(inp)

        forward_coords1, forward_coords0 = self.initialize_flow(ref_image)
        backward_coords1, backward_coords0 = self.initialize_flow(ref_image)

        flow_predictions = []  # forward flows followed by backward flows

        motion_hidden_state = None
        motion_mean = 0.0

        for itr in range(self.cfg.iters):

            forward_coords1 = forward_coords1.detach()
            backward_coords1 = backward_coords1.detach()

            forward_corr = forward_corr_fn(forward_coords1)
            backward_corr = backward_corr_fn(backward_coords1)

            forward_flow = forward_coords1 - forward_coords0
            backward_flow = backward_coords1 - backward_coords0

            with autocast(enabled=self.cfg.mixed_precision):
                net, motion_hidden_state, up_mask, delta_flow = self.update_block(net, motion_hidden_state, inp,
                                                                                  forward_corr, backward_corr,
                                                                                  forward_flow, backward_flow,
                                                                                  forward_coords0, attention, bs=B)

            # F(t+1) = F(t) + \Delta(t)
            up_mask_fwd, up_mask_bwd = torch.split(up_mask, [4 * 4 * 9, 4 * 4 * 9], dim=1)

            forward_coords1 = forward_coords1 + delta_flow[:, 0:2, ...]
            backward_coords1 = backward_coords1 + delta_flow[:, 2:4, ...]

            # upsample predictions
            if up_mask is None:
                flow_up_fwd = upflow4(forward_coords1 - forward_coords0)
                flow_up_bwd = upflow4(backward_coords1 - backward_coords0)

            else:
                flow_up_fwd = self.upsample_flow(forward_coords1 - forward_coords0, up_mask_fwd)
                flow_up_bwd = self.upsample_flow(backward_coords1 - backward_coords0, up_mask_bwd)

            flow_predictions.append(torch.stack([flow_up_fwd, flow_up_bwd], dim=1))

        if motion_hidden_state is not None:
            motion_mean = ((motion_hidden_state.clone().data ** 2).mean().item())

        if test_mode:
            if reshape:
                B, N, _, H, W
                flow_up = torch.reshape(flow_predictions[-1], (B, N, 2, 2, H, W))
            return torch.stack([forward_coords1 - forward_coords0, backward_coords1 - backward_coords0],
                               dim=1), flow_up, context_image_up, motion_mean

        return flow_predictions, context_image_up, motion_mean


class MOPNet_without_MOP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self.hidden_dim = self.cfg.feat_dim
        self.context_dim = self.cfg.feat_dim

        # feature network, context network, and update block
        self.fnet = BasicEncoder(output_dim=256, norm_fn='instance', num_input_channels=self.cfg.feat_channels)
        self.cnet = BasicEncoder(output_dim=self.hidden_dim + self.context_dim, norm_fn='batch',
                                 num_input_channels=self.cfg.ctx_channels)
        self.update_block = GMARAFT_update_operator(cfg=self.cfg, hidden_dim=128)
        self.att = Attention(dim=self.context_dim, heads=1, max_pos_size=160, dim_head=self.context_dim)

    def initialize_flow(self, img):
        """ Flow is represented as difference between two coordinate grids flow = coords1 - coords0"""
        N, C, H, W = img.shape
        coords0 = coords_grid(N, H // self.cfg.down_ratio, W // self.cfg.down_ratio).to(img.device)
        coords1 = coords_grid(N, H // self.cfg.down_ratio, W // self.cfg.down_ratio).to(img.device)
        # optical flow computed as difference: flow = coords1 - coords0
        return coords0, coords1

    def upsample_flow(self, flow, mask):

        N, _, H, W = flow.shape
        mask = mask.view(N, 1, 9, 4, 4, H, W)
        mask = torch.softmax(mask, dim=2)

        up_flow = F.unfold(4 * flow, [3, 3], padding=1)
        up_flow = up_flow.view(N, 2, 9, 1, 1, H, W)

        up_flow = torch.sum(mask * up_flow, dim=2)
        up_flow = up_flow.permute(0, 1, 4, 2, 5, 3)
        return up_flow.reshape(N, 2, 4 * H, 4 * W)

    def forward(self, ref_image, fwd_image, bwd_image, context_img, flow_init=None, upsample=True, test_mode=False):
        """ Estimate optical flow between pair of frames """

        # print(ref_image.shape, fwd_image.shape, bwd_image.shape, context_img.shape)

        reshape = False
        if ref_image.dim() == 5:
            reshape = True
            B, N, _, H, W = ref_image.shape
            ref_image = torch.reshape(ref_image, (B * N, self.cfg.feat_channels, H, W))
            fwd_image = torch.reshape(fwd_image, (B * N, self.cfg.feat_channels, H, W))
            bwd_image = torch.reshape(bwd_image, (B * N, self.cfg.feat_channels, H, W))
            context_img = torch.reshape(context_img, (B * N, self.cfg.ctx_channels, H, W))
        else:
            B, _, H, W = ref_image.shape

        ref_image = 2 * (ref_image) - 1.0
        context_img = 2 * (context_img) - 1.0
        fwd_image = 2 * (fwd_image) - 1.0
        bwd_image = 2 * (bwd_image) - 1.0

        ref_image = ref_image.contiguous()
        context_img = context_img.contiguous()
        fwd_image = fwd_image.contiguous()
        bwd_image = bwd_image.contiguous()

        hdim = self.hidden_dim
        cdim = self.context_dim

        # run the feature network
        with autocast(enabled=self.cfg.mixed_precision):
            ref_fmap = self.fnet(ref_image)
            fwd_fmap = self.fnet(fwd_image)
            bwd_fmap = self.fnet(bwd_image)
        ref_fmap = ref_fmap.float()
        fwd_fmap = fwd_fmap.float()
        bwd_fmap = bwd_fmap.float()

        forward_corr_fn = CorrBlock(ref_fmap, fwd_fmap, num_levels=self.cfg.corr_levels, radius=self.cfg.corr_radius)
        backward_corr_fn = CorrBlock(ref_fmap, bwd_fmap, num_levels=self.cfg.corr_levels, radius=self.cfg.corr_radius)

        # run the context network
        with autocast(enabled=self.cfg.mixed_precision):
            cnet = self.cnet(context_img)
            net, inp = torch.split(cnet, [hdim, cdim], dim=1)
            net = torch.tanh(net)
            inp = torch.relu(inp)
            attention = self.att(inp)

        forward_coords1, forward_coords0 = self.initialize_flow(ref_image)
        backward_coords1, backward_coords0 = self.initialize_flow(ref_image)

        flow_predictions = []  # forward flows followed by backward flows

        motion_hidden_state = None
        motion_mean = 0.0

        for itr in range(self.cfg.iters):

            forward_coords1 = forward_coords1.detach()
            backward_coords1 = backward_coords1.detach()

            forward_corr = forward_corr_fn(forward_coords1)
            backward_corr = backward_corr_fn(backward_coords1)

            forward_flow = forward_coords1 - forward_coords0
            backward_flow = backward_coords1 - backward_coords0

            with autocast(enabled=self.cfg.mixed_precision):
                net, motion_hidden_state, up_mask, delta_flow = self.update_block(net, motion_hidden_state, inp,
                                                                                  forward_corr, backward_corr,
                                                                                  forward_flow, backward_flow,
                                                                                  forward_coords0, attention, bs=B)

            # F(t+1) = F(t) + \Delta(t)
            up_mask_fwd, up_mask_bwd = torch.split(up_mask, [4 * 4 * 9, 4 * 4 * 9], dim=1)

            forward_coords1 = forward_coords1 + delta_flow[:, 0:2, ...]
            backward_coords1 = backward_coords1 + delta_flow[:, 2:4, ...]

            # upsample predictions
            if up_mask is None:
                flow_up_fwd = upflow4(forward_coords1 - forward_coords0)
                flow_up_bwd = upflow4(backward_coords1 - backward_coords0)

            else:
                flow_up_fwd = self.upsample_flow(forward_coords1 - forward_coords0, up_mask_fwd)
                flow_up_bwd = self.upsample_flow(backward_coords1 - backward_coords0, up_mask_bwd)

            flow_predictions.append(torch.stack([flow_up_fwd, flow_up_bwd], dim=1))

        if motion_hidden_state is not None:
            motion_mean = ((motion_hidden_state.clone().data ** 2).mean().item())

        if test_mode:
            if reshape:
                B, N, _, H, W
                flow_up = torch.reshape(flow_predictions[-1], (B, N, 2, 2, H, W))
            return torch.stack([forward_coords1 - forward_coords0, backward_coords1 - backward_coords0],
                               dim=1), flow_up, context_img, motion_mean

        return flow_predictions, context_img, motion_mean


class PCBlock4_Deep_nopool_res(nn.Module):
    def __init__(self, C_in, C_out, k_conv):
        super().__init__()
        self.conv_list = nn.ModuleList([
            nn.Conv2d(C_in, C_in, kernel, stride=1, padding=kernel // 2, groups=C_in) for kernel in k_conv])

        self.ffn1 = nn.Sequential(
            nn.Conv2d(C_in, int(1.5 * C_in), 1, padding=0),
            nn.GELU(),
            nn.Conv2d(int(1.5 * C_in), C_in, 1, padding=0),
        )
        self.pw = nn.Conv2d(C_in, C_in, 1, padding=0)
        self.ffn2 = nn.Sequential(
            nn.Conv2d(C_in, int(1.5 * C_in), 1, padding=0),
            nn.GELU(),
            nn.Conv2d(int(1.5 * C_in), C_out, 1, padding=0),
        )

    def forward(self, x):
        x = F.gelu(x + self.ffn1(x))
        for conv in self.conv_list:
            x = F.gelu(x + conv(x))
        x = F.gelu(x + self.pw(x))
        x = self.ffn2(x)
        return x


class SKMotionEncoder6_Deep_nopool_res(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.cor_planes = cor_planes = (cfg.corr_radius * 2 + 1) ** 2 * cfg.num_heads * cfg.corr_levels
        self.convc1 = PCBlock4_Deep_nopool_res(cor_planes, 128, k_conv=cfg.k_conv)
        self.convc2 = PCBlock4_Deep_nopool_res(256, 192, k_conv=cfg.k_conv)

        self.convf1 = nn.Conv2d(4, 128, 1, 1, 0)
        self.convf2 = PCBlock4_Deep_nopool_res(128, 64, k_conv=cfg.k_conv)

        self.init_hidden_state = nn.Parameter(torch.randn(1, 1, 48, 1, 1))
        if cfg.mop:
            self.conv = PCBlock4_Deep_nopool_res(64 + 192 + 48 * 3, 128 - 4 + 48, k_conv=cfg.k_conv)
        else:
            self.conv = PCBlock4_Deep_nopool_res(64 + 192, 128 - 4, k_conv=cfg.k_conv)

    def sample_flo_feat(self, flow, feat):

        sampled_feat = bilinear_sampler(feat.float(), flow.permute(0, 2, 3, 1))
        return sampled_feat

    def forward(self, motion_hidden_state, forward_flow, backward_flow, forward_corr, backward_corr, coords0, bs):

        BN, _, H, W = forward_flow.shape
        N = BN // bs

        forward_cor = self.convc1(forward_corr)
        backward_cor = self.convc1(backward_corr)
        cor = F.gelu(torch.cat([forward_cor, backward_cor], dim=1))
        cor = self.convc2(cor)

        flow = torch.cat([forward_flow, backward_flow], dim=1)
        flo = self.convf1(flow)
        flo = self.convf2(flo)

        if self.cfg.mop:
            if motion_hidden_state is None:
                # print("initialized as None")
                motion_hidden_state = self.init_hidden_state.repeat(bs, N, 1, H, W)
            else:
                # print("later iterations")
                motion_hidden_state = motion_hidden_state.reshape(bs, N, -1, H, W)

            forward_loc = forward_flow + coords0
            backward_loc = backward_flow + coords0

            forward_motion_hidden_state = torch.cat(
                [motion_hidden_state[:, 1:, ...], torch.zeros(bs, 1, 48, H, W).to(motion_hidden_state.device)],
                dim=1).reshape(BN, -1, H, W)
            forward_motion_hidden_state = self.sample_flo_feat(forward_loc, forward_motion_hidden_state)
            backward_motion_hidden_state = torch.cat(
                [torch.zeros(bs, 1, 48, H, W).to(motion_hidden_state.device), motion_hidden_state[:, :N - 1, ...]],
                dim=1).reshape(BN, -1, H, W)
            backward_motion_hidden_state = self.sample_flo_feat(backward_loc, backward_motion_hidden_state)
            cor_flo = torch.cat([cor, flo, forward_motion_hidden_state, backward_motion_hidden_state,
                                 motion_hidden_state.reshape(BN, -1, H, W)], dim=1)

            out = self.conv(cor_flo)
            out, motion_hidden_state = torch.split(out, [124, 48], dim=1)
        else:
            cor_flo = torch.cat([cor, flo], dim=1)
            out = self.conv(cor_flo)

        return torch.cat([out, flow], dim=1), motion_hidden_state


class SKUpdateBlock6_Deep_nopoolres_AllDecoder2(nn.Module):
    def __init__(self, cfg, hidden_dim):
        super().__init__()
        self.cfg = cfg

        self.encoder = SKMotionEncoder6_Deep_nopool_res(cfg)
        self.gru = PCBlock4_Deep_nopool_res(128 + hidden_dim + hidden_dim + 128, 128, k_conv=cfg.PCUpdater_conv)
        self.flow_head = PCBlock4_Deep_nopool_res(128, 4, k_conv=cfg.k_conv)

        self.mask = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, cfg.down_ratio ** 2 * 9 * 2, 1, padding=0))

        self.aggregator = Aggregate(dim=128, dim_head=128, heads=1)

    def forward(self, net, motion_hidden_state, inp, forward_corr, backward_corr, forward_flow, backward_flow, coords0,
                attention, bs):
        motion_features, motion_hidden_state = self.encoder(motion_hidden_state, forward_flow, backward_flow,
                                                            forward_corr, backward_corr, coords0, bs=bs)
        motion_features_global = self.aggregator(attention, motion_features)
        inp_cat = torch.cat([inp, motion_features, motion_features_global], dim=1)

        # Attentional update
        net = self.gru(torch.cat([net, inp_cat], dim=1))

        delta_flow = self.flow_head(net)

        # scale mask to balence gradients
        mask = .25 * self.mask(net)
        return net, motion_hidden_state, mask, delta_flow



class GMARAFT(nn.Module):
    def __init__(self, cfg, hidden_dim):
        super().__init__()
        self.cfg = cfg

        self.encoder = SKMotionEncoder6_Deep_nopool_res(cfg)
        self.gru = PCBlock4_Deep_nopool_res(128 + hidden_dim + hidden_dim + 128, 128, k_conv=cfg.PCUpdater_conv)
        self.flow_head = PCBlock4_Deep_nopool_res(128, 4, k_conv=cfg.k_conv)

        self.mask = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, cfg.down_ratio ** 2 * 9 * 2, 1, padding=0))

        self.aggregator = Aggregate(dim=128, dim_head=128, heads=1)

    def forward(self, net, motion_hidden_state, inp, forward_corr, backward_corr, forward_flow, backward_flow, coords0,
                attention, bs):
        motion_features, motion_hidden_state = self.encoder(motion_hidden_state, forward_flow, backward_flow,
                                                            forward_corr, backward_corr, coords0, bs=bs)
        motion_features_global = self.aggregator(attention, motion_features)
        inp_cat = torch.cat([inp, motion_features, motion_features_global], dim=1)

        # Attentional update
        net = self.gru(torch.cat([net, inp_cat], dim=1))

        delta_flow = self.flow_head(net)

        # scale mask to balence gradients
        mask = .25 * self.mask(net)
        return net, motion_hidden_state, mask, delta_flow
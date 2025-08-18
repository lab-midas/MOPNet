"""
This code provides criterions for training the model
"""
import torch
from scipy.ndimage import distance_transform_edt as edt
import numpy as np
from .metrics import DiceScoreCoefficient
from .losses import PhotometricLoss, Grad2D, DiceLossMultiClass
from .warp import warp_torch
import torch.nn.functional as F


class CriterionBase(torch.nn.Module):
    def __init__(self, config):
        super(CriterionBase, self).__init__()
        self.loss_names = config['loss_names']
        self.loss_weights = config['loss_weights']
        self.loss_args = config['loss_args']
        self.loss_list = []
        self.dsc = DiceScoreCoefficient(n_classes=4)
        for loss_name in self.loss_names:
            loss_args = config['loss_args'][loss_name]
            loss_item = self.get_loss(loss_name=loss_name, args_dict=loss_args)
            self.loss_list.append(loss_item)

    def get_loss(self, loss_name, args_dict):
        if loss_name == 'photometric':
            return PhotometricLoss(**args_dict)
        elif loss_name == 'smooth':
            return Grad2D(**args_dict)
        elif loss_name == 'denoiser':
            return torch.nn.MSELoss()
        elif loss_name == 'multi_dice_loss' or 'da_multi_dice_loss' or 'multi_dice_loss_fwd' or 'multi_dice_loss_bwd':
            return DiceLossMultiClass(**args_dict)
        else:
            raise NotImplementedError


class Criterion(CriterionBase):
    """
    Criterion for Pairwise bi-directional and Groupwise GMA-RAFT
    """
    def __init__(self, config):
        super().__init__(config=config)
        self.iterative_losses: list = config['iterative_losses']
        self.iteration_gamma: float = config['iteration_gamma']

    def forward(self, y_pred, y_true):
        loss_dict = {}
        total_loss = 0
        flow_preds, context_up = y_pred
        ref, mov, context = [x.cuda() for x in y_true]
        total_iters = len(flow_preds)
        for loss_name, loss_weight, loss_term in zip(self.loss_names, self.loss_weights, self.loss_list):
            partial_loss = 0
            if loss_name in self.iterative_losses:
                i_weights = [self.iteration_gamma ** (total_iters - iteration - 1) for iteration in range(total_iters)]
                flow_in_loop = flow_preds.copy()
            else:
                i_weights = [1]
                flow_in_loop = [flow_preds[-1]]
            for i, (i_weight, i_flow) in enumerate(zip(i_weights, flow_in_loop)):
                if loss_name == 'photometric':
                    warped = warp_torch(ref, i_flow)
                    i_loss = loss_term(mov, warped)
                elif loss_name == 'smooth':
                    i_loss = loss_term(i_flow, ref)
                elif loss_name == 'temporal_smooth':
                    i_loss = loss_term(i_flow)
                elif loss_name == 'denoiser':
                    i_loss = loss_term(context, context_up)
                else:
                    raise KeyError('loss_name not defined')
                partial_loss += i_weight * loss_weight * i_loss

            loss_dict[loss_name] = partial_loss
            total_loss += partial_loss

        loss_dict['reg_total_loss'] = total_loss
        return total_loss, loss_dict

    

class RegCriterion_Bidirectional(CriterionBase):
    """
    Criterion for Registration - Joint MOPNet SegNet
    """
    def __init__(self, config):
        super().__init__(config=config)
        self.pred_seg_weight = config['pred_seg_weight']
        self.include_weighting = config['include_weighting']
        self.iterative_losses: list = config['iterative_losses']
        self.iteration_gamma: float = config['iteration_gamma']
    
    def weight_map(self, seg_map_og, ref_shape, decay_rate=0.1):
        decay_rate = 0.05
        if seg_map_og.dim() == 5:
            B, N, C, H, W = seg_map_og.shape
            seg_map_og = torch.reshape(seg_map_og, (B*N, C, H, W))
        if self.pred_seg_weight:
            seg_map_og = torch.argmax(F.softmax(seg_map_og.clone(), dim=1), dim=1).unsqueeze(dim=1)
        
        seg_map = seg_map_og.clone()
        seg_map[seg_map > 0] = 1
        seg_map_inv = ~ seg_map.bool()
        distance_map = edt(seg_map_inv.cpu().detach().numpy())
        weight_map = np.exp(-decay_rate * distance_map)
        
        if len(ref_shape) == 5:
            B, N, C, H, W = ref_shape
            weight_map = np.reshape(weight_map, (B, N, C, H, W))
        weights = torch.from_numpy(weight_map).to(seg_map.device)
        return weights


    def forward(self, y_pred, y_true):
        loss_dict = {}
        total_loss = 0
        flow_preds, context_up, pred_bwd_seg, pred_fwd_seg = y_pred
        ref, fwd_mov, bwd_mov, context, gt_bwd_seg, gt_fwd_seg = y_true

        if self.pred_seg_weight:
            bwd_seg = pred_bwd_seg
            fwd_seg = pred_fwd_seg
        else:
            bwd_seg = torch.repeat_interleave(gt_bwd_seg.clone(), 3, 1)
            fwd_seg = torch.repeat_interleave(gt_fwd_seg.clone(), 3, 1)
        
        
        total_iters = len(flow_preds)        
        for loss_name, loss_weight, loss_term in zip(self.loss_names, self.loss_weights, self.loss_list):
            
            if loss_name in self.iterative_losses:
                i_weights = [self.iteration_gamma ** (total_iters - iteration - 1) for iteration in range(total_iters)]
                flow_in_loop = flow_preds.copy()
            else:
                i_weights = [1]
                flow_in_loop = [flow_preds[-1]]

            fwd_flow_pred = [x[:, 0, ...] for x in flow_in_loop]
            motion_type = "fwd"
            partial_loss = 0
            if self.include_weighting:
                weights = self.weight_map(fwd_seg, ref.shape)
            else:
                weights = torch.ones_like(ref)
            for i, (i_weight, i_flow) in enumerate(zip(i_weights, fwd_flow_pred)):
                if loss_name == 'photometric':
                    warped = warp_torch(ref, i_flow)
                    i_loss = loss_term(fwd_mov, warped, weights)
                elif loss_name == 'smooth':
                    i_loss = loss_term(i_flow, ref)

                partial_loss += i_weight * loss_weight * i_loss

            loss_dict[motion_type+"_reg_"+loss_name] = partial_loss
            total_loss += partial_loss

            bwd_flow_pred = [x[:, 1, ...] for x in flow_in_loop]
            motion_type = "bwd"
            partial_loss = 0
            weights = self.weight_map(bwd_seg, ref.shape)
            for i, (i_weight, i_flow) in enumerate(zip(i_weights, bwd_flow_pred)):
                if loss_name == 'photometric':
                    warped = warp_torch(ref, i_flow)
                    i_loss = loss_term(bwd_mov, warped, weights)
                elif loss_name == 'smooth':
                    i_loss = loss_term(i_flow, ref)

                partial_loss += i_weight * loss_weight * i_loss

            loss_dict[motion_type+"reg_"+loss_name] = partial_loss
            total_loss += partial_loss


        loss_dict['reg_total_loss'] = total_loss
        return total_loss, loss_dict


class SegCriterion_Bidirectional(CriterionBase):
    """
    Criterion for Segmentation - Joint MOPNet SegNet
    """
    def __init__(self, config):
        super().__init__(config=config)
        self.iterative_losses: list = config['iterative_losses']
        self.iteration_gamma: float = config['iteration_gamma']

    def convert_2d_to_1d(self, row, column, num_columns):
        return row * num_columns + column

    def extract_pred_tgt(self, seg_idx, seg_ed_index, seg_es_index, seg_ed, seg_es):
        tgt_seg = []
        pred_idx_seg = []
        n_row, n_column = seg_idx.shape
        non_nan_mask = ~torch.isnan(seg_idx.clone())
        non_nan_indices = non_nan_mask.nonzero(as_tuple=False)
        if non_nan_indices.numel() != 0:
            for non_idx in non_nan_indices:                 
                s_idx = seg_idx[non_idx[0], non_idx[1]].int()
                if s_idx == seg_ed_index[non_idx[0]]:
                    tgt_seg.append(seg_ed[non_idx[0]][None])
                elif s_idx == seg_es_index[non_idx[0]]:
                    tgt_seg.append(seg_es[non_idx[0]][None])
                idx_2d = self.convert_2d_to_1d(non_idx[0], non_idx[1], n_column)
                pred_idx_seg.append(idx_2d.item())
            tgt_seg = torch.cat(tgt_seg, dim=0)
        return tgt_seg, pred_idx_seg


    def forward(self, y_pred, y_true):
        loss_dict = {}
        total_loss = 0
        pred_bwd_seg, pred_ref_seg, pred_fwd_seg = y_pred
        seg_ed, seg_es, seg_ed_index, seg_es_index, bwd_seg_idx, ref_seg_idx, fwd_seg_idx = y_true
        bf, _, h, w = pred_ref_seg.shape

        bwd_seg_idx = bwd_seg_idx.clone()
        ref_seg_idx = ref_seg_idx.clone()
        fwd_seg_idx = fwd_seg_idx.clone()
        
        if seg_ed.dim() == 5:
            [b, f, _, h, w] = seg_ed.shape
            seg_ed = torch.reshape(seg_ed, (b * f, 1, h, w))
            seg_es = torch.reshape(seg_es, (b * f, 1, h, w))

        tgt_bwd_seg, bwd_ref_idx = self.extract_pred_tgt(bwd_seg_idx, seg_ed_index, seg_es_index,
                                                                           seg_ed, seg_es)
        
        tgt_fwd_seg, fwd_ref_idx = self.extract_pred_tgt(fwd_seg_idx, seg_ed_index, seg_es_index,
                                                                           seg_ed, seg_es)
        
        tgt_ref_seg, ref_ref_idx = self.extract_pred_tgt(ref_seg_idx, seg_ed_index, seg_es_index,
                                                                           seg_ed, seg_es)
        
        for loss_name, loss_weight, loss_term in zip(self.loss_names, self.loss_weights, self.loss_list):
            loss_val = []             

            if loss_name == 'multi_dice_loss':

                if len(bwd_ref_idx):
                    i_loss_sp = loss_term(pred_bwd_seg[bwd_ref_idx], tgt_bwd_seg)
                    loss = loss_weight * i_loss_sp
                    loss_val.append(loss)

                if len(fwd_ref_idx):
                    i_loss_sp = loss_term(pred_fwd_seg[fwd_ref_idx], tgt_fwd_seg)
                    loss = loss_weight * i_loss_sp
                    loss_val.append(loss)

                if len(ref_ref_idx):
                    i_loss_sp = loss_term(pred_ref_seg[ref_ref_idx], tgt_ref_seg)
                    loss = loss_weight * i_loss_sp
                    loss_val.append(loss)
                
            else:
                print(loss_name)
                raise KeyError('loss_name not defined')
            
            if len(loss_val):
                partial_losses = torch.stack(loss_val, dim=0)
                partial_loss = torch.mean(partial_losses, dim=0)     
                loss_dict["seg_"+loss_name] = partial_loss
                total_loss += partial_loss
            else:
                total_loss = torch.tensor([0.0], requires_grad=True).to(pred_bwd_seg.device)        

        loss_dict['seg_total_loss'] = total_loss
        return total_loss, loss_dict   

class Consitency_Criterion_Bidirectional(CriterionBase):
    """
    Criterion for Joint Update of Registration and Segmentation - Joint MOPNet SegNet
    """
    def __init__(self, config):
        super().__init__(config=config)
        self.iterative_losses: list = config['iterative_losses']
        self.iteration_gamma: float = config['iteration_gamma']
    
    def convert_2d_to_1d(self, row, column, num_columns):
        return row * num_columns + column

    def extract_pred_tgt(self, seg_idx, seg_ed_index, seg_es_index, seg_ed, seg_es):
        tgt_seg = []
        pred_idx_seg = []
        n_row, n_column = seg_idx.shape
        non_nan_mask = ~torch.isnan(seg_idx.clone())
        non_nan_indices = non_nan_mask.nonzero(as_tuple=False)
        if non_nan_indices.numel() != 0:
            for non_idx in non_nan_indices:                 
                s_idx = seg_idx[non_idx[0], non_idx[1]].int()
                if s_idx == seg_ed_index[non_idx[0]]:
                    tgt_seg.append(seg_ed[non_idx[0]][None])
                elif s_idx == seg_es_index[non_idx[0]]:
                    tgt_seg.append(seg_es[non_idx[0]][None])
                idx_2d = self.convert_2d_to_1d(non_idx[0], non_idx[1], n_column)
                pred_idx_seg.append(idx_2d.item())
            tgt_seg = torch.cat(tgt_seg, dim=0)
        return tgt_seg, pred_idx_seg


    def forward(self, y_pred, y_true):
        loss_dict = {}
        total_loss = 0
        flow_preds, pred_bwd_seg, pred_ref_seg, pred_fwd_seg = y_pred
        seg_ed, seg_es, seg_ed_index, seg_es_index, bwd_seg_idx, ref_seg_idx, fwd_seg_idx = y_true

        bwd_seg_idx = bwd_seg_idx.clone()
        ref_seg_idx = ref_seg_idx.clone()
        fwd_seg_idx = fwd_seg_idx.clone()
        
        if seg_ed.dim() == 5:
            [b, f, _, h, w] = seg_ed.shape
            seg_ed = torch.reshape(seg_ed, (b * f, 1, h, w))
            seg_es = torch.reshape(seg_es, (b * f, 1, h, w))

        tgt_bwd_seg, bwd_ref_idx = self.extract_pred_tgt(bwd_seg_idx, seg_ed_index, seg_es_index,
                                                                           seg_ed, seg_es)
        
        tgt_fwd_seg, fwd_ref_idx = self.extract_pred_tgt(fwd_seg_idx, seg_ed_index, seg_es_index,
                                                                           seg_ed, seg_es)
        
        tgt_ref_seg, ref_ref_idx = self.extract_pred_tgt(ref_seg_idx, seg_ed_index, seg_es_index,
                                                                           seg_ed, seg_es)

        for loss_name, loss_weight, loss_term in zip(self.loss_names, self.loss_weights, self.loss_list):
            loss_val = []
            flow_in_loop = [flow_preds[-1]]

            fwd_flow_pred = [x[:, 0, ...] for x in flow_in_loop]
            motion_type = "fwd"
            if len(fwd_ref_idx):
                for i, i_flow in enumerate(fwd_flow_pred):                  

                    if loss_name == 'multi_dice_loss':   
                        warped_mov = warp_torch(pred_ref_seg[fwd_ref_idx], i_flow[fwd_ref_idx]) #unlabeled
                        i_loss_a = loss_term(warped_mov, tgt_fwd_seg)
                        loss = loss_weight * i_loss_a
                        # partial_loss += loss
                        loss_val.append(loss)
                        
                    else:
                        print(loss_name)
                        raise KeyError('loss_name not defined')
                    
            bwd_flow_pred = [x[:, 1, ...] for x in flow_in_loop]
            motion_type = "bwd"
            if len(bwd_ref_idx):
                for i, i_flow in enumerate(bwd_flow_pred):                  

                    if loss_name == 'multi_dice_loss':                          
                        warped_mov = warp_torch(pred_ref_seg[bwd_ref_idx], i_flow[bwd_ref_idx]) #unlabeled
                        i_loss_a = loss_term(warped_mov, tgt_bwd_seg)
                        loss = loss_weight * i_loss_a
                        loss_val.append(loss)
                    
                    else:
                        print(loss_name)
                        raise KeyError('loss_name not defined')

            if len(loss_val):
                partial_losses = torch.stack(loss_val, dim=0)
                partial_loss = torch.mean(partial_losses, dim=0)    
                loss_dict["cons_"+loss_name] = partial_loss
                total_loss += partial_loss
            else:
                total_loss = torch.tensor([0.0], requires_grad=True).to(pred_bwd_seg.device)     

        loss_dict['cons_total_loss'] = total_loss
        return total_loss, loss_dict
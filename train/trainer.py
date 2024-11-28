import torch
import pathlib
import wandb
import json
from tqdm import tqdm
from .criterion import RegCriterion_Bidirectional, SegCriterion_Bidirectional, Consitency_Criterion_Bidirectional
from eval.eval_ckpt import evaluate_ckpt

class MOPSegNet_Trainer:
    """
    Trainer class for Joint MOPNet and U-Net SegNet
    """
    def __init__(self, config, model, data_loader, val_data_loader, freeze_mode="seg"):
        assert freeze_mode in ["seg", "reg", "none"], "valid modes are seg, reg, none!!"
        self.config = config
        print("## Experiment config", self.config)
        self.data_loader = data_loader
        self.val_data_loader = val_data_loader
        self.debug = config['debug']

        cfg_trainer = config['trainer']
        self.start_epoch = 0
        self.num_epochs = cfg_trainer['epochs']
        self.group = cfg_trainer['group']
        assert self.group, "Trainer works only for groupwise datatset"
        self.clip = cfg_trainer['clip']
        self.gamma = cfg_trainer['gamma']
        self.log_frequency = cfg_trainer['log_frequency']
        self.save_frequency = cfg_trainer['save_frequency']
        self.freeze_mode = freeze_mode

        if not self.debug:
            self.wandb_setup()
        self.checkpoint_dir = cfg_trainer['save_dir'] + '/' + config['name'] + ("_debug" if self.debug else "") + "/fm_"+ freeze_mode
        pathlib.Path(self.checkpoint_dir).mkdir(parents=True, exist_ok=self.debug)


        self.model = model
        self.freeze_sub_network()

        trainable_params = []
        reg_trainable_params = filter(lambda p: p.requires_grad, model.reg_net.parameters())
        seg_trainable_params = filter(lambda p: p.requires_grad, model.seg_net.parameters())
        trainable_params = [
                {"params": reg_trainable_params, 
                 "lr":config['optimizer']['args']['lr'], 
                 "weight_decay": config['optimizer']['args']['weight_decay'],
                 "amsgrad": config['optimizer']['args']['amsgrad'],
                 "eps":config['optimizer']['args']['eps']},
                {"params": seg_trainable_params, 
                 "lr":config['optimizer']['seg_args']['lr'], 
                 "weight_decay": config['optimizer']['seg_args']['weight_decay'],
                 "amsgrad": config['optimizer']['args']['amsgrad'],
                 "eps":config['optimizer']['seg_args']['eps']}
            ]

        self.optimizer = torch.optim.AdamW(trainable_params)
        self.lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer=self.optimizer,
                                                                max_lr=[0.00025, 0.00025],
                                                                steps_per_epoch=len(self.data_loader),
                                                                epochs=self.num_epochs,
                                                                pct_start=0.05,
                                                                cycle_momentum=False,
                                                                anneal_strategy='linear')

        self.reg_criterion_bi = RegCriterion_Bidirectional(config['loss_functions']['args'])
        self.seg_criterion_bi = SegCriterion_Bidirectional(config['seg_loss_functions']['args'])
        self.cons_criterion_bi = Consitency_Criterion_Bidirectional(config['cons_loss_functions']['args'])

        if cfg_trainer['resume']:
            self._resume_checkpoint(cfg_trainer['resume'])

        self.loss_scaler = torch.cuda.amp.GradScaler(enabled=cfg_trainer['use_mixed_precision'])   

    def freeze_sub_network(self):
        for param in self.model.parameters():
            param.requires_grad = True  
        if self.freeze_mode == "reg":
            for param in self.model.reg_net.parameters():
                param.requires_grad = False
        elif self.freeze_mode == "seg":
            for param in self.model.seg_net.parameters():
                param.requires_grad = False    
    
    def wandb_setup(self):
        # start a new wandb run to track this script
        wandb.init(
            # set the wandb project where this run will be logged
            project=self.config["project"],
            name=self.config["name"] + f'_fm_{self.freeze_mode}',
            entity=self.config["wandb_entity"],
            group=self.config["group"],
            job_type= "debug" if self.config["debug"] else "train",
            # track hyperparameters and run metadata
            config={
                "learning_rate": self.config['optimizer']['args']['lr'],
                "architecture": "VFModel + Seg net",
                "dataset": self.config["group"],
                "epochs": self.num_epochs,
                "config": self.config
            }
        )

    def backwards(self, loss):
        self.loss_scaler.scale(loss).backward()
        self.loss_scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.loss_scaler.step(self.optimizer)
        self.lr_scheduler.step()
        self.loss_scaler.update()

    def _save_checkpoint(self, epoch, iter=''):
        """
        Saving checkpoints
        :param epoch: current epoch number
        """
        arch = type(self.model).__name__
        state = {
            'arch': arch,
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'config': self.config
        }
        if iter=='':
            filename = f'{self.checkpoint_dir}/last.pth'
            with open(f"{self.checkpoint_dir}/config.json", "w") as f:
                json.dump(self.config, f)
        else:
            filename = f'{self.checkpoint_dir}/checkpoint-epoch{epoch}-iter{iter}.pth'
        torch.save(state, filename)
        print("Saving checkpoint: {} ...".format(filename))

    def _resume_checkpoint(self, resume_path):
        """
        Resume from saved checkpoints
        :param resume_path: Checkpoint path to be resumed
        """
        resume_path = str(resume_path)
        print("Loading checkpoint: {} ...".format(resume_path))
        checkpoint = torch.load(resume_path)
        self.start_epoch = checkpoint['epoch'] + 1
        self.model.load_state_dict(checkpoint['state_dict'])

        # load optimizer state from checkpoint only when optimizer type is not changed.
        self.optimizer.load_state_dict(checkpoint['optimizer'])

        print("Checkpoint loaded. Resume training from epoch {}".format(self.start_epoch))
    
    def loss_fun(self, pred, target, log_dic):
        ref_fully, fwd_mov_fully, bwd_mov_fully, context_fully, seg_ed, seg_es, seg_ed_index, seg_es_index, seg_bwd_idx, seg_ref_idx, seg_fwd_idx = [x.cuda() for x in target]
        flow_predictions, context_up, motion_mean, pred_bwd_seg, pred_ref_seg, pred_fwd_seg = pred
        reg_loss, reg_loss_dic = self.reg_criterion_bi((flow_predictions, context_up, pred_bwd_seg, pred_fwd_seg), 
                                                       (ref_fully, fwd_mov_fully, bwd_mov_fully, context_fully, seg_ed, seg_es))
        
        seg_loss, seg_loss_dic = self.seg_criterion_bi((pred_bwd_seg, pred_ref_seg, pred_fwd_seg), 
                                                       (seg_ed, seg_es, seg_ed_index, seg_es_index, seg_bwd_idx, seg_ref_idx, seg_fwd_idx))
        
        cons_loss, cons_loss_dic = self.cons_criterion_bi((flow_predictions, pred_bwd_seg, pred_ref_seg, pred_fwd_seg), 
                                                       (seg_ed, seg_es, seg_ed_index, seg_es_index, seg_bwd_idx, seg_ref_idx, seg_fwd_idx))
        
        for key in reg_loss_dic:
            if key not in log_dic.keys():
                log_dic[key] = 0
            log_dic[key] += reg_loss_dic[key].item()

        for key in seg_loss_dic:
            if key not in log_dic.keys():
                log_dic[key] = 0
            log_dic[key] += seg_loss_dic[key].item()

        for key in cons_loss_dic:
            if key not in log_dic.keys():
                log_dic[key] = 0
            log_dic[key] += cons_loss_dic[key].item()

        log_dic["motion_mean"] = motion_mean

        return reg_loss, seg_loss, cons_loss, log_dic
    
    def run_validation(self):
        self.model.eval()
        val_log_dic = {}
        with torch.no_grad():
            for batch_idx, (data_blob, target) in enumerate(tqdm(self.val_data_loader)):
                ref, fwd_mov, bwd_mov, context_img = [x.cuda() for x in data_blob]
                ypred = self.model(ref, fwd_mov, bwd_mov, context_img)
                reg_loss, seg_loss, cons_loss, val_log_dic = self.loss_fun(ypred,  target, val_log_dic)

                if self.freeze_mode == "seg":
                    loss = reg_loss
                elif self.freeze_mode == "reg":
                    loss = seg_loss
                elif self.freeze_mode == "none":
                    loss = reg_loss + seg_loss + cons_loss
                    
                if "overall_loss" not in val_log_dic.keys():
                    val_log_dic["overall_loss"] = 0
                val_log_dic["overall_loss"] += loss.item()
                
        val_log_dic = {f"val_{k}": v / len(self.val_data_loader) for k, v in val_log_dic.items()}

        return val_log_dic
    
    def run(self):
        for epoch in range(self.start_epoch, self.num_epochs):
            self.model.train()
            train_log_dic = {}
            steps = 0
            for batch_idx, (data_blob, target) in enumerate(tqdm(self.data_loader)):
                self.optimizer.zero_grad()
                ref, fwd_mov, bwd_mov, context = [x.cuda() for x in data_blob]
                ypred = self.model(ref, fwd_mov, bwd_mov, context)
                reg_loss, seg_loss, cons_loss, train_log_dic = self.loss_fun(ypred, target, train_log_dic)
                del ypred, target, data_blob
                torch.cuda.empty_cache()
                
                if self.freeze_mode == "seg":
                    loss = reg_loss
                if self.freeze_mode == "reg":
                    loss = seg_loss
                elif self.freeze_mode == "none":
                    loss = reg_loss + seg_loss + cons_loss
                
                # if loss.item() < 1e-6:
                self.backwards(loss)
                
                if "overall_loss" not in train_log_dic.keys():
                    train_log_dic["overall_loss"] = 0
                train_log_dic["overall_loss"] += loss.item()

                if steps % self.log_frequency == self.log_frequency - 1:
                    if not self.debug:
                        train_log_dic = {k: v / self.log_frequency for k, v in train_log_dic.items()}
                        print(f'{batch_idx}/{len(self.data_loader)}', train_log_dic)
                        wandb.log(train_log_dic)
                    train_log_dic = {}
                if steps % self.save_frequency == self.save_frequency - 1:
                    self._save_checkpoint(epoch, steps)

                steps += 1

            train_log_dic = {k: v / len(self.data_loader) for k, v in train_log_dic.items()}
            print("validation....")
            val_log_dic = self.run_validation()
            if not self.debug:
                wandb.log(val_log_dic)

            print('Epoch-{0} lr: {1}'.format(epoch, self.optimizer.param_groups[0]['lr']))
            print('train logs:\n', train_log_dic)
            print('val logs:\n', val_log_dic)

            # if not self.debug:
            self._save_checkpoint(epoch)
            evaluate_ckpt(epoch, "group_vf_mofnet", self.config, self.model, f'{self.checkpoint_dir}/last.pth')

        wandb.finish()
        return f'{self.checkpoint_dir}/last.pth'
        
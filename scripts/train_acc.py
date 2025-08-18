import json
import os
import torch
import torch.utils.data as data
from models.MoPSegNet import Joint_MOPSegNet
from train.trainer import MOPSegNet_Trainer
from data.loader import MOP_Dataset_Propagator


def main(json_file_path):
    os.environ['CUDA_LAUNCH_BLOCKING'] = "1"

    with open(json_file_path, 'r') as file:
        config = json.load(file)

    if config['debug']:
        mode = 'debug'
        os.environ['CUDA_VISIBLE_DEVICES'] = "3"
    else:
        mode = 'train'
        os.environ["WANDB_API_KEY"] = config['wandbkey']

    repeator = config['data_loader']['repeator']


    ###########################
    ## read data
    ###########################
    train_dataset = MOP_Dataset_Propagator(config['data_loader'], mode=mode, repeator=repeator)
    train_loader = data.DataLoader(train_dataset,
                                   batch_size=config['data_loader']['batch_size'],
                                   pin_memory=True,
                                   shuffle=True,
                                   num_workers=config['data_loader']['num_workers'],
                                   drop_last=True)
    print('Loader has %d cine image pairs' % len(train_dataset))
    print('steps per epoch', len(train_loader))

    test_dataset = MOP_Dataset_Propagator(config['test_data_loader'], mode=mode, repeator=repeator)
    test_loader = data.DataLoader(test_dataset,
                                  batch_size=config['test_data_loader']['batch_size'],
                                  pin_memory=True,
                                  shuffle=True,
                                  num_workers=config['test_data_loader']['num_workers'],
                                  drop_last=True)
    print('Test: Loader has %d cine image pairs' % len(test_dataset))
    print('Test: steps per epoch', len(test_dataset))


    ###########################
    ## load model
    ###########################
    model = Joint_MOPSegNet(config["model"])
    model.cuda()

    ## Step I: train the registration network:
    if config['logs']['reg_ckpt_path']:
        model.load_state_dict(torch.load(config['logs']['reg_ckpt_path'])['state_dict'], strict=False)
        print('loaded checkpoint:', config['logs']['reg_ckpt_path'])

    if config['training']['reg_train']:
        trainer = MOPSegNet_Trainer(config, model=model, data_loader=train_loader, val_data_loader=test_loader, freeze_mode="seg")
        reg_ckpt_path = trainer.run()
        print('\nlast registration checkpoint saved in:', reg_ckpt_path)
    else:
        reg_ckpt_path = config['logs']['reg_ckpt_path']

    ## Step II: reconstruct the images:

    ## Step III: train the segmentation network:
    if reg_ckpt_path:
        model.load_state_dict(torch.load(reg_ckpt_path)['state_dict'])

    if config['training']['seg_train']:
        del (train_loader)
        train_loader = data.DataLoader(train_dataset,
                                       batch_size=config['data_loader']['batch_size'],
                                       pin_memory=True,
                                       shuffle=True,
                                       num_workers=config['data_loader']['num_workers'],
                                       drop_last=True)
        config['loss_functions']['args']['pred_seg_weight'] = True
        trainer = MOPSegNet_Trainer(config, model=model, data_loader=train_loader, val_data_loader=test_loader,
                                    freeze_mode="reg")
        seg_ckpt_path = trainer.run()
        print('\nlast segmentation checkpoint saved in:', seg_ckpt_path)
    else:
        seg_ckpt_path = config['logs']['seg_ckpt_path']

    ## Step IV: train registration and segmentation jointly:

    if seg_ckpt_path:
        model.load_state_dict(torch.load(seg_ckpt_path)['state_dict'])

    if config['training']['joint_train']:
        del (train_loader)
        train_loader = data.DataLoader(train_dataset,
                                       batch_size=config['data_loader']['batch_size_none'],
                                       pin_memory=True,
                                       shuffle=True,
                                       num_workers=config['data_loader']['num_workers'],
                                       drop_last=True)
        config['loss_functions']['args']['pred_seg_weight'] = True
        trainer = MOPSegNet_Trainer(config, model=model, data_loader=train_loader, val_data_loader=test_loader,
                                    freeze_mode="none")
        last_ckpt_path = trainer.run()

        print('\nlast checkpoint saved in:', last_ckpt_path)

if __name__ == '__main__':
    json_file_path = f"dir_to_json_config_file/configs/train_registration_only_accelerated_data.json"
    main(json_file_path)

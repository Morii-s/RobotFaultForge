
import os
import sys
import torch
import time
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
import numpy as np
from DiffusionFreeGuidence.Unet1D import UNet1D
from DiffusionFreeGuidence.Unet1D_fre import UNet1D_fre
from DiffusionFreeGuidence.Diffwave import DiffWave
from DiffusionFreeGuidence.tabddpm import MLPDiffusion
from DiffusionFreeGuidence.Dit import DiT
from DiffusionFreeGuidence.SSSD import SSSDS4Imputer

from DiffusionFreeGuidence.diffwaveimputer import DiffWaveImputer
from DiffusionFreeGuidence.csdi import diff_CSDI

import data.CMAPSSDataset as CMAPSSDataset
import wandb
from GaussianDiffusion import GaussianDiffusion1D_cls_free,GradualWarmupScheduler

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from common.fault_data import detect_constant_condition_channels, inverse_scale_values


def _effective_cond_scale(args):
    if args.cond_drop_prob == 0:
        return 1.0
    return float(args.cond_scale)


def _condition_balanced_sampler(labels):
    labels_np = labels.detach().cpu().numpy()
    _, inverse, counts = np.unique(
        labels_np, axis=0, return_inverse=True, return_counts=True
    )
    weights = 1.0 / counts[inverse]
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(labels),
        replacement=True,
    )


def train(args, train_data, train_label):
    device = args.device
    best_loss = 9999
    condition_dim = train_label.shape[-1]

    train_dataset = TensorDataset(train_data.permute(0, 2, 1).contiguous(), train_label)
    device_type = torch.device(device).type
    sampler = None
    if bool(args.condition_balanced_sampling):
        sampler = _condition_balanced_sampler(train_label)
    dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=int(getattr(args, 'batch_size', 256)),
        shuffle=sampler is None,
        sampler=sampler,
        pin_memory=device_type == 'cuda',
    )
    
    # model setup
    if args.model_name == 'DiffUnet': 
        net_model = UNet1D(dim = 32, dim_mults = (1, 2), cond_drop_prob = 0.2, channels = args.input_size).to(device) #cmapss  dim = 32 dim_mults = (1, 2, 2) cond_drop_prob = 0.5
    if args.model_name == 'DiffUnet_fre': 
        net_model = UNet1D_fre(
            dim=32, dim_mults=(1, 2),
            cond_drop_prob=args.cond_drop_prob,
            channels=args.input_size, length=args.window_size,
            condition_dim=condition_dim,
            use_minus_trend=bool(args.use_minus_trend),
            use_condition_adapter=bool(args.condition_adapter),
            use_discrete_condition_embedding=bool(args.discrete_condition_embedding),
            use_axis_grouped_stem=bool(getattr(args, 'use_axis_grouped_stem', 0)),
        ).to(device)
    if args.model_name == 'dit': 
        net_model = DiT(input_size=args.input_size,hidden_size=128, num_heads=1).to(device) 
    if args.model_name == 'DiffWave': 
        net_model = DiffWaveImputer(seq_length=args.window_size)
    if args.model_name == 'SSSD': 
        net_model = SSSDS4Imputer(seq_length=args.window_size, s4_lmax=args.window_size )
    if args.model_name == 'tabddpm':     
        net_model = MLPDiffusion( d_in=14, num_classes=0, is_y_cond=True, window_size=args.window_size, rtdl_params={'d_layers': [128, 256, 256, 128], 'dropout': 0.3}, dim_t = 512)
    if args.model_name == 'csdi': 
        net_model = diff_CSDI(inputdim=14)   
                 
    optimizer = torch.optim.AdamW(net_model.parameters(), lr=args.lr, weight_decay=1e-4)
    cosineScheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=args.epoch, eta_min=0, last_epoch=-1)
    warmUpScheduler = GradualWarmupScheduler(optimizer=optimizer, multiplier=args.multiplier,
                                             warm_epoch=args.epoch // 10 + 1, after_scheduler=cosineScheduler)
    print(args.T)
    sampling_timesteps = args.T if args.sample_type == 'ddpm' else min(args.sampling_timesteps, args.T)
    condition_channel_loss = None
    if getattr(args, 'dataset', None) == 'robot_fault':
        condition_channel_loss = detect_constant_condition_channels(
            train_data.detach().cpu().numpy(),
            train_label.detach().cpu().numpy(),
        )
        if condition_channel_loss is not None:
            print(
                'constant channels by condition:',
                condition_channel_loss['mask'].sum(axis=1).tolist(),
            )
    trainer = GaussianDiffusion1D_cls_free(
        net_model,
        seq_length=args.window_size,
        channels=args.input_size,
        timesteps=args.T,
        sampling_timesteps=sampling_timesteps,
        objective='pred_noise',
        ddim_sampling_eta=args.ddim_eta,
        x0_loss_weight=args.x0_loss_weight,
        zero_channel_loss_weight=args.zero_channel_loss_weight,
        condition_channel_loss_labels=(
            condition_channel_loss['labels'] if condition_channel_loss else None
        ),
        condition_channel_loss_mask=(
            condition_channel_loss['mask'] if condition_channel_loss else None
        ),
    ).to(device)

    # start training
    for e in range(args.epoch):
        with tqdm(dataloader, dynamic_ncols=True) as tqdmDataLoader:
            loss_list=[]
            for images, labels in tqdmDataLoader:
                # train
                optimizer.zero_grad()
                x_0 = images.to(device, non_blocking=device_type == 'cuda')
                labels = labels.to(device, non_blocking=device_type == 'cuda')
                loss = trainer(x_0, classes=labels).sum()
                loss_list.append(loss.item())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net_model.parameters(), args.grad_clip)
                optimizer.step()
        warmUpScheduler.step()
        current_loss = sum(loss_list) / len(loss_list)
        print('Epoch {} | loss {:.6f} | lr {:.6g}'.format(
            e + 1, current_loss, optimizer.param_groups[0]['lr']))
        wandb.log({"Diffusion_Loss": current_loss})
        if current_loss < best_loss:
            best_loss = current_loss
            torch.save(net_model.state_dict(), args.model_path)
            print('*******imporove!!!********')

def sample(args, train_label=None, scaler=None):
    if train_label is None:
        datasets = CMAPSSDataset.CMAPSSDataset(fd_number=args.dataset, sequence_length=args.window_size ,deleted_engine=[1000])
        train_data = datasets.get_train_data()
        train_label = datasets.get_label_slice(train_data)        
    condition_dim = train_label.shape[-1]
    device = args.device
    cond_scale = _effective_cond_scale(args)
    device_type = torch.device(device).type
    # load model and evaluate
    with torch.no_grad():
        if args.model_name == 'DiffUnet': 
            net_model = UNet1D(dim = 32, dim_mults = (1, 2), cond_drop_prob = 0.2, channels = args.input_size).to(device) #cmapss  dim = 32 dim_mults = (1, 2, 2) cond_drop_prob = 0.5
        if args.model_name == 'DiffUnet_fre': 
            net_model = UNet1D_fre(
            dim=32, dim_mults=(1, 2),
            cond_drop_prob=args.cond_drop_prob,
                channels=args.input_size, length=args.window_size,
                condition_dim=condition_dim,
            use_minus_trend=bool(args.use_minus_trend),
            use_condition_adapter=bool(args.condition_adapter),
            use_discrete_condition_embedding=bool(args.discrete_condition_embedding),
            use_axis_grouped_stem=bool(getattr(args, 'use_axis_grouped_stem', 0)),
            ).to(device)
        if args.model_name == 'DiffWave': 
            net_model = DiffWaveImputer(seq_length=args.window_size)
        if args.model_name == 'SSSD': 
            net_model = SSSDS4Imputer(seq_length=args.window_size, s4_lmax=args.window_size )
        if args.model_name == 'tabddpm':     
            net_model = MLPDiffusion( d_in=14, num_classes=0, is_y_cond=True, window_size=args.window_size, rtdl_params={'d_layers': [128, 256, 256, 128], 'dropout': 0.0}, dim_t = 512)
        if args.model_name == 'csdi':     
            net_model = diff_CSDI(inputdim=14)
        if args.model_name == 'dit': 
            net_model = DiT(input_size=args.input_size,hidden_size=128, num_heads=1).to(device)                               
        ckpt = torch.load(args.model_path, map_location=device)
        missing, unexpected = net_model.load_state_dict(ckpt, strict=False)
        adapter_keys = [key for key in missing if key.startswith('condition_adapter.')]
        discrete_keys = [key for key in missing if key.startswith('robot_condition_emb.')]
        axis_stem_keys = [key for key in missing if key.startswith('axis_grouped_stem.')]
        unexpected_axis_stem_keys = [
            key for key in unexpected if key.startswith('axis_grouped_stem.')
        ]
        if bool(getattr(args, 'use_axis_grouped_stem', 0)) and axis_stem_keys:
            raise ValueError(
                'checkpoint does not contain the axis-grouped stem. Train with '
                '--use_axis_grouped_stem 1 before sampling this architecture.'
            )
        if not bool(getattr(args, 'use_axis_grouped_stem', 0)) and unexpected_axis_stem_keys:
            raise ValueError(
                'checkpoint contains the axis-grouped stem. Sample with '
                '--use_axis_grouped_stem 1 to match its training architecture.'
            )
        if adapter_keys:
            net_model.use_condition_adapter = False
            print('old checkpoint detected, disabling untrained condition adapter')
        if discrete_keys:
            net_model.use_discrete_condition_embedding = False
            print('old checkpoint detected, disabling untrained discrete condition embedding')
        if unexpected:
            print('unexpected checkpoint keys:', unexpected)
        print("model load weight done.")
        net_model.eval()
        sampling_timesteps = args.T if args.sample_type == 'ddpm' else min(args.sampling_timesteps, args.T)
        diffusion = GaussianDiffusion1D_cls_free(
            net_model,
            seq_length=args.window_size,
            channels=args.input_size,
            timesteps=args.T,
            sampling_timesteps=sampling_timesteps,
            objective='pred_noise',
            ddim_sampling_eta=args.ddim_eta,
        ).to(device)
        # Sampled from standard normal distribution
        start_time = time.time()
        batch_size = int(getattr(args, 'batch_size', 256))
        generated_batches = []
        for start in range(0, len(train_label), batch_size):
            labels_batch = train_label[start:start + batch_size].to(
                device, non_blocking=device_type == 'cuda'
            )
            generated = diffusion.sample(
                classes=labels_batch,
                cond_scale=cond_scale,
                clip_denoised=bool(args.clip_denoised),
            ).permute(0, 2, 1)
            generated_batches.append(generated.cpu().numpy())
        sampledata = np.concatenate(generated_batches, axis=0)
        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"经过的时间: {elapsed_time} 秒")

        if scaler is not None:
            sampledata = inverse_scale_values(sampledata, scaler)
        os.makedirs(os.path.dirname(args.syndata_path) or '.', exist_ok=True)
        np.savez(args.syndata_path,data=sampledata, label =  train_label.cpu().numpy())      

        #np.savez(args.syndata_path,data=sampledata.cpu().numpy(), label =  train_label.cpu().numpy())
    return sampledata

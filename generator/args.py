import time
import argparse
import torch
arg_parser = argparse.ArgumentParser(description='RANet Image classification')



# model arch related
arch_group = arg_parser.add_argument_group('arch', 'model architecture setting')
arch_group.add_argument('--model_name', type=str, default='DiffUnet')
arch_group.add_argument('--use_axis_grouped_stem', default=0, type=int,
                        help='add paired vfb/current axis encoding and cross-axis attention for 12-channel robot data')

# msdnet config
arch_group.add_argument('--embedding', type=int, default=48)
arch_group.add_argument('--hidden', type=int, default=64)

arch_group.add_argument('--num_head', type=int, default=1)
arch_group.add_argument('--num_encoder',type=int, default=1)

#TFS config
arch_group.add_argument('--lstm_hidden',type=int, default=64)
arch_group.add_argument('--num_layers',type=int, default=1)



# training related
optim_group = arg_parser.add_argument_group('optimization', 'optimization setting')
optim_group.add_argument('--epoch', default=50, type=int, metavar='N')
optim_group.add_argument('--eva_epoch', default=35, type=int, metavar='N')

optim_group.add_argument('-b', '--batch-size', default=64, type=int,metavar='N', help='mini-batch size (default: 64)')
optim_group.add_argument('--optimizer', default='adam', choices=['sgd', 'rmsprop', 'adam'], metavar='N',)
optim_group.add_argument('--lr', '--learning_rate', default=2e-3, type=float, metavar='LR',)
optim_group.add_argument('--lr_type', default='multistep', choices=['multistep', 'cosine','warmup'], metavar='LR',)
optim_group.add_argument('--grad_clip',default=1.,type=float)
optim_group.add_argument('--multiplier',default=2.5,type=float)
optim_group.add_argument('--schedule_name',default='linear',type=str)
optim_group.add_argument('--task',default='all',type=str)
optim_group.add_argument('--loss_type',default='mse',choices=['mse', 'mse+mmd'],type=str)
optim_group.add_argument('--sample_type',default='ddim',choices=['ddim', 'ddpm'],type=str)
optim_group.add_argument('--sampling_timesteps',default=50,type=int)
optim_group.add_argument('--ddim_eta', default=1.0, type=float,
                         help='noise scale used by DDIM sampling')
optim_group.add_argument('--cond_scale', default=2.0, type=float,
                         help='classifier-free guidance scale at sampling')
optim_group.add_argument('--cond_drop_prob', default=0.2, type=float,
                         help='condition dropout probability during training')
optim_group.add_argument('--clip_denoised', default=1, type=int,
                         help='clamp predicted x_start to [-1, 1] during sampling')
optim_group.add_argument('--use_minus_trend', default=1, type=int,
                         help='enable the frequency U-Net minusTrend block')
optim_group.add_argument('--condition_balanced_sampling', default=1, type=int,
                         help='sample each robot fault condition with balanced frequency')
optim_group.add_argument('--condition_adapter', default=1, type=int,
                         help='enable the condition-specific output adapter')
optim_group.add_argument('--discrete_condition_embedding', default=1, type=int,
                         help='use a lookup embedding for the seven robot conditions')
optim_group.add_argument('--x0_loss_weight', default=0.1, type=float,
                         help='auxiliary denoised-signal loss weight')
optim_group.add_argument('--zero_channel_loss_weight', default=0.2, type=float,
                         help='loss weight for condition-specific constant training channels')

arg_parser.add_argument('--input_size',default=14,type=int)
arg_parser.add_argument('--output_size',default=1,type=int)
arg_parser.add_argument('--window_size',default=48,type=int)
arg_parser.add_argument('--window_stride',default=16,type=int)
arg_parser.add_argument('--data_root',default=None,type=str)
arg_parser.add_argument('--dataset_file',default=None,type=str,
                        help='single robot CSV file to use, or all robot files when omitted')
arg_parser.add_argument('--condition_dim',default=4,type=int)
arg_parser.add_argument('--dropout',default=0.05,type=float)
arg_parser.add_argument('--arch',default='att+td',choices=['att', 'original', 'att+td', 'td'],type=str)

arg_parser.add_argument('--dataset',default='FD001',type=str)
arg_parser.add_argument('--state',default='train',type=str)

arg_parser.add_argument('--T',default=500,type=int)
arg_parser.add_argument('--w',default=1.8,type=float)

arg_parser.add_argument('--device',default=torch.device('cuda' if torch.cuda.is_available() else 'cpu' ),type=str)
arg_parser.add_argument('--model_path',default=None,type=str)
arg_parser.add_argument('--save_path',default='./weights/lstm_temp.pth',type=str)
arg_parser.add_argument('--syndata_path',default=None,type=str)

args = arg_parser.parse_args()

import argparse
import os
import sys
from pathlib import Path
import torch

CLASSIFIER_ROOT = Path(__file__).resolve().parent
REPO_ROOT = CLASSIFIER_ROOT.parent
for import_root in (CLASSIFIER_ROOT, REPO_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from exp.exp_classification import Exp_Classification




import random
import numpy as np

fix_seed = 2021
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)

import torch
def custom_repr(self):
    return f'{{Tensor:{tuple(self.shape)}}} {original_repr(self)}'

original_repr = torch.Tensor.__repr__
torch.Tensor.__repr__ = custom_repr







parser = argparse.ArgumentParser(description='TimesNet')

# basic config
parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                    help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
parser.add_argument('--model', type=str, required=True, default='Autoformer',
                    help='model name, options: [Autoformer, Transformer, TimesNet]')

# data loader
parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
parser.add_argument('--number_variable', type=int,default=7, help='number of variable')

parser.add_argument('--root_path', type=str, default='./data/raw_data/ETTh1/', help='root path of the data file')
parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
parser.add_argument('--generated_path', type=str, default=None,
                    help='generated .npz windows to classify after classifier training')
parser.add_argument('--dataset_file', type=str, default=None,
                    help='single robot CSV file to use, or all robot files when omitted')
parser.add_argument('--features', type=str, default='M',
                    help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
parser.add_argument('--freq', type=str, default='h',
                    help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

# forecasting task
parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
parser.add_argument('--label_len', type=int, default=0, help='start token length')
parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')


# model define
parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
parser.add_argument('--c_out', type=int, default=7, help='output size')
parser.add_argument('--num_class', type=int, default=None, help='number of classes for classification')
parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
parser.add_argument('--factor', type=int, default=1, help='attn factor')

parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
parser.add_argument('--embed', type=str, default='timeF',
                    help='time features encoding, options:[timeF, fixed, learned]')
parser.add_argument('--activation', type=str, default='gelu', help='activation')
parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')

# optimization
parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
parser.add_argument('--itr', type=int, default=1, help='experiments times')
parser.add_argument('--train_epochs', type=int, default=100, help='train epochs')
parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
parser.add_argument('--window_stride', type=int, default=16,
                    help='stride between classification windows')
parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
parser.add_argument('--des', type=str, default='test', help='exp description')
parser.add_argument('--loss', type=str, default='MSE', help='loss function')
parser.add_argument('--lradj', type=str, default='type2', help='adjust learning rate')
parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)
parser.add_argument('--decay_fac', type=float, default=0.75)

# GPU
parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
parser.add_argument('--use_mps', action='store_true', help='use Apple MPS backend when CUDA is unavailable', default=False)
parser.add_argument('--gpu', type=int, default=0, help='gpu')
parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

# patching
parser.add_argument('--patch_size', type=int, default=1)
parser.add_argument('--stride', type=int, default=1)
parser.add_argument('--ln', type=int, default=0)
parser.add_argument('--mlp', type=int, default=0)
parser.add_argument('--weight_decay', type=float, default=0)
parser.add_argument('--percent', type=int, default=5)
parser.add_argument('--pretrained', action='store_false',help='use finetuned GPT2',default=True)

parser.add_argument('--tokenization', type=str, default='patch', help='tokenization_method')
parser.add_argument('--training_strategy', type=str, default='none', help='training_strategy')
parser.add_argument('--d_factor', type=int, default=2, 
                   help='隐藏层维度的缩放因子,默认为2')
parser.add_argument('--p_factor', type=int, default=2, 
                   help='隐藏层维度的缩放因子,默认为2')
parser.add_argument('--wv', type=str, default='db1',
                    help='Wavelet filter type. Supports all wavelets available in PyTorch Wavelets')
parser.add_argument('--m', type=int, default=3, help='Number of levels for the stationary wavelet transform')
parser.add_argument('--kernel_size', default=None, help='Specify the length of randomly initialized wavelets (if not None)')
parser.add_argument('--patch_configs', type=str, default=None,
                    help='Patch configuration for each wavelet level. Format: "patch_size,stride;patch_size,stride;..." Example: "16,8;12,6;8,4"')
parser.add_argument('--num_heads', type=int, default=8,
                    help='attention heads used only when cross_scale_mode=attention')
parser.add_argument('--use_axis_grouped_features', type=int, default=0,
                    help='pair each vfb_i/current_i channel and attend across six axes for robot classification')
parser.add_argument('--cross_scale_mode', type=str, choices=['linear', 'attention'], default='attention',
                    help='cross-wavelet fusion: attention by default, or lightweight linear mixing')
parser.add_argument('--patch_relation_mode', type=str, choices=['local_conv', 'none'], default='local_conv',
                    help='patch relation module: local depthwise convolution or disabled')
parser.add_argument('--patch_kernel_size', type=int, default=3,
                    help='odd kernel size for local patch relation modeling')
parser.add_argument('--granularity_mode', type=str, choices=['adaptive', 'fixed'], default='adaptive',
                    help='multi-granularity patch branches or the fixed single-patch baseline')
parser.add_argument('--granularity_configs', type=str, default=None,
                    help='candidate patch_size,stride pairs, e.g. "8,4;16,8;24,12"')

args = parser.parse_args()
if args.task_name == 'classification' and args.data == 'fault':
    # The fault CSVs contain six torque and six current channels and use
    # four independent fault indicators for multi-label supervision.
    args.enc_in = 12
    args.dec_in = 12
    args.c_out = 12
    args.number_variable = 12
    args.num_class = 4
    if args.root_path == './data/raw_data/ETTh1/':
        args.root_path = './data'
args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False
dataset_tag = Path(args.dataset_file).stem if args.dataset_file else None
dataset_tag_part = '_df{}'.format(dataset_tag) if dataset_tag else ''
if args.use_axis_grouped_features:
    dataset_tag_part += '_axisgrouped'

if args.use_gpu and args.use_multi_gpu:
    args.dvices = args.devices.replace(' ', '')
    device_ids = args.devices.split(',')
    args.device_ids = [int(id_) for id_ in device_ids]
    args.gpu = args.device_ids[0]

print('Args in experiment:')
print(args)



if args.task_name == 'long_term_forecast':
    Exp = Exp_Long_Term_Forecast
elif args.task_name == 'classification':
    Exp = Exp_Classification

if args.is_training:
    mses = []
    maes = []
    smapes = []
    msaes = []
    owas = []
    mapes = []

    for ii in range(args.itr):
        # setting record of experiments
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_fc{}_eb{}_xsm{}_prm{}_pk{}_gm{}{}_dt{}_{}'.format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.factor,
            args.embed,
            args.cross_scale_mode,
            args.patch_relation_mode,
            args.patch_kernel_size,
            args.granularity_mode,
            dataset_tag_part,
            args.des, ii)
        
        path = os.path.join(args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)
        
      


        exp = Exp(args)  # set experiments
       
        print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
        exp.train(setting)
       
        if args.task_name == 'long_term_forecast':
            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            best_model_path = path + '/' + 'checkpoint.pth'
            exp.model.load_state_dict(torch.load(best_model_path))
            mse, mae = exp.test(setting)
            mses.append(mse)
            maes.append(mae)
            torch.cuda.empty_cache()
        elif args.task_name == 'classification':
            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            best_model_path = path + '/' + 'checkpoint.pth'
            exp.model.load_state_dict(torch.load(best_model_path, map_location=exp.device))
            exp.test(setting)
            torch.cuda.empty_cache()
            
       
    
    if args.task_name == 'long_term_forecast':
        print('mse_means: ', np.array(mses),'mean: ', np.mean(np.array(mses)))
        print('mae_means: ', np.array(maes),'mean: ', np.mean(np.array(maes)))
    elif args.task_name == 'classification':
        print('classification run completed')
   
else:
    ii = 0
    setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_fc{}_eb{}_xsm{}_prm{}_pk{}_gm{}{}_dt{}_{}'.format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.factor,
            args.embed,
            args.cross_scale_mode,
            args.patch_relation_mode,
            args.patch_kernel_size,
            args.granularity_mode,
            dataset_tag_part,
            args.des, ii)

 
    path = os.path.join(args.checkpoints, setting)
    best_model_path = os.path.join(path, 'checkpoint.pth')
    if not os.path.isfile(best_model_path):
        raise FileNotFoundError(
            'checkpoint not found for evaluation: {}. Run training first or '
            'set --checkpoints to the training output directory.'.format(best_model_path)
        )

    exp = Exp(args)  # set experiments
    exp.model.load_state_dict(torch.load(best_model_path, map_location=exp.device))
    print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
    exp.test(setting, test=1)
    torch.cuda.empty_cache()

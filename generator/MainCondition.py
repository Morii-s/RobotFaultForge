import numpy as np
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

#os.environ["CUDA_VISIBLE_DEVICES"] = "3"
from TrainCondition import train, sample
import sys
from data.CMAPSSDataset import CMAPSSDataset
import wandb
from utils import wandb_record,torch_seed
from eva_regressor import predictive_score_metrics
from data_process import load_train_data,load_test_data,load_test_data_rul,load_train_data_rul
from measure_score.Utils.discriminative_metric import discriminative_score_metrics
from measure_score.Utils.context_fid import Context_FID
from measure_score.Utils.cross_correlation import CrossCorrelLoss

from args import args
import torch
from common.fault_data import group_by_condition, load_fault_windows, inverse_scale_values
from measure_score.Utils.margin_stats import compare_margin_stats

os.environ["WANDB_MODE"] = "offline"
rmse_list,score_list,acc_list, FID_list, CorrelLoss_list, mae_list = [],[],[],[],[],[]


def _as_numpy(values):
    return values.detach().cpu().numpy() if torch.is_tensor(values) else np.asarray(values)


def _safe_condition_metrics(real, generated):
    """Compute condition metrics while allowing a small or constant group."""
    if len(real) < 2 or len(generated) < 2:
        return {
            'context_fid': float('nan'),
            'discriminative_score': float('nan'),
            'cross_correlation': float('nan'),
            'std_ratio': float('nan'),
            'zero_rate_mae': float('nan'),
        }
    try:
        context_fid = float(Context_FID(real, generated, device=str(args.device)))
    except Exception as exc:
        print('Context FID skipped for small/invalid group: {}'.format(exc))
        context_fid = float('nan')
    try:
        discriminative_score = float(discriminative_score_metrics(real, generated)[0])
    except Exception as exc:
        print('discriminator skipped for group: {}'.format(exc))
        discriminative_score = float('nan')
    try:
        correlation = float(CrossCorrelLoss(real, name=args.dataset)(torch.from_numpy(generated)))
    except Exception as exc:
        print('cross-correlation skipped for group: {}'.format(exc))
        correlation = float('nan')
    margins = compare_margin_stats(real, generated)
    return {
        'context_fid': context_fid,
        'discriminative_score': discriminative_score,
        'cross_correlation': correlation,
        'std_ratio': margins['std_ratio'],
        'zero_rate_mae': margins['zero_rate_mae'],
    }


def _evaluate_per_condition(real_test, test_labels, generated, generated_labels):
    real_groups = group_by_condition(real_test, test_labels)
    generated_groups = group_by_condition(generated, generated_labels)
    results = {}
    for name, generated_group in generated_groups.items():
        real_group = real_groups.get(name)
        if real_group is None:
            print('[per-condition] {} skipped: no held-out real windows'.format(name))
            continue
        metrics = _safe_condition_metrics(real_group, generated_group)
        results[name] = metrics
        print('[per-condition] {} {}'.format(name, metrics))
        if wandb.run is not None:
            prefix = 'pc_{}'.format(Path(name).stem)
            for metric_name, value in metrics.items():
                wandb.run.summary['{}_{}'.format(prefix, metric_name)] = value
    return results


if __name__ == '__main__':
    if len(sys.argv)==1:
        print('-------no prompt--------')
        args.epoch = 50
        args.dataset = 'FD001'
        args.lr = 2e-3
        args.state = 'sample' # all,train,sample,eval
        args.model_name = 'DiffUnet_fre' 
        args.T = 1000
        args.window_size = 48
        args.w = 0
        args.input_size = 14

    if args.cond_drop_prob == 0 and args.cond_scale != 1.0:
        print('cond_drop_prob=0 disables classifier-free guidance, forcing cond_scale=1.0')
        args.cond_scale = 1.0

    if args.dataset == 'robot_fault' and args.model_name != 'DiffUnet_fre':
        raise ValueError('robot_fault currently supports model_name=DiffUnet_fre only')
    wandb.init(project="MetaIndux-TS", tags=['all'], config=args )
    train_loop = 1
    torch_seed(3)
    weights_dir = Path(__file__).resolve().parent / 'weights'
    architecture_suffix = (
        '_axisgrouped' if bool(getattr(args, 'use_axis_grouped_stem', 0)) else ''
    )
    sample_architecture_suffix = architecture_suffix + ('_' if architecture_suffix else '')
    if args.model_path is None:
        args.model_path = str(weights_dir / (
            args.model_name + '_' + args.dataset + '_' + str(args.window_size) +
            architecture_suffix + '.pth'
        ))
    if args.syndata_path is None:
        args.syndata_path = str(weights_dir / 'syn_data' / (
            'syn_' + args.dataset + '_' + args.model_name + '_' +
            str(args.window_size) + sample_architecture_suffix + args.sample_type + '.npz'
        ))

    scaler = None
    if args.dataset == 'robot_fault':
        args.input_size = 12
        args.condition_dim = 4
        data_root = args.data_root or str(REPO_ROOT / 'data')
        train_np, train_label_np, scaler = load_fault_windows(
            data_root,
            seq_len=args.window_size,
            stride=args.window_stride,
            flag='train',
            scale='minmax',
            dataset_file=args.dataset_file,
        )
        test_np, test_label_np, _ = load_fault_windows(
            data_root,
            seq_len=args.window_size,
            stride=args.window_stride,
            flag='test',
            scale='minmax',
            dataset_file=args.dataset_file,
        )
        train_data = torch.from_numpy(train_np)
        train_label = torch.from_numpy(train_label_np)
        test_data = torch.from_numpy(test_np)
        test_label = torch.from_numpy(test_label_np)
        eval_train_data = inverse_scale_values(train_np, scaler)
        eval_test_data = inverse_scale_values(test_np, scaler)
    else:
        datasets = CMAPSSDataset(fd_number=args.dataset, sequence_length=args.window_size, deleted_engine=[1000])
        train_data = datasets.get_train_data()
        train_data,train_label = datasets.get_feature_slice(train_data), datasets.get_label_slice(train_data)

        test_data = datasets.get_test_data()
        test_data,test_label = datasets.get_last_data_slice(test_data)
        eval_train_data = train_data
        eval_test_data = test_data
    
    train_data,train_label = train_data[0:len(train_data)], train_label[0:len(train_label)]
    print("train_data.shape:",train_data.shape,"      test_data.shape:",test_data.shape)
    
    
    if args.state == "train" or args.state == "all":
        train(args,train_data,train_label)
        sample(args, train_label, scaler=scaler)
    elif args.state == "sample":
        sample(args, train_label, scaler=scaler)
    if args.state == "eval" or args.state == "all" or args.state == "sample":
        syn_dataset = np.load(args.syndata_path)
        syn_data = syn_dataset['data']
        original_data_test = {'data':eval_test_data,'label':test_label}
        original_data_train = {'data':eval_train_data,'label':train_label}
        concat_data = {}
        random_indices = np.random.choice(train_data.shape[0], size=len(train_data) // 10 , replace=False)

        for i in range(train_loop):
            if args.dataset == 'robot_fault':
                rmse = mae = score = float('nan')
                print('RUL predictive score is skipped for robot_fault labels.')
            else:
                rmse,mae, score= predictive_score_metrics(args, original_data_test, syn_dataset)
            real_train_numpy = eval_train_data.cpu().numpy() if torch.is_tensor(eval_train_data) else eval_train_data
            discriminative_score, fake_accuracy, real_accuracy = discriminative_score_metrics(real_train_numpy, syn_data)
            Context_FID_score = Context_FID(
                real_train_numpy,
                syn_data,
                device=str(args.device),
            ) # Context_FID分数计算
            print("Context_FID_score:", Context_FID_score)

            loss_function = CrossCorrelLoss(real_train_numpy, name=args.dataset) # Correlation分数计算
            CrossCorrel_Loss = loss_function(torch.tensor(syn_data))
            rmse_list.append(rmse); score_list.append(score); acc_list.append(discriminative_score)
            mae_list.append(mae); FID_list.append(Context_FID_score); CorrelLoss_list.append(CrossCorrel_Loss)

        if args.dataset == 'robot_fault':
            _evaluate_per_condition(
                _as_numpy(eval_test_data),
                _as_numpy(test_label),
                np.asarray(syn_data),
                np.asarray(syn_dataset['label']),
            )
            margins = compare_margin_stats(real_train_numpy, np.asarray(syn_data))
            print('overall margin statistics:', margins)
            if wandb.run is not None:
                wandb.run.summary['std_ratio'] = margins['std_ratio']
                wandb.run.summary['zero_rate_mae'] = margins['zero_rate_mae']

        wandb_record(rmse_list,mae_list,score_list, acc_list,FID_list,CorrelLoss_list)
        wandb.finish()


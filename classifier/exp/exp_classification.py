import os
import warnings

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from data_provider.data_factory import data_provider
from common.fault_data import condition_names, load_generated_windows
from models import FreqMixer

warnings.filterwarnings('ignore')


class Exp_Classification(object):
    """Supervised multi-label training for the robot fault CSV dataset."""

    def __init__(self, args):
        self.args = args
        self.model_dict = {'FreqMixer': FreqMixer}
        self.device = self._select_device()
        self.model = self._build_model()
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=args.learning_rate,
            weight_decay=getattr(args, 'weight_decay', 0.0),
        )

    def _select_device(self):
        if self.args.use_gpu and torch.cuda.is_available():
            device = torch.device('cuda:0')
        elif getattr(self.args, 'use_mps', False) and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
        print('Use device: {}'.format(device))
        return device

    def _build_model(self):
        return self.model_dict[self.args.model].Model(self.args).to(self.device)

    def _get_data(self, flag):
        return data_provider(self.args, flag)

    def _run_epoch(self, loader, training):
        self.model.train(training)
        losses = []
        all_logits = []
        all_labels = []
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for batch_x, labels in tqdm(loader, leave=False):
                batch_x = batch_x.float().to(self.device)
                labels = labels.float().to(self.device)
                if training:
                    self.optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = self.criterion(logits, labels)
                if training:
                    loss.backward()
                    self.optimizer.step()
                losses.append(loss.item())
                all_logits.append(logits.detach().cpu())
                all_labels.append(labels.detach().cpu())

        logits = torch.cat(all_logits) if all_logits else torch.empty((0, self.args.num_class))
        labels = torch.cat(all_labels) if all_labels else torch.empty((0, self.args.num_class))
        return float(np.mean(losses)) if losses else float('inf'), logits, labels

    @staticmethod
    def _metrics(logits, labels):
        if len(labels) == 0:
            return {'exact_match': 0.0, 'micro_f1': 0.0, 'macro_f1': 0.0}
        pred = (torch.sigmoid(logits) >= 0.5).numpy().astype(np.int32)
        true = labels.numpy().astype(np.int32)
        tp = ((pred == 1) & (true == 1)).sum(axis=0)
        fp = ((pred == 1) & (true == 0)).sum(axis=0)
        fn = ((pred == 0) & (true == 1)).sum(axis=0)
        f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        micro_f1 = 2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1)
        return {
            'exact_match': float((pred == true).all(axis=1).mean()),
            'micro_f1': float(micro_f1),
            'macro_f1': float(f1.mean()),
        }

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        _, val_loader = self._get_data(flag='val')
        checkpoint_dir = os.path.join(self.args.checkpoints, setting)
        os.makedirs(checkpoint_dir, exist_ok=True)
        best_val = float('inf')
        stale_epochs = 0

        for epoch in range(self.args.train_epochs):
            train_loss, _, _ = self._run_epoch(train_loader, training=True)
            val_loss, val_logits, val_labels = self._run_epoch(val_loader, training=False)
            metrics = self._metrics(val_logits, val_labels)
            print(
                'Epoch: {} | train_loss: {:.6f} | val_loss: {:.6f} | '
                'micro_f1: {:.4f} | macro_f1: {:.4f}'.format(
                    epoch + 1, train_loss, val_loss,
                    metrics['micro_f1'], metrics['macro_f1']))

            if val_loss < best_val:
                best_val = val_loss
                stale_epochs = 0
                torch.save(self.model.state_dict(), os.path.join(checkpoint_dir, 'checkpoint.pth'))
            else:
                stale_epochs += 1
                if stale_epochs >= self.args.patience:
                    print('Early stopping')
                    break

        del train_data

    def _extract_split(self, setting, flag):
        _, data_loader = self._get_data(flag=flag)
        logits_list = []
        labels_list = []
        self.model.eval()
        with torch.no_grad():
            for batch_x, labels in tqdm(data_loader):
                batch_x = batch_x.float().to(self.device)
                logits_list.append(self.model(batch_x).cpu())
                labels_list.append(labels.float().cpu())

        logits = torch.cat(logits_list).numpy() if logits_list else np.empty((0, self.args.num_class))
        labels = torch.cat(labels_list).numpy() if labels_list else np.empty((0, self.args.num_class))
        folder_path = os.path.join('./results', setting)
        os.makedirs(folder_path, exist_ok=True)
        np.save(os.path.join(folder_path, '{}_logits.npy'.format(flag)), logits)
        np.save(os.path.join(folder_path, '{}_labels.npy'.format(flag)), labels)
        metrics = self._metrics(torch.from_numpy(logits), torch.from_numpy(labels))
        print('{} logits shape: {}, labels shape: {}, metrics: {}'.format(
            flag, logits.shape, labels.shape, metrics))
        return logits, labels

    def _extract_generated(self, setting):
        generated_values, generated_labels = load_generated_windows(
            self.args.generated_path,
            seq_len=self.args.seq_len,
            channels=self.args.enc_in,
        )
        train_set, _ = self._get_data(flag='train')
        generated_values = train_set.transform_external(generated_values)
        del train_set

        logits_list = []
        labels_list = []
        self.model.eval()
        batch_size = self.args.batch_size
        with torch.no_grad():
            for start in range(0, len(generated_values), batch_size):
                batch_x = torch.from_numpy(generated_values[start:start + batch_size])
                batch_labels = torch.from_numpy(generated_labels[start:start + batch_size])
                logits_list.append(self.model(batch_x.float().to(self.device)).cpu())
                labels_list.append(batch_labels.float())

        logits = torch.cat(logits_list).numpy()
        labels = torch.cat(labels_list).numpy()
        folder_path = os.path.join('./results', setting)
        os.makedirs(folder_path, exist_ok=True)
        np.save(os.path.join(folder_path, 'generated_logits.npy'), logits)
        np.save(os.path.join(folder_path, 'generated_labels.npy'), labels)
        metrics = self._metrics(torch.from_numpy(logits), torch.from_numpy(labels))
        print('generated logits shape: {}, labels shape: {}, metrics: {}'.format(
            logits.shape, labels.shape, metrics))
        condition_names_for_samples = condition_names(labels)
        for condition in dict.fromkeys(condition_names_for_samples.tolist()):
            condition_mask = condition_names_for_samples == condition
            condition_metrics = self._metrics(
                torch.from_numpy(logits[condition_mask]),
                torch.from_numpy(labels[condition_mask]),
            )
            print('[generated per-condition] {} metrics: {}'.format(
                condition, condition_metrics))
        return logits, labels

    def test(self, setting, test=1):
        result = self._extract_split(setting, 'test')
        if self.args.generated_path:
            self._extract_generated(setting)
        return result

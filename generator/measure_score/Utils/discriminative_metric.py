"""Post-hoc GRU discriminator for real versus generated time-series windows.

The original TimeGAN utility used TensorFlow 1 ``GRUCell``. This project runs
with PyTorch, so the metric keeps the same public function and training budget
while using a small PyTorch GRU classifier instead.
"""

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from torch import nn


class _GRUDiscriminator(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, values):
        _, state = self.gru(values)
        return self.output(state[-1]).squeeze(-1)


def _split(values, train_rate=0.8):
    indices = np.random.permutation(len(values))
    split = int(len(values) * train_rate)
    split = min(max(split, 1), len(values) - 1)
    return values[indices[:split]], values[indices[split:]]


def _batch(values, batch_size):
    indices = np.random.randint(0, len(values), size=batch_size)
    return torch.from_numpy(values[indices])


def discriminative_score_metrics(ori_data, generated_data):
    """Train a post-hoc GRU discriminator and return score and accuracies."""
    real = np.asarray(ori_data, dtype=np.float32)
    fake = np.asarray(generated_data, dtype=np.float32)
    if real.ndim != 3 or fake.ndim != 3:
        raise ValueError('ori_data and generated_data must have shape [N, seq_len, channels]')
    if real.shape[-1] != fake.shape[-1]:
        if fake.shape[-1] == 21:
            fake = fake[:, :, [1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 19, 20]]
        else:
            raise ValueError('real and generated data must have the same channel count')
    if len(real) < 2 or len(fake) < 2:
        return float('nan'), float('nan'), float('nan')

    real_train, real_test = _split(real)
    fake_train, fake_test = _split(fake)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    hidden_dim = max(1, real.shape[-1] // 2)
    model = _GRUDiscriminator(real.shape[-1], hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.BCEWithLogitsLoss()
    iterations = 3000
    batch_size = min(128, max(len(real_train), len(fake_train)))

    model.train()
    for step in range(iterations):
        real_batch = _batch(real_train, batch_size).to(device)
        fake_batch = _batch(fake_train, batch_size).to(device)
        real_logits = model(real_batch)
        fake_logits = model(fake_batch)
        loss = criterion(real_logits, torch.ones_like(real_logits))
        loss = loss + criterion(fake_logits, torch.zeros_like(fake_logits))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 500 == 0:
            print('Loss: {:.6f}'.format(loss.item()))

    model.eval()
    with torch.no_grad():
        real_scores = torch.sigmoid(model(torch.from_numpy(real_test).to(device))).cpu().numpy()
        fake_scores = torch.sigmoid(model(torch.from_numpy(fake_test).to(device))).cpu().numpy()

    scores = np.concatenate((real_scores, fake_scores))
    labels = np.concatenate((np.ones(len(real_scores)), np.zeros(len(fake_scores))))
    predictions = scores > 0.5
    accuracy = accuracy_score(labels, predictions)
    fake_accuracy = accuracy_score(np.zeros(len(fake_scores)), fake_scores > 0.5)
    real_accuracy = accuracy_score(np.ones(len(real_scores)), real_scores > 0.5)
    discriminative_score = abs(0.5 - accuracy)
    print('Fake Accuracy: ', fake_accuracy)
    print('Real Accuracy: ', real_accuracy)
    print('Discriminative Score:', discriminative_score)
    return discriminative_score, fake_accuracy, real_accuracy

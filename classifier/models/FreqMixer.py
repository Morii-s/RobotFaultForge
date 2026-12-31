import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
import pandas as pd
import pywt
from einops import rearrange
from utils.RevIN import RevIN
from math import sqrt


class WaveletCrossMLPModel(nn.Module):
    def __init__(self, input_dim, output_dim, wavelet_levels, d_model, patch_num,
                 dropout=0.1, d_factor=2, p_factor=2, num_heads=8,
                 cross_scale_mode='attention'):
        super(WaveletCrossMLPModel, self).__init__()
        
        assert input_dim == output_dim
        
        self.input_dim = input_dim
        self.d_model = d_model
        self.d_ff = input_dim * d_factor
        self.wavelet_levels = wavelet_levels
        self.patch_num = patch_num
        
        self.cross_scale_mode = cross_scale_mode
        if cross_scale_mode == 'attention':
            self.cross_attentions = nn.ModuleList([
                CrossAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
                for _ in range(wavelet_levels)
            ])
            self.level_mixer = None
        else:
            self.cross_attentions = nn.ModuleList()
            self.level_mixer = WaveletLevelMixer(wavelet_levels, dropout=dropout)
        
        self.channel_mixing = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_features=input_dim, out_features=self.d_ff),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(in_features=self.d_ff, out_features=input_dim),
            )
        ])

        self.dropout = nn.Dropout(dropout)

        self.wavelet_level_enc = nn.Parameter(torch.zeros(1, wavelet_levels, 1, d_model))
        nn.init.xavier_uniform_(self.wavelet_level_enc)
        
    def forward(self, x):
        # [B*M, wavelet_levels, num_patch, d_model]
        batch_size, wavelet_levels, num_patch, d_model = x.shape

        wavelet_features = []
        for i in range(wavelet_levels):
            wavelet_features.append(x[:, i])  # [B*M, num_patch, d_model]
        
        for i in range(wavelet_levels):
            wavelet_features[i] = wavelet_features[i] + self.wavelet_level_enc[:, i]
        
        x_combined = torch.stack(wavelet_features, dim=1)
        if self.cross_scale_mode == 'attention':
            # Model global dependencies on one summary token per wavelet level,
            # then broadcast the update back through a residual connection.
            scale_tokens = x_combined.mean(dim=2)
            attended_tokens = []
            for i in range(wavelet_levels):
                other_levels = [
                    scale_tokens[:, j:j + 1]
                    for j in range(wavelet_levels)
                    if j != i
                ]
                if other_levels:
                    key_value = torch.cat(other_levels, dim=1)
                    attended_token = self.cross_attentions[i](
                        scale_tokens[:, i:i + 1], key_value
                    )
                else:
                    attended_token = scale_tokens[:, i:i + 1]
                attended_tokens.append(attended_token.squeeze(1))
            global_updates = torch.stack(attended_tokens, dim=1)
            x_combined = x_combined + self.dropout(global_updates.unsqueeze(2))
        else:
            x_combined = self.level_mixer(x_combined)
        
        x_flat = rearrange(x_combined, 'b w n d -> b n (w d)')  # [B*M, num_patch, wavelet_levels*d_model]
        
        for channel_mixer in self.channel_mixing:
            x_flat = x_flat + self.dropout(channel_mixer(x_flat))

        x_output = rearrange(x_flat, 'b n (w d) -> b w n d', w=wavelet_levels, d=d_model)
        
        return x_output  # [B*M, wavelet_levels, num_patch, d_model]


class WaveletLevelMixer(nn.Module):
    """Mix wavelet levels without constructing token-to-token attention maps."""

    def __init__(self, wavelet_levels, dropout=0.1):
        super().__init__()
        self.level_projection = nn.Linear(wavelet_levels, wavelet_levels, bias=False)
        nn.init.eye_(self.level_projection.weight)
        self.dropout = nn.Dropout(dropout)
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        # x: [batch, wavelet_levels, patches, channels]
        projected = self.level_projection(x.permute(0, 2, 3, 1))
        projected = projected.permute(0, 3, 1, 2)
        return x + self.residual_scale * self.dropout(projected - x)


class LocalPatchMixer(nn.Module):
    """Model neighboring patch dependencies with a depthwise temporal convolution."""

    def __init__(self, d_model, kernel_size=3, dropout=0.1):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError('patch kernel size must be odd')

        self.norm = nn.LayerNorm(d_model)
        self.depthwise = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
            bias=False,
        )
        self.pointwise = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        batch_size, wavelet_levels, patch_num, d_model = x.shape
        normalized = self.norm(x)
        local = normalized.reshape(
            batch_size * wavelet_levels, patch_num, d_model
        ).transpose(1, 2)
        local = self.depthwise(local)
        local = self.pointwise(local)
        local = self.activation(local)
        local = local.transpose(1, 2).reshape(
            batch_size, wavelet_levels, patch_num, d_model
        )
        return x + self.residual_scale * self.dropout(local)


class AxisGroupedFeatureMixer(nn.Module):
    """Fuse each vfb/current axis pair, then model relations across axes."""

    def __init__(self, d_model, num_heads=4, dropout=0.1):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError('axis-grouped feature width must be divisible by num_heads')
        self.pair_fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.attention_norm = nn.LayerNorm(d_model)
        self.axis_attention = nn.MultiheadAttention(
            d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.feedforward_norm = nn.LayerNorm(d_model)
        self.feedforward = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, channel_features):
        # Input [B, 12, W, P, D] ordered as six vfb then six current channels.
        batch, channels, wavelets, patches, width = channel_features.shape
        if channels != 12:
            raise ValueError('axis-grouped classifier features require 12 ordered channels')
        paired = channel_features.reshape(batch, 2, 6, wavelets, patches, width)
        paired = paired.permute(0, 3, 4, 2, 1, 5).reshape(
            batch, wavelets, patches, 6, width * 2
        )
        axes = self.pair_fusion(paired)
        axes = axes.reshape(batch * wavelets * patches, 6, width)
        normalized = self.attention_norm(axes)
        attended, _ = self.axis_attention(normalized, normalized, normalized)
        axes = axes + self.dropout(attended)
        axes = axes + self.feedforward(self.feedforward_norm(axes))
        axes = axes.reshape(batch, wavelets, patches, 6, width).mean(dim=3).mean(dim=2)
        return axes.reshape(batch, wavelets * width)


class AdaptiveGranularityFusion(nn.Module):
    """Fuse candidate patch granularities with learned cross-granularity gates."""

    def __init__(self, num_granularities, d_model, dropout=0.1):
        super().__init__()
        self.num_granularities = num_granularities
        self.granularity_projection = nn.Linear(
            num_granularities, num_granularities, bias=False
        )
        nn.init.eye_(self.granularity_projection.weight)
        self.gate = nn.Sequential(
            nn.LayerNorm(num_granularities),
            nn.Linear(num_granularities, num_granularities),
        )
        self.dropout = nn.Dropout(dropout)
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        # x: [batch, granularities, patches, channels]
        projected = self.granularity_projection(x.permute(0, 2, 3, 1))
        projected = projected.permute(0, 3, 1, 2)
        mixed = x + self.residual_scale * self.dropout(projected - x)

        summary = mixed.mean(dim=(2, 3))
        weights = torch.softmax(self.gate(summary), dim=-1)
        fused = (mixed * weights[:, :, None, None]).sum(dim=1)
        return fused


class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        self.is_ln = configs.ln
        self.task_name = configs.task_name
        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len
        self.patch_size = configs.patch_size
        self.stride = configs.stride
        self.patch_num = (configs.seq_len - self.patch_size) // self.stride + 1
        self.padding_patch_layer = nn.ReplicationPad1d((0, self.stride))
        self.patch_num += 1
        self.m = configs.m
        self.d_model = configs.d_model
        self.enc_in = configs.enc_in
        self.use_axis_grouped_features = bool(
            getattr(configs, 'use_axis_grouped_features', 0)
        )
        if self.use_axis_grouped_features and configs.enc_in != 12:
            raise ValueError('axis-grouped features require 12 ordered vfb/current channels')
        self.revin = RevIN(self.enc_in, eps=1e-5, affine = True, subtract_last = False)

        self.wavelet_embedding = WaveletEmbedding(
            d_channel=configs.enc_in,
            swt=True,
            requires_grad=False,
            wv=configs.wv if hasattr(configs, 'wv') else 'db1',
            m=configs.m if hasattr(configs, 'm') else 3
        )

        self.inverse_wavelet = WaveletEmbedding(
            d_channel=configs.enc_in,
            swt=False,
            requires_grad=False,
            wv=configs.wv if hasattr(configs, 'wv') else 'db1',
            m=configs.m if hasattr(configs, 'm') else 3
        )

        self.freq_adaptive_patch = FrequencyAdaptivePatchEmbedding(
            seq_len=configs.seq_len,
            wavelet_levels=configs.m + 1,
            d_model=configs.d_model,
            base_patch_size=configs.patch_size,
            stride=configs.stride,
            num_heads=getattr(configs, 'num_heads', 8),
            dropout=getattr(configs, 'dropout', 0.1),
            patch_configs=getattr(configs, 'patch_configs', None),
            cross_scale_mode=getattr(configs, 'cross_scale_mode', 'attention'),
            granularity_mode=getattr(configs, 'granularity_mode', 'adaptive'),
            granularity_configs=getattr(configs, 'granularity_configs', None),
        )
        self.patch_num = self.freq_adaptive_patch.target_patch_num
        self.cross_scale_mode = getattr(configs, 'cross_scale_mode', 'attention')
        self.patch_relation_mode = getattr(configs, 'patch_relation_mode', 'local_conv')

        if self.patch_relation_mode == 'local_conv':
            self.patch_relation = LocalPatchMixer(
                d_model=self.d_model,
                kernel_size=getattr(configs, 'patch_kernel_size', 3),
                dropout=getattr(configs, 'dropout', 0.1),
            )
        else:
            self.patch_relation = nn.Identity()

        self.p_ff = self.patch_num * getattr(configs, 'p_factor', 2)
        self.patch_mixing = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.patch_num, self.p_ff),  
                nn.GELU(),
                nn.Dropout(getattr(configs, 'dropout', 0.1)),
                nn.Linear(self.p_ff, self.patch_num)  
            ) 
        ])


        self.mlp_model = WaveletCrossMLPModel(
            input_dim=self.d_model * (self.m + 1),  
            output_dim=self.d_model * (self.m + 1),
            wavelet_levels=self.m + 1, 
            d_model=self.d_model,     
            dropout=getattr(configs, 'dropout', 0.1),
            d_factor = getattr(configs, 'd_factor', 2),
            patch_num = self.patch_num,
            num_heads=getattr(configs, 'num_heads', 8),
            cross_scale_mode=self.cross_scale_mode,
        )

        self.in_layer = nn.Linear(configs.patch_size, self.d_model)
        self.classifier = None
        self.num_class = getattr(configs, 'num_class', None)
        if self.use_axis_grouped_features and self.task_name == 'classification':
            axis_heads = min(getattr(configs, 'num_heads', 4), self.d_model)
            while self.d_model % axis_heads != 0:
                axis_heads -= 1
            self.axis_grouped_mixer = AxisGroupedFeatureMixer(
                self.d_model,
                num_heads=axis_heads,
                dropout=getattr(configs, 'dropout', 0.1),
            )
        else:
            self.axis_grouped_mixer = None

        if self.task_name == 'long_term_forecast':
            self.out_layer = nn.Linear(int(self.d_model * (self.patch_num)), configs.pred_len)

        elif self.task_name == 'classification':
            if self.num_class is not None:
                self.classifier = self._build_classifier(self.num_class)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        if self.task_name == 'long_term_forecast':
            dec_out = self.forecast(x_enc)
            return dec_out[:, -self.pred_len:, :]
        elif self.task_name == 'classification':
            return self.classification(x_enc)
        return None

    def _build_classifier(self, num_class):
        feature_multiplier = 2 if self.use_axis_grouped_features else 1
        return nn.Sequential(
            nn.LayerNorm(self.d_model * (self.m + 1) * feature_multiplier),
            nn.Linear(self.d_model * (self.m + 1) * feature_multiplier, self.d_model),
            nn.GELU(),
            nn.Dropout(getattr(self.configs, 'dropout', 0.1)),
            nn.Linear(self.d_model, num_class)
        )

    def forecast(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):

        B, L, M = x_enc.shape
        x_enc = self.revin(x_enc, 'norm')

        x_enc = x_enc.permute(0, 2, 1)  # [B, M, L]
        x = self.wavelet_embedding(x_enc)
        B, M, wavelet_levels, L = x.shape
        x = rearrange(x, 'b m c l -> (b m) c l')


        freq_enhanced = self.freq_adaptive_patch(x.float())
        # freq_enhanced: [B*M, wavelet_levels, target_patch_num, d_model]
        freq_enhanced = self.patch_relation(freq_enhanced)
        
        patch_mlp_in = freq_enhanced.permute(0, 1, 3, 2)
        patch_mlp_out = patch_mlp_in
        for module in self.patch_mixing:
            patch_mlp_out = module(patch_mlp_out)
        
        enhanced_embedding = freq_enhanced + patch_mlp_out.permute(0, 1, 3, 2)
        

        mlp_output = self.mlp_model(enhanced_embedding)
        
        last_embedding = rearrange(mlp_output, 'b m n c -> b m (n c)')
        outputs = self.out_layer(last_embedding)
        
        outputs = rearrange(outputs, '(b m) c h -> b m c h', b=B, m=M)

        outputs = self.inverse_wavelet(outputs)
        outputs = rearrange(outputs, 'b m l -> b l m')
        outputs = self.revin(outputs, 'denorm')

        return outputs

    def classification(self, x_enc, x_mark_enc=None):
        """
        分类任务的前向传播
        x_enc: [B, L, M]
        return:
            [B, num_class] when num_class is set
            [B, wavelet_levels * d_model] when num_class is not set
        """
        B, L, M = x_enc.shape
        x_enc = self.revin(x_enc, 'norm')

        x_enc = x_enc.permute(0, 2, 1)  # [B, M, L]
        x = self.wavelet_embedding(x_enc)
        B, M, wavelet_levels, L = x.shape
        x = rearrange(x, 'b m c l -> (b m) c l')

        freq_enhanced = self.freq_adaptive_patch(x.float())
        freq_enhanced = self.patch_relation(freq_enhanced)
        
        patch_mlp_in = freq_enhanced.permute(0, 1, 3, 2)
        patch_mlp_out = patch_mlp_in
        for module in self.patch_mixing:
            patch_mlp_out = module(patch_mlp_out)
    
        enhanced_embedding = freq_enhanced + patch_mlp_out.permute(0, 1, 3, 2)
    
        mlp_output = self.mlp_model(enhanced_embedding)
    
        pooled = mlp_output.mean(dim=2)
        features = rearrange(pooled, 'bm w d -> bm (w d)')
        features = rearrange(features, '(b m) f -> b m f', b=B, m=M)
        features = features.mean(dim=1)  # [B, wavelet_levels * d_model]

        if self.axis_grouped_mixer is not None:
            channel_features = mlp_output.reshape(
                B, M, wavelet_levels, mlp_output.shape[2], self.d_model
            )
            axis_features = self.axis_grouped_mixer(channel_features)
            features = torch.cat((features, axis_features), dim=-1)

        if self.classifier is None:
            return features
        
        logits = self.classifier(features)
        
        return logits

    def set_num_class(self, num_class):
        """设置类别数量并初始化分类器"""
        self.num_class = num_class
        device = next(self.parameters()).device
        self.classifier = self._build_classifier(num_class).to(device)

class WaveletEmbedding(nn.Module):
    def __init__(self, d_channel=16, swt=True, requires_grad=False, wv='db2', m=2,
                 kernel_size=None):
        super().__init__()

        self.swt = swt
        self.d_channel = d_channel
        self.m = m  # Number of decomposition levels of detailed coefficients

        if kernel_size is None:
            self.wavelet = pywt.Wavelet(wv)
            if self.swt:
                h0 = torch.tensor(self.wavelet.dec_lo[::-1], dtype=torch.float32)
                h1 = torch.tensor(self.wavelet.dec_hi[::-1], dtype=torch.float32)
            else:
                h0 = torch.tensor(self.wavelet.rec_lo[::-1], dtype=torch.float32)
                h1 = torch.tensor(self.wavelet.rec_hi[::-1], dtype=torch.float32)
            self.h0 = nn.Parameter(torch.tile(h0[None, None, :], [self.d_channel, 1, 1]), requires_grad=requires_grad)
            self.h1 = nn.Parameter(torch.tile(h1[None, None, :], [self.d_channel, 1, 1]), requires_grad=requires_grad)
            self.kernel_size = self.h0.shape[-1]
        else:
            self.kernel_size = kernel_size
            self.h0 = nn.Parameter(torch.Tensor(self.d_channel, 1, self.kernel_size), requires_grad=requires_grad)
            self.h1 = nn.Parameter(torch.Tensor(self.d_channel, 1, self.kernel_size), requires_grad=requires_grad)
            nn.init.xavier_uniform_(self.h0)
            nn.init.xavier_uniform_(self.h1)

            with torch.no_grad():
                self.h0.data = self.h0.data / torch.norm(self.h0.data, dim=-1, keepdim=True)
                self.h1.data = self.h1.data / torch.norm(self.h1.data, dim=-1, keepdim=True)

    def forward(self, x):
        if self.swt:
            coeffs = self.swt_decomposition(x, self.h0, self.h1, self.m, self.kernel_size)
        else:
            coeffs = self.swt_reconstruction(x, self.h0, self.h1, self.m, self.kernel_size)
        return coeffs

    def swt_decomposition(self, x, h0, h1, depth, kernel_size):
        approx_coeffs = x
        coeffs = []
        dilation = 1
        for _ in range(depth):
            padding = dilation * (kernel_size - 1)
            padding_r = (kernel_size * dilation) // 2
            pad = (padding - padding_r, padding_r)
            approx_coeffs_pad = F.pad(approx_coeffs, pad, "circular")
            detail_coeff = F.conv1d(approx_coeffs_pad, h1, dilation=dilation, groups=x.shape[1])
            approx_coeffs = F.conv1d(approx_coeffs_pad, h0, dilation=dilation, groups=x.shape[1])
            coeffs.append(detail_coeff)
            dilation *= 2
        coeffs.append(approx_coeffs)

        return torch.stack(list(reversed(coeffs)), -2)

    def swt_reconstruction(self, coeffs, g0, g1, m, kernel_size):
        dilation = 2 ** (m - 1)
        approx_coeff = coeffs[:,:,0,:]
        detail_coeffs = coeffs[:,:,1:,:]

        for i in range(m):
            detail_coeff = detail_coeffs[:,:,i,:]
            padding = dilation * (kernel_size - 1)
            padding_l = (dilation * kernel_size) // 2
            pad = (padding_l, padding - padding_l)
            approx_coeff_pad = F.pad(approx_coeff, pad, "circular")
            detail_coeff_pad = F.pad(detail_coeff, pad, "circular")

            y = F.conv1d(approx_coeff_pad, g0, groups=approx_coeff.shape[1], dilation=dilation) + \
                F.conv1d(detail_coeff_pad, g1, groups=detail_coeff.shape[1], dilation=dilation)
            approx_coeff = y / 2
            dilation //= 2

        return approx_coeff
    
class CrossAttention(nn.Module):
    def __init__(self, d_model, num_heads=8, dropout=0.1):
        super(CrossAttention, self).__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        self.head_dim = d_model // num_heads
        assert self.head_dim * num_heads == d_model
        
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
    
    def forward(self, query, key_value):
        batch_size = query.shape[0]
        
        q = self.query(query)  # [B, N, D]
        k = self.key(key_value)  # [B, M, D]
        v = self.value(key_value)  # [B, M, D]

        q = q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, N, D/H]
        k = k.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, M, D/H]
        v = v.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, M, D/H]

        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        attn_output = torch.matmul(attn_weights, v)
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)  # [B, N, D]
        attn_output = self.out_proj(attn_output)
        
        return attn_output

class FrequencyAdaptivePatchEmbedding(nn.Module):
    def __init__(self, seq_len, wavelet_levels, d_model, base_patch_size=16, stride=8,
                 num_heads=8, dropout=0.1, patch_configs=None,
                 cross_scale_mode='attention', granularity_mode='adaptive',
                 granularity_configs=None):
        super().__init__()
        self.seq_len = seq_len
        self.wavelet_levels = wavelet_levels
        self.d_model = d_model
        self.base_patch_size = base_patch_size
        self.stride = stride
        self.cross_scale_mode = cross_scale_mode
        self.granularity_mode = granularity_mode

        self.level_configs = (
            self._parse_patch_configs(patch_configs)
            if patch_configs is not None
            else self._design_patch_configs()
        )
        self.granularity_configs = self._build_granularity_configs(granularity_configs)

        self.patch_embeddings = nn.ModuleList()
        self.padding_layers = nn.ModuleList()
        self.patch_aligners = nn.ModuleList()
        self.granularity_fusions = nn.ModuleList()

        patch_counts = []
        for level_configs in self.granularity_configs:
            level_embeddings = nn.ModuleList()
            level_padding = nn.ModuleList()
            level_counts = []
            for config in level_configs:
                level_embeddings.append(nn.Linear(config['patch_size'], d_model))
                level_padding.append(nn.ReplicationPad1d((0, config['padding_size'])))
                level_counts.append(config['patch_num'])
            self.patch_embeddings.append(level_embeddings)
            self.padding_layers.append(level_padding)
            patch_counts.extend(level_counts)
            self.granularity_fusions.append(
                AdaptiveGranularityFusion(len(level_configs), d_model, dropout)
            )

        if granularity_mode == 'fixed':
            self.target_patch_num = min(patch_counts)
        else:
            self.target_patch_num = max(patch_counts)

        for level_configs in self.granularity_configs:
            level_aligners = nn.ModuleList()
            for config in level_configs:
                if config['patch_num'] != self.target_patch_num:
                    level_aligners.append(HybridAligner(d_model, self.target_patch_num))
                else:
                    level_aligners.append(nn.Identity())
            self.patch_aligners.append(level_aligners)

        if cross_scale_mode == 'attention':
            self.cross_attentions = nn.ModuleList([
                CrossAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
                for _ in range(wavelet_levels)
            ])
            self.level_mixer = None
        else:
            self.cross_attentions = nn.ModuleList()
            self.level_mixer = WaveletLevelMixer(wavelet_levels, dropout=dropout)

        self.dropout = nn.Dropout(dropout)
        self.wavelet_level_enc = nn.Parameter(torch.zeros(1, wavelet_levels, 1, d_model))
        nn.init.xavier_uniform_(self.wavelet_level_enc)

    def _make_patch_config(self, level, patch_size, stride):
        patch_size = max(2, min(int(patch_size), self.seq_len))
        stride = max(1, min(int(stride), patch_size))
        padding_size = max(0, patch_size - stride)
        effective_seq_len = self.seq_len + padding_size
        patch_num = (effective_seq_len - patch_size) // stride + 1
        return {
            'level': level,
            'patch_size': patch_size,
            'patch_num': patch_num,
            'stride': stride,
            'padding_size': padding_size,
        }

    def _parse_patch_configs(self, patch_configs_str):
        configs = []
        for level, config_pair in enumerate(patch_configs_str.split(';')):
            if level >= self.wavelet_levels:
                break
            patch_size, stride = map(int, config_pair.split(','))
            configs.append(self._make_patch_config(level, patch_size, stride))
        while len(configs) < self.wavelet_levels:
            level = len(configs)
            configs.append(self._make_patch_config(level, 8, 4))
        return configs

    def _design_patch_configs(self):
        base_configs = [(16, 8), (16, 8), (12, 6), (12, 6), (12, 6)]
        configs = []
        for level in range(self.wavelet_levels):
            patch_size, stride = base_configs[level] if level < len(base_configs) else (8, 4)
            configs.append(self._make_patch_config(level, patch_size, stride))
        return configs

    def _build_granularity_configs(self, granularity_configs):
        if self.granularity_mode == 'fixed':
            return [[config] for config in self.level_configs]

        if granularity_configs is not None:
            candidates = []
            for patch_size, stride in (
                tuple(map(int, item.split(',')))
                for item in granularity_configs.split(';')
            ):
                candidates.append(self._make_patch_config(0, patch_size, stride))
            if len(candidates) < 2:
                raise ValueError('adaptive granularity needs at least two candidates')
            return [
                [dict(candidate, level=level) for candidate in candidates]
                for level in range(self.wavelet_levels)
            ]

        configs = []
        for level, base in enumerate(self.level_configs):
            candidates = []
            seen = set()
            for multiplier in (0.5, 1.0, 2.0):
                patch_size = max(2, round(base['patch_size'] * multiplier))
                stride = max(1, round(base['stride'] * multiplier))
                config = self._make_patch_config(level, patch_size, stride)
                key = (config['patch_size'], config['stride'])
                if key not in seen:
                    candidates.append(config)
                    seen.add(key)
            configs.append(candidates)
        return configs

    def forward(self, x):
        # x: [B*M, wavelet_levels, seq_len]
        batch_size, wavelet_levels, _ = x.shape
        level_patches = []

        for level in range(wavelet_levels):
            level_data = x[:, level]
            granularity_patches = []
            for granularity, config in enumerate(self.granularity_configs[level]):
                padded_data = self.padding_layers[level][granularity](
                    level_data.unsqueeze(1)
                ).squeeze(1)
                patches = padded_data.unfold(
                    dimension=-1,
                    size=config['patch_size'],
                    step=config['stride'],
                )
                embedded = self.patch_embeddings[level][granularity](patches)
                embedded = embedded + self.wavelet_level_enc[:, level]
                embedded = self.patch_aligners[level][granularity](embedded)
                granularity_patches.append(embedded)

            fused_level = self.granularity_fusions[level](
                torch.stack(granularity_patches, dim=1)
            )
            level_patches.append(fused_level)

        if self.cross_scale_mode == 'attention':
            attended_patches = []
            for i in range(wavelet_levels):
                query = level_patches[i]
                neighbor_levels = []
                if i > 0:
                    neighbor_levels.append(level_patches[i - 1])
                if i + 1 < wavelet_levels:
                    neighbor_levels.append(level_patches[i + 1])
                if neighbor_levels:
                    key_value = torch.cat(neighbor_levels, dim=1)
                    attn_output = self.cross_attentions[i](query, key_value)
                    attended_patches.append(query + self.dropout(attn_output))
                else:
                    attended_patches.append(query)
        else:
            attended_patches = list(
                self.level_mixer(torch.stack(level_patches, dim=1)).unbind(dim=1)
            )

        return torch.stack(attended_patches, dim=1)

class HybridAligner(nn.Module):
    def __init__(self, d_model, target_num):
        super().__init__()
        self.target_num = target_num
        self.d_model = d_model
        
        self.feature_adjust = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, d_model)
        )
        
        self.residual_weight = nn.Parameter(torch.tensor(0.1))
        
        self.position_adjust = nn.Linear(d_model, d_model)
        
    def forward(self, patches):
        # patches: [B*M, patch_num, d_model]
        B_M, patch_num, d_model = patches.shape
        
        if patch_num == self.target_num:
            return patches
        
        patches_t = patches.transpose(1, 2)  # [B*M, d_model, patch_num]
        aligned_t = F.interpolate(
            patches_t, 
            size=self.target_num, 
            mode='linear', 
            align_corners=True
        )  # [B*M, d_model, target_num]
        aligned = aligned_t.transpose(1, 2)  # [B*M, target_num, d_model]
        
        adjusted = self.feature_adjust(aligned)
        
        position_adjusted = self.position_adjust(aligned)
         
        final_aligned = aligned + self.residual_weight * (adjusted + position_adjusted)
        
        return final_aligned

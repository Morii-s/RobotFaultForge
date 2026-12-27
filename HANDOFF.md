# FreqMixer × MetaIndux-TS 毕设 Handoff

> 目标：使用 `MetaIndux-TS` 生成工业机器人/工业设备故障时间序列，再用 `FreqMixer` 完成故障类别识别。
>
> 当前阶段：已完成跨尺度轻量化、局部 patch 关系建模和第三轮多粒度 patch 融合，真实训练和指标对比尚未完成。

## 1. 项目主线

- 数据生成：`MetaIndux-TS/`，基于 C-MAPSS/FD001 等工业退化数据，包含扩散模型、GAN 和条件生成流程。
- 故障分类：根目录 `FreqMixer`，当前输入约定为 `[batch, window, sensor]`。
- 关键连接：生成数据需要整理为带类别标签的窗口数据，再进入分类训练；不能直接复用当前 forecasting 数据加载器的未来值 `seq_y` 作为分类标签。

## 2. 第 001 次改动：降低跨尺度注意力开销

日期：2026-10-17

### 原问题

原始 `FreqMixer` 在两个位置都对每个小波尺度单独计算跨尺度注意力：

1. `FrequencyAdaptivePatchEmbedding`：每个尺度各执行一次注意力。
2. `WaveletCrossMLPModel`：每个尺度再次各执行一次注意力。

当小波层数为 `m + 1` 时，默认前向路径会执行约 `2 * (m + 1)` 组跨尺度注意力。对于生成数据分类，窗口数量通常较多，这会放大训练时间和显存占用。

### 改动

- 新增 `WaveletLevelMixer`，使用共享的线性尺度混合替代 token-to-token 注意力矩阵。
- 默认 `--cross_scale_mode linear`，两处跨尺度融合都走轻量路径。
- 保留 `--cross_scale_mode attention`，用于复现实验或做原始模型消融对照。
- 新增 `--num_heads` 参数；只有 `attention` 模式会使用它。
- 线性混合层以单位矩阵初始化，并通过小残差系数逐步学习跨尺度交换，降低初始化扰动。

### 涉及文件

- `models/FreqMixer.py`
- `run.py`
- `HANDOFF.md`

### 预期收益

- 不再构造跨 patch 的 `[query_patch, key_patch]` 注意力分数矩阵。
- 跨尺度计算从依赖 patch 数量的注意力计算，降为对小波层维度的线性混合。
- 保留原始注意力路径，便于毕业论文做 `linear` vs `attention` 对比。

### 当前验证

- 已完成 Python 静态编译检查。
- 已使用 `tsf` 环境中的 `torch 2.8.0` 完成真实前向；当前仍未接入故障分类数据集，因此没有准确率、Macro-F1 和 Recall 结果。
- 需要在真实数据上补做参数量、训练时间、单 batch 推理时间、峰值显存、Accuracy、Macro-F1、每类 Recall 对比。

## 3. 第 002 次改动：补回轻量 patch 关系建模

日期：2026-10-17

### 原问题

第一轮将两处跨尺度注意力替换为线性小波融合后，模型仍有 `patch_mixing`，但它只是固定参数的全局 patch 线性变换，不能根据当前样本显式建模相邻 patch 的局部时序关系。对于工业故障中的冲击、突变和局部退化片段，这种关系不能完全省略。

### 改动

- 新增 `LocalPatchMixer`，使用 depthwise `Conv1d` 沿 patch 维度建模局部邻域。
- 使用 `kernel_size=3` 默认观察相邻 patch，计算复杂度为线性级别 `O(B*W*D*N*k)`。
- 使用 `LayerNorm + depthwise Conv1d + pointwise Conv1d + GELU`，并通过小残差权重接回原特征。
- 在 forecasting 和 classification 两条路径中，都将局部 patch mixer 放在 `FrequencyAdaptivePatchEmbedding` 之后、原有 `patch_mixing` 之前。
- 新增 `--patch_relation_mode {local_conv,none}` 和 `--patch_kernel_size`，方便做消融实验。
- 默认开启 `local_conv`；设置 `--patch_relation_mode none` 可关闭该模块。

### 结构变化

```text
SWT
→ 多尺度 patch embedding
→ 线性跨小波尺度融合
→ 局部 patch mixer
→ 全局 patch MLP mixing
→ channel/scale mixing
→ 分类头或预测头
```

### 涉及文件

- `models/FreqMixer.py`
- `run.py`
- `HANDOFF.md`

### 当前验证

- 已使用 `tsf` 环境完成 `adaptive/fixed`、`linear/attention`、forecasting/classification 组合的真实前向验证。
- `seq_len=48,m=2` 和 `seq_len=96,m=5` 的 classification shape 验证通过。
- 自定义候选粒度 `4,2;8,4;16,8` 的 classification 前向和交叉熵反向传播通过，梯度正常回传。
- CPU 微基准（batch=16、seq_len=48、m=2、d_model=16）显示：`fixed+linear` 约 1.99 ms/batch，`adaptive+linear` 约 3.23 ms/batch，`adaptive+attention` 约 6.35 ms/batch；这是小规模参考，不代表最终训练速度。
- MPS 单样本前向可用，但批量 benchmark 触发了底层 Metal buffer 断言，MPS 结果暂不作为性能结论。

### 风险与回滚

- 局部卷积只建模邻近 patch，不能替代全局动态注意力；论文中应与 `patch_relation_mode=none` 和原始 `cross_scale_mode=attention` 做消融。
- 回滚方式：运行时设置 `--patch_relation_mode none`；代码层面删除 `LocalPatchMixer` 及其调用即可。

## 4. 第 003 次改动：多粒度 patch 与自适应跨粒度融合

日期：2026-10-17

### 动机

原来的 `patch_configs` 为每个小波层级预先指定一个 patch 大小和 stride。工业故障中的瞬态冲击、周期结构和慢性退化具有不同时间长度，单一固定粒度可能在故障边界处截断关键模式，也无法让粗粒度和细粒度 patch 互相学习。

### 改动

- 每个小波层级默认生成三种候选粒度：基础粒度的 `0.5x`、`1x` 和 `2x`，分别覆盖局部、中等和较长时间感受野。
- 每个候选粒度独立做 patch embedding，并通过 `HybridAligner` 对齐到统一的 patch 数量。
- 新增 `AdaptiveGranularityFusion`：先在粒度维度做线性混合，再根据当前样本的粒度摘要生成 softmax 门控权重，自适应融合不同粒度。
- 默认使用最大候选 patch 数作为对齐目标，尽量保留细粒度分支的局部信息；`fixed` 模式保留原始单粒度基线行为。
- 新增 `--granularity_mode {adaptive,fixed}` 和 `--granularity_configs`。
- 当前结构同时建模：小波尺度关系、跨粒度关系、局部 patch 邻域关系和全局 patch MLP 关系。

### 结构变化

```text
SWT
→ 每个小波尺度的多粒度 patch 分支
→ 跨粒度线性混合与样本自适应门控
→ 线性跨小波尺度融合
→ 局部 patch mixer
→ 全局 patch MLP mixing
→ channel/scale mixing
→ 分类头或预测头
```

### 参数与使用

- 默认：`--granularity_mode adaptive`。
- 固定基线：`--granularity_mode fixed`。
- 手动指定候选粒度：`--granularity_configs "8,4;16,8;24,12"`。
- 候选粒度是固定的离散支路，但支路特征和样本级融合权重是可学习的；这比直接学习离散 `patch_size` 更稳定。

### 风险与验证重点

- 多粒度分支会增加 patch embedding 和对齐层的参数量，实际收益需要用速度、显存和分类指标共同评估。
- 使用 `max` 对齐目标会保留更多细粒度 patch，但也会增加后续 MLP 的计算量；如果窗口较长，需要比较 `max` 与压缩对齐策略。
- 当前已完成 Python AST/编译检查；需要用 `tsf` 环境验证 `seq_len=48/96`、`m=2/5`、`fixed/adaptive` 以及 forecasting/classification 两条路径。

## 5. 后续改动记录模板

每次修改都追加一节，不覆盖历史记录：

```text
## 第 NNN 次改动：标题
日期：YYYY-MM-DD

### 动机
### 改动
### 涉及文件
### 实验设置
### 结果
### 风险与回滚方式
```

## 6. 下一步建议

1. 为 `MetaIndux-TS` 输出统一的 `X.npy` / `y.npy` 或 CSV 窗口格式。
2. 新增真正的分类数据集类和监督训练循环，避免当前分类入口只导出 embedding/logits。
3. 先用 `seq_len=48`、`m=2`、`d_model=16/32` 做小规模 smoke test。
4. 对同一份生成数据比较 `granularity_mode=fixed/adaptive`。
5. 再比较 `patch_relation_mode=none/local_conv` 和 `cross_scale_mode=linear/attention`。
6. 训练稳定后再考虑学习 patch offset、稀疏门控或减少候选粒度数量。

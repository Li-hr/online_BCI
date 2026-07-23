# online_BCI

面向 **三分类运动想象（MI）** 的轻量解码工具包：模拟数据快速验证 + 真实 EEG 可改预处理模板 + EEGNet 风格编码器。

三类标签约定：

| 标签 | 含义 |
|------|------|
| `0` | left_hand（左手想象） |
| `1` | right_hand（右手想象） |
| `2` | feet（足部想象 / idle） |

统一数据格式（训练入口只认这个）：

```text
X: float32, shape (n_trials, n_channels, n_samples)
y: int64,   shape (n_trials,)
```

---

## 1. 环境

```bash
git clone https://github.com/Li-hr/online_BCI.git
cd online_BCI
pip install -r requirements.txt
```

依赖：`torch` / `numpy` / `scipy` / `scikit-learn`；读 EDF/BDF 需要 `mne`。

---

## 2. 三分类 MI：快速上手

### 2.1 先跑模拟实验（验证流水线）

```bash
python run_3class_sim.py --epochs 25 --n-trials 1200 --seed 42
```

常用参数：

| 参数 | 默认 | 说明 |
|------|------|------|
| `--n-trials` | 1200 | trial 数 |
| `--channels` | 8 | 通道数（需与网络 `channels` 一致） |
| `--fs` | 256 | 采样率 |
| `--duration` | 2.0 | 单 trial 时长（秒） |
| `--epochs` | 25 | 训练轮数 |
| `--batch-size` | 64 | batch |
| `--lr` | 1e-3 | Adam 学习率 |

模拟三类线索见 `bci/data.py` 中 `generate_eeg(..., n_classes=3)`。

### 2.2 换成真实数据训练

```python
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from bci.real_eeg import RealEEGConfig, load_real_eeg, save_processed_npz
from bci.data import EEGLabeledDataset
from bci.models import EEGEncoder, EEGClassifier

cfg = RealEEGConfig(
    data_path="data/raw/subject_01.edf",   # 或 .npz / .mat / 目录
    channel_names=["C3", "Cz", "C4", "FC3", "FC4", "CP3", "CP4", "Pz"],
    label_map={769: 0, 770: 1, 771: 2},    # 改成你的事件码
    tmin=0.5,
    tmax=2.5,
    bandpass=(8.0, 30.0),
    target_fs=256,
)
X, y, meta = load_real_eeg(cfg)
save_processed_npz("data/processed/subj01.npz", X, y, meta["fs"], meta["channel_names"])

# 之后可直接套用 run_3class_sim.py 里的训练循环：
# EEGLabeledDataset → EEGEncoder(channels=X.shape[1]) → EEGClassifier(..., n_classes=3, freeze_encoder=False)
```

命令行预处理：

```bash
python -m bci.real_eeg --data data/raw/subj.npz --out data/processed/eeg.npz --fs 256
```

---

## 3. 预处理：可以改哪里

主文件：[`bci/real_eeg.py`](bci/real_eeg.py)

**改动优先级：**

1. 只改 `RealEEGConfig`（大多数情况够用）
2. 事件格式特殊 → 重写 `parse_events()`
3. 文件格式特殊 → 在底部 `_LOADERS` 注册新 loader

### 3.1 `RealEEGConfig` 推荐修改项

| 字段 | 默认 | 三分类 MI 建议 |
|------|------|----------------|
| `data_path` / `file_glob` | `data/raw/...` | 指向你的 EDF/NPZ/MAT 或目录 |
| `channel_names` | C3/Cz/C4/... 8 通道 | 与设备一致；空列表=用全部通道 |
| `target_fs` | `256` | 与网络训练采样率对齐；`None`=不重采样 |
| `bandpass` | `(8, 30)` | MI 常用 μ/β；想保留更宽频可改 `(4, 40)`；`None`=关闭 |
| `notch_freq` | `50` | 国内电网 50 Hz；北美改 `60`；`None`=关闭 |
| `tmin` / `tmax` | `0.5` / `2.5` | 相对 cue 的有效窗；常见 `0.5~3.5` 或 `0~4` |
| `baseline` | `(-0.2, 0.0)` | 相对 cue 的基线；`None`=不做基线校正 |
| `label_map` | left/right/feet | **必改**：原始事件码 → `{0,1,2}` |
| `reject_peak_to_peak` | `200` | 按 μV 峰峰值拒伪迹；太严会丢 trial；`None`=不拒 |
| `normalize` | `"trial"` | `"trial"` 稳健；跨被试可试 `"channel"`；已外部标准化用 `"none"` |
| `npz_*_key` / `mat_*_key` | `X/y/fs` | 已切好的数组键名不对时改这里 |
| `edf_event_descriptions` | `[]` | 非空时只保留列出的 annotation 描述 |

### 3.2 需要动代码的钩子

| 函数 | 何时改 |
|------|--------|
| `parse_events(raw, cfg)` | 事件在 stim 通道 / 单独 marker 文件，而不是 EDF annotations |
| `map_label(...)` | 标签规则更复杂（多码合并、按 run 映射等） |
| `load_session` / `_LOADERS` | 新格式如 `.gdf`、自定义二进制 |
| `filter_continuous` | 要换滤波器类型（如 FIR）或加 CAR/拉普拉斯 |

### 3.3 输出检查清单

加载后请确认：

- `X.shape[1]` = 选用通道数  
- `X.shape[2] ≈ (tmax - tmin) * fs`  
- `y` 只含 `{0,1,2}`，三类尽量均衡  
- `meta["class_counts"]`、`meta["per_file"][*]["n_rejected"]` 合理  

---

## 4. 网络结构与修改建议

主文件：[`bci/models.py`](bci/models.py)

```text
输入 (B, C, T)
  → EEGEncoder.temporal   Conv1d + BN + ELU + Dropout
  → EEGEncoder.spatial    分组 Conv1d + BN + ELU + Dropout + GAP
  → 向量 (B, embed_dim)
  → EEGClassifier.fc      Linear → (B, n_classes)
```

另有 `ProjectionHead`，供后续对比学习预训练使用（当前三分类脚本是端到端监督）。

### 4.1 改网络时优先动这些参数

| 位置 | 参数 | 默认 | 建议 |
|------|------|------|------|
| `EEGEncoder(channels=...)` | 输入通道 | `8` | **必须等于** `X.shape[1]` |
| `EEGEncoder(embed_dim=...)` | 嵌入维 | `64` | 通道少/数据少：`32~64`；通道多/数据多：`64~128` |
| `EEGEncoder(temporal_filters=...)` | 时域滤波数 | `32` | 轻量 `16~32`；过拟合先减这个 |
| `temporal` 的 `kernel_size` | 时域核 | `25` | ≈ `0.1 * fs`（256 Hz → 25）；fs 变了请同步改 |
| `spatial` 的 `kernel_size` | 空间/短时时域核 | `8` | 可试 `5~16`；过大易过拟合 |
| `spatial` 的 `groups` | 分组卷积 | `min(8, temporal_filters)` | 改 `temporal_filters` 时注意能整除 |
| Dropout | 两处 | `0.25` | 真实数据小样本可提到 `0.4~0.5` |
| `EEGClassifier(n_classes=...)` | 类别数 | — | 三分类固定 **`3`** |
| `freeze_encoder` | 是否冻编码器 | — | 纯监督请设 **`False`**；对比学习后再线性探测可先 `True` |

### 4.2 推荐起步配置（真实 8 通道 MI）

```python
encoder = EEGEncoder(channels=8, embed_dim=64, temporal_filters=32)
model = EEGClassifier(encoder, n_classes=3, freeze_encoder=False)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
```

训练侧建议：

| 项 | 建议 |
|----|------|
| batch size | `32~64`（trial 少时用 `16~32`） |
| lr | `1e-3` 起步；不稳可 `5e-4` |
| weight decay | `1e-4` |
| epochs | 模拟 `20~30`；真实数据看 val，常 `50~100` + early stop |
| 划分 | 至少按 trial 分层；跨会话/跨天请做 session-wise 划分 |
| 增强 | `EEGLabeledDataset(..., augment=True)` 训练开、验证关（见 `bci/augment.py`） |

### 4.3 常见改法对照

| 目标 | 怎么改 |
|------|--------|
| 通道数变成 22/64 | `EEGEncoder(channels=N)`，预处理 `channel_names` 同步 |
| 采样率改成 128/250 | 预处理 `target_fs`；`kernel_size≈0.1*fs` |
| 过拟合（train≫val） | 增大 Dropout、减小 `embed_dim`/`temporal_filters`、加强增广、加 weight decay |
| 欠拟合（train/val 都低） | 略增 `embed_dim`、放宽 `bandpass`、检查 `tmin/tmax` 与标签是否错位 |
| 左右手易混、足部很好分 | 正常现象（左右同频、靠空间区分）；可加强运动区通道选择或空间滤波 |
| 换更大网络 | 保留 `(B,C,T)→logits` 接口即可替换 `EEGEncoder`；分类头仍用 `n_classes=3` |

---

## 5. 目录结构

```text
online_BCI/
├── bci/
│   ├── data.py        # 模拟 EEG + Dataset
│   ├── real_eeg.py    # 真实数据预处理（主要改 Config）
│   ├── models.py      # Encoder / Classifier（改网络看这里）
│   ├── augment.py     # 训练增广
│   └── __init__.py
├── run_3class_sim.py  # 三分类模拟训练脚本
├── requirements.txt
└── README.md
```

原始/处理后的 EEG 默认在本地 `data/`（已 gitignore，不上传）。

---

## 6. 给协作者的最短路径

1. `pip install -r requirements.txt`  
2. `python run_3class_sim.py` 确认环境 OK  
3. 打开 `bci/real_eeg.py`，改 `RealEEGConfig` 的路径、`label_map`、通道、时间窗  
4. `load_real_eeg` 得到 `X, y`，确认三类标签为 `0/1/2`  
5. 用 `EEGEncoder(channels=X.shape[1])` + `EEGClassifier(..., n_classes=3, freeze_encoder=False)` 训练  
6. 需要改网络时，优先动第 4 节表格里的参数，而不是先大改结构  

问题反馈或 PR 欢迎提到本仓库：[https://github.com/Li-hr/online_BCI](https://github.com/Li-hr/online_BCI)

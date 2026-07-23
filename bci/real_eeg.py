"""
真实 EEG 数据加载与预处理（可修改模板）。

目标输出（与模拟数据一致，可直接喂给 EEGLabeledDataset / 训练脚本）：
    X: float32, shape (n_trials, n_channels, n_samples)
    y: int64,   shape (n_trials,)

────────────────────────────────────────────────────────
其他人怎么改（按优先级）：
  1. 改 RealEEGConfig 里的路径、通道、滤波、时间窗、标签映射
  2. 若事件/标签格式特殊：重写 parse_events() 或 load_session()
  3. 若文件格式特殊：在 loaders 字典里注册新 loader
────────────────────────────────────────────────────────

支持格式（开箱可用）：
  - .npz / .npy   : 已切好的 trial，键名见 Config
  - .mat           : scipy.io.loadmat，键名见 Config
  - .edf / .bdf    : 需安装 mne（pip install mne）

用法示例：
    from bci.real_eeg import RealEEGConfig, load_real_eeg

    cfg = RealEEGConfig(
        data_path="data/subj01.npz",
        channel_names=["C3", "Cz", "C4", "FC3", "FC4", "CP3", "CP4", "Pz"],
        label_map={"left": 0, "right": 1, "feet": 2},
    )
    X, y, meta = load_real_eeg(cfg)
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import signal
from scipy.io import loadmat


# =============================================================================
# 1) 配置区 —— 多数情况下只改这里即可
# =============================================================================


@dataclass
class RealEEGConfig:
    """真实 EEG 预处理配置。字段旁注释说明用途。"""

    # --- 路径 ---
    data_path: str = "data/raw/subject_01.edf"
    # 若为目录，会按 file_glob 批量加载后拼接
    file_glob: str = "*.edf"

    # --- 采样与通道 ---
    # None 表示沿用文件内采样率；设整数则重采样到该 Hz
    target_fs: int | None = 256
    # 只用这些通道；空列表 = 全部通道（顺序保持文件原顺序）
    channel_names: list[str] = field(
        default_factory=lambda: [
            "C3",
            "Cz",
            "C4",
            "FC3",
            "FC4",
            "CP3",
            "CP4",
            "Pz",
        ]
    )

    # --- 滤波 (Hz)；设为 None 可关闭对应滤波 ---
    bandpass: tuple[float, float] | None = (8.0, 30.0)  # MI 常用 mu/beta
    notch_freq: float | None = 50.0  
    filter_order: int = 4

    # --- 切 epoch（相对事件起点，单位：秒）---
    # 例：刺激后 0.5~2.5 s → tmin=0.5, tmax=2.5
    tmin: float = 0.5
    tmax: float = 2.5
    # 基线校正区间（相对事件）；None = 不做基线校正
    baseline: tuple[float, float] | None = (-0.2, 0.0)

    # --- 标签 ---
    # 原始事件码 / 字符串 → 训练用整数标签
    # 请按自己数据改；未出现在 map 里的 trial 会被丢掉
    label_map: dict[Any, int] = field(
        default_factory=lambda: {
            # 常见 MI 事件码示例（BCI Competition 风格），请改成你的
            0: 0,  # left
            1: 1,  # right
            2: 2,  # feet
            "left": 0,
            "right": 1,
            "feet": 2,
            "Left": 0,
            "Right": 1,
            "Feet": 2,
        }
    )

    # --- 伪迹拒绝（按 trial 峰峰值，单位与原始数据一致，常见 μV）---
    reject_peak_to_peak: float | None = 200.0  # None = 不拒绝
    # 通道级：若某通道在该 trial 超阈，是否整 trial 丢掉（True）还是仅记警告
    drop_trial_on_reject: bool = True

    # --- 归一化 ---
    # "trial": 每个 trial 各通道 z-score；"channel": 用训练集统计（此处对全部数据估计）；
    # "none": 不归一化
    normalize: str = "trial"

    # --- NPZ / MAT 键名（已切好的数据）---
    npz_x_key: str = "X"  # (n_trials, n_ch, n_times) 或 (n_trials, n_times, n_ch)
    npz_y_key: str = "y"
    npz_fs_key: str = "fs"
    mat_x_key: str = "X"
    mat_y_key: str = "y"
    mat_fs_key: str = "fs"

    # --- EDF 事件 ---
    # annotations.description 匹配这些字符串才保留；空 = 保留所有非空 annotation
    edf_event_descriptions: list[str] = field(default_factory=list)

    # --- 杂项 ---
    dtype: str = "float32"
    verbose: bool = True


# =============================================================================
# 2) 公开入口
# =============================================================================


def load_real_eeg(
    cfg: RealEEGConfig | None = None,
    **overrides: Any,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    加载并预处理真实 EEG。

    Returns:
        X: (n_trials, n_channels, n_samples) float32
        y: (n_trials,) int64
        meta: 采样率、通道名、保留/拒绝数量等
    """
    cfg = cfg or RealEEGConfig()
    if overrides:
        cfg = replace(cfg, **overrides)

    path = Path(cfg.data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"数据路径不存在: {path.resolve()}\n"
            "请修改 RealEEGConfig.data_path，或传入 load_real_eeg(data_path=...)."
        )

    files = _collect_files(path, cfg.file_glob)
    if not files:
        raise FileNotFoundError(f"在 {path} 下没有匹配 {cfg.file_glob!r} 的文件")

    Xs, ys, metas = [], [], []
    for fp in files:
        X_i, y_i, meta_i = load_session(fp, cfg)
        if len(y_i) == 0:
            _log(cfg, f"[跳过] {fp.name}: 无有效 trial")
            continue
        Xs.append(X_i)
        ys.append(y_i)
        metas.append(meta_i)
        _log(cfg, f"[加载] {fp.name}: trials={len(y_i)}, shape={X_i.shape}")

    if not Xs:
        raise RuntimeError("所有文件都没有有效 trial，请检查 label_map / 事件 / 拒绝阈值")

    X = np.concatenate(Xs, axis=0).astype(cfg.dtype, copy=False)
    y = np.concatenate(ys, axis=0).astype(np.int64, copy=False)
    X, y = _apply_normalize(X, y, cfg)

    meta = {
        "n_trials": int(len(y)),
        "n_channels": int(X.shape[1]),
        "n_samples": int(X.shape[2]),
        "fs": metas[0].get("fs"),
        "channel_names": metas[0].get("channel_names"),
        "files": [str(p) for p in files],
        "per_file": metas,
        "class_counts": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "config": cfg,
    }
    _log(
        cfg,
        f"[完成] X={X.shape}, y={y.shape}, fs={meta['fs']}, "
        f"classes={meta['class_counts']}",
    )
    return X, y, meta


def save_processed_npz(
    out_path: str | Path,
    X: np.ndarray,
    y: np.ndarray,
    fs: float | int,
    channel_names: list[str] | None = None,
) -> Path:
    """把处理好的数据存成 NPZ，方便下次直接读、也方便分享。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"X": X.astype(np.float32), "y": y.astype(np.int64), "fs": fs}
    if channel_names is not None:
        payload["channel_names"] = np.asarray(channel_names)
    np.savez_compressed(out_path, **payload)
    return out_path


# =============================================================================
# 3) 单文件加载 —— 格式特殊时优先改这里
# =============================================================================


def load_session(
    path: Path,
    cfg: RealEEGConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    加载单个会话文件 → (X, y, meta)。

    已切 epoch 的 NPZ/MAT：直接读 X/y。
    连续记录 EDF/BDF：滤波 → 按事件切 epoch → 标签映射 → 伪迹拒绝。
    """
    path = Path(path)
    suffix = path.suffix.lower()
    loader = _LOADERS.get(suffix)
    if loader is None:
        raise ValueError(
            f"不支持的格式: {suffix}。可选: {sorted(_LOADERS)}。"
            "或在本文件底部 _LOADERS 中注册自定义 loader。"
        )
    return loader(path, cfg)


def load_npz_session(
    path: Path, cfg: RealEEGConfig
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """读取已切好的 NPZ。需要改键名时改 Config.npz_*_key。"""
    data = np.load(path, allow_pickle=True)
    X = np.asarray(data[cfg.npz_x_key])
    y = np.asarray(data[cfg.npz_y_key]).reshape(-1)
    fs = float(data[cfg.npz_fs_key]) if cfg.npz_fs_key in data else (cfg.target_fs or 256)
    ch_names = (
        [str(c) for c in data["channel_names"].tolist()]
        if "channel_names" in data
        else list(cfg.channel_names)
    )
    return _finalize_epoched(X, y, fs, ch_names, cfg)


def load_mat_session(
    path: Path, cfg: RealEEGConfig
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """读取 MATLAB .mat（v7）。v7.3 请先转存，或自行改用 h5py。"""
    data = loadmat(path, squeeze_me=True, struct_as_record=False)
    X = np.asarray(data[cfg.mat_x_key])
    y = np.asarray(data[cfg.mat_y_key]).reshape(-1)
    fs = float(data[cfg.mat_fs_key]) if cfg.mat_fs_key in data else (cfg.target_fs or 256)
    return _finalize_epoched(X, y, fs, list(cfg.channel_names), cfg)


def load_edf_session(
    path: Path, cfg: RealEEGConfig
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    用 MNE 读 EDF/BDF，按 annotations 切 trial。

    若你的事件在刺激通道 / 单独 marker 文件里：
      请改 parse_events()，不要硬改本函数主体。
    """
    try:
        import mne
    except ImportError as e:
        raise ImportError("读取 EDF/BDF 需要 mne：pip install mne") from e

    raw = mne.io.read_raw_edf(str(path), preload=True, verbose="ERROR")
    raw = _pick_channels(raw, cfg)
    fs = float(raw.info["sfreq"])

    # 滤波在连续数据上做更稳
    raw_data = raw.get_data()  # (n_ch, n_times), 通常是 V
    # 许多数据集是 V；若你的是 μV，可在此乘 1e6 或去掉缩放
    raw_data = raw_data * 1e6  # V → μV
    raw_data = filter_continuous(raw_data, fs, cfg)

    events, event_labels = parse_events(raw, cfg)
    if len(events) == 0:
        return (
            np.zeros((0, len(raw.ch_names), 0), dtype=cfg.dtype),
            np.zeros((0,), dtype=np.int64),
            {"fs": fs, "channel_names": list(raw.ch_names), "n_rejected": 0},
        )

    X_list, y_list, n_rej = [], [], 0
    for sample_idx, raw_label in zip(events, event_labels):
        mapped = map_label(raw_label, cfg.label_map)
        if mapped is None:
            continue
        trial = cut_epoch(raw_data, sample_idx, fs, cfg)
        if trial is None:
            n_rej += 1
            continue
        if cfg.baseline is not None:
            trial = apply_baseline(trial, fs, cfg)
        if should_reject_trial(trial, cfg):
            n_rej += 1
            if cfg.drop_trial_on_reject:
                continue
        X_list.append(trial)
        y_list.append(mapped)

    if not X_list:
        X = np.zeros((0, raw_data.shape[0], 0), dtype=cfg.dtype)
        y = np.zeros((0,), dtype=np.int64)
    else:
        X = np.stack(X_list, axis=0).astype(cfg.dtype, copy=False)
        y = np.asarray(y_list, dtype=np.int64)

    if cfg.target_fs is not None and abs(cfg.target_fs - fs) > 1e-6:
        X, fs = resample_trials(X, fs, cfg.target_fs)

    meta = {
        "fs": float(fs),
        "channel_names": list(raw.ch_names),
        "n_rejected": n_rej,
        "n_events_raw": len(events),
    }
    return X, y, meta


# =============================================================================
# 4) 事件解析 —— 事件格式不同时，主要改这个函数
# =============================================================================


def parse_events(raw: Any, cfg: RealEEGConfig) -> tuple[np.ndarray, list[Any]]:
    """
    从 MNE Raw 提取事件。

    Returns:
        event_samples: (n_events,) 事件所在采样点
        event_labels:  长度相同的原始标签（码或字符串）

    自定义示例（刺激通道阈值）：
        stim = raw.copy().pick_types(stim=True)
        events = mne.find_events(stim, stim_channel=stim.ch_names[0])
        return events[:, 0], events[:, 2].tolist()
    """
    import mne

    annot = raw.annotations
    if annot is None or len(annot) == 0:
        # 回退：尝试 stim 通道
        try:
            events = mne.find_events(raw, shortest_event=1, verbose="ERROR")
            return events[:, 0].astype(int), events[:, 2].tolist()
        except Exception:
            return np.zeros((0,), dtype=int), []

    samples, labels = [], []
    sfreq = float(raw.info["sfreq"])
    for onset, desc in zip(annot.onset, annot.description):
        desc_str = str(desc).strip()
        if cfg.edf_event_descriptions and desc_str not in cfg.edf_event_descriptions:
            continue
        if not desc_str:
            continue
        samples.append(int(round(onset * sfreq)))
        # 能转 int 就转（兼容数字码 annotation）
        try:
            labels.append(int(desc_str))
        except ValueError:
            labels.append(desc_str)

    return np.asarray(samples, dtype=int), labels


def map_label(raw_label: Any, label_map: dict[Any, int]) -> int | None:
    """原始标签 → 训练标签；无法映射则返回 None（丢弃该 trial）。"""
    if raw_label in label_map:
        return int(label_map[raw_label])
    # 容错：字符串数字
    if isinstance(raw_label, str):
        try:
            key = int(raw_label)
            if key in label_map:
                return int(label_map[key])
        except ValueError:
            pass
        low = raw_label.lower()
        if low in label_map:
            return int(label_map[low])
    return None


# =============================================================================
# 5) 信号处理原语 —— 一般只调参数，不必改逻辑
# =============================================================================


def filter_continuous(data: np.ndarray, fs: float, cfg: RealEEGConfig) -> np.ndarray:
    """data: (n_channels, n_times)"""
    out = data.astype(np.float64, copy=True)
    if cfg.notch_freq is not None and cfg.notch_freq > 0:
        b, a = signal.iirnotch(cfg.notch_freq, Q=30.0, fs=fs)
        out = signal.filtfilt(b, a, out, axis=-1)
    if cfg.bandpass is not None:
        low, high = cfg.bandpass
        sos = signal.butter(
            cfg.filter_order, [low, high], btype="bandpass", fs=fs, output="sos"
        )
        out = signal.sosfiltfilt(sos, out, axis=-1)
    return out


def cut_epoch(
    data: np.ndarray,
    event_sample: int,
    fs: float,
    cfg: RealEEGConfig,
) -> np.ndarray | None:
    """从连续数据切一段 (n_channels, n_samples)；越界返回 None。"""
    start = int(round(event_sample + cfg.tmin * fs))
    stop = int(round(event_sample + cfg.tmax * fs))
    if start < 0 or stop > data.shape[1] or stop <= start:
        return None
    return data[:, start:stop].copy()


def apply_baseline(trial: np.ndarray, fs: float, cfg: RealEEGConfig) -> np.ndarray:
    """trial: (n_ch, n_times)，相对事件的 baseline 区间。"""
    assert cfg.baseline is not None
    b0, b1 = cfg.baseline
    # trial 的时间轴从 tmin 开始
    i0 = int(round((b0 - cfg.tmin) * fs))
    i1 = int(round((b1 - cfg.tmin) * fs))
    i0 = max(0, i0)
    i1 = min(trial.shape[1], max(i0 + 1, i1))
    base = trial[:, i0:i1].mean(axis=1, keepdims=True)
    return trial - base


def should_reject_trial(trial: np.ndarray, cfg: RealEEGConfig) -> bool:
    if cfg.reject_peak_to_peak is None:
        return False
    ptp = np.ptp(trial, axis=1)  # per-channel
    return bool(np.any(ptp > cfg.reject_peak_to_peak))


def resample_trials(
    X: np.ndarray, src_fs: float, dst_fs: float
) -> tuple[np.ndarray, float]:
    """X: (n_trials, n_ch, n_times)"""
    if abs(src_fs - dst_fs) < 1e-6:
        return X, float(src_fs)
    n_dst = int(round(X.shape[-1] * dst_fs / src_fs))
    X_rs = signal.resample(X, n_dst, axis=-1)
    return X_rs.astype(X.dtype, copy=False), float(dst_fs)


def ensure_nct(X: np.ndarray) -> np.ndarray:
    """
    统一成 (n_trials, n_channels, n_times)。

    若传入 (n_trials, n_times, n_channels)，在 n_times > n_channels 时自动转置。
    """
    if X.ndim != 3:
        raise ValueError(f"X 必须是 3 维，当前 shape={X.shape}")
    # 启发式：中间维更像时间（通常远大于通道数）
    if X.shape[1] > X.shape[2] and X.shape[1] >= 32:
        X = np.transpose(X, (0, 2, 1))
    return X


# =============================================================================
# 6) 内部工具
# =============================================================================


def _finalize_epoched(
    X: np.ndarray,
    y: np.ndarray,
    fs: float,
    ch_names: list[str],
    cfg: RealEEGConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """处理已经是 trial 形式的数组（NPZ/MAT）。"""
    X = ensure_nct(np.asarray(X, dtype=np.float64))
    y_raw = np.asarray(y).reshape(-1)
    if len(X) != len(y_raw):
        raise ValueError(f"X/y 长度不一致: {len(X)} vs {len(y_raw)}")

    # 通道选择（按名；若无名则按 Config 通道数截取）
    if cfg.channel_names and ch_names:
        idx = _channel_indices(ch_names, cfg.channel_names)
        if idx:
            X = X[:, idx, :]
            ch_names = [ch_names[i] for i in idx]

    # 可选：对已切好的数据再滤波（按 trial）
    if cfg.bandpass is not None or cfg.notch_freq is not None:
        X = np.stack([filter_continuous(X[i], fs, cfg) for i in range(len(X))], axis=0)

    if cfg.target_fs is not None and abs(cfg.target_fs - fs) > 1e-6:
        X, fs = resample_trials(X, fs, cfg.target_fs)

    # 标签映射 + 伪迹
    keep_X, keep_y, n_rej = [], [], 0
    for i in range(len(X)):
        mapped = map_label(y_raw[i].item() if hasattr(y_raw[i], "item") else y_raw[i], cfg.label_map)
        if mapped is None:
            continue
        trial = X[i]
        if should_reject_trial(trial, cfg):
            n_rej += 1
            if cfg.drop_trial_on_reject:
                continue
        keep_X.append(trial)
        keep_y.append(mapped)

    if not keep_X:
        X_out = np.zeros((0, X.shape[1], X.shape[2]), dtype=cfg.dtype)
        y_out = np.zeros((0,), dtype=np.int64)
    else:
        X_out = np.stack(keep_X, axis=0).astype(cfg.dtype, copy=False)
        y_out = np.asarray(keep_y, dtype=np.int64)

    meta = {
        "fs": float(fs),
        "channel_names": ch_names,
        "n_rejected": n_rej,
    }
    return X_out, y_out, meta


def _apply_normalize(
    X: np.ndarray, y: np.ndarray, cfg: RealEEGConfig
) -> tuple[np.ndarray, np.ndarray]:
    mode = (cfg.normalize or "none").lower()
    if mode == "none":
        return X, y
    if mode == "trial":
        # 每 trial、每通道独立 z-score
        mean = X.mean(axis=-1, keepdims=True)
        std = X.std(axis=-1, keepdims=True) + 1e-8
        return ((X - mean) / std).astype(cfg.dtype, copy=False), y
    if mode == "channel":
        # 全局按通道（跨 trial、跨时间）
        mean = X.mean(axis=(0, 2), keepdims=True)
        std = X.std(axis=(0, 2), keepdims=True) + 1e-8
        return ((X - mean) / std).astype(cfg.dtype, copy=False), y
    raise ValueError(f"未知 normalize 模式: {cfg.normalize!r}（用 trial/channel/none）")


def _pick_channels(raw: Any, cfg: RealEEGConfig) -> Any:
    if not cfg.channel_names:
        return raw
    available = set(raw.ch_names)
    picks = [ch for ch in cfg.channel_names if ch in available]
    missing = [ch for ch in cfg.channel_names if ch not in available]
    if missing:
        _log(cfg, f"[警告] 缺少通道 {missing}；将使用交集 {picks}")
    if not picks:
        raise ValueError(
            f"Config.channel_names 与文件通道无交集。\n"
            f"文件通道: {raw.ch_names}\n"
            f"配置通道: {cfg.channel_names}"
        )
    return raw.copy().pick(picks)


def _channel_indices(available: list[str], wanted: list[str]) -> list[int]:
    name_to_i = {n: i for i, n in enumerate(available)}
    return [name_to_i[n] for n in wanted if n in name_to_i]


def _collect_files(path: Path, pattern: str) -> list[Path]:
    if path.is_file():
        return [path]
    files = sorted(path.glob(pattern))
    # 也尝试递归
    if not files:
        files = sorted(path.rglob(pattern))
    return files


def _log(cfg: RealEEGConfig, msg: str) -> None:
    if cfg.verbose:
        print(msg)


_LOADERS: dict[str, Callable[[Path, RealEEGConfig], tuple[np.ndarray, np.ndarray, dict]]] = {
    ".npz": load_npz_session,
    ".mat": load_mat_session,
    ".edf": load_edf_session,
    ".bdf": load_edf_session,
    # 自定义格式示例：取消下一行注释并实现 load_xxx_session
    # ".gdf": load_gdf_session,
}


# =============================================================================
# 7) 命令行自检：python -m bci.real_eeg --data path/to/file.npz
# =============================================================================


def _cli() -> None:
    import argparse

    p = argparse.ArgumentParser(description="真实 EEG 预处理模板")
    p.add_argument("--data", type=str, required=True, help="文件或目录路径")
    p.add_argument("--out", type=str, default="data/processed/eeg_processed.npz")
    p.add_argument("--fs", type=int, default=256)
    p.add_argument("--no-bandpass", action="store_true")
    args = p.parse_args()

    cfg = RealEEGConfig(
        data_path=args.data,
        target_fs=args.fs,
        bandpass=None if args.no_bandpass else (8.0, 30.0),
    )
    X, y, meta = load_real_eeg(cfg)
    out = save_processed_npz(
        args.out, X, y, fs=meta["fs"], channel_names=meta.get("channel_names")
    )
    print(f"已保存: {out.resolve()}")
    print(f"meta.class_counts = {meta['class_counts']}")


if __name__ == "__main__":
    _cli()

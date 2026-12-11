import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import config
from dataset import EEGDataPipeline, EEGDataset
import torch

def covariances(path, filters, fs, seconds):
    x = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)
    n = int(seconds * fs)
    offsets = np.arange(0, n - 4 * fs + 1, fs) + n * np.arange(len(x) // n)[:, None]
    idx = offsets[..., None] + np.arange(4 * fs)
    cov = []
    for sos in filters:
        w = sosfiltfilt(sos, x, axis=0)[idx].astype(np.float32)
        w -= w.mean(axis=-2, keepdims=True)
        cov.append(w.swapaxes(-1, -2) @ w / w.shape[-2])
    return np.stack(cov)

def power_scale(cov):
    return (np.trace(cov, axis1=-2, axis2=-1) / cov.shape[-1]).clip(1e-8)[..., None, None]

def spatial_features(train, labels, *splits):
    ridge = 0.03 * np.eye(train.shape[-1], dtype=np.float32)
    norm = train / power_scale(train) + ridge
    a, b = [norm[labels == k].mean(axis=(0, 2)) for k in (0, 1)]
    weights = np.stack([eigh(x, x + z)[1][:, np.r_[:6, -6:0]] for x, z in zip(a, b)])
    features = []
    for cov in (train, *splits):
        scale = power_scale(cov)
        power = np.einsum("bcf,nbtcd,bdf->ntbf", weights, cov / scale + ridge, weights, optimize=True)
        norm = np.log(power.clip(1e-8))
        power = norm + np.log(scale[..., 0, 0].transpose(0, 2, 1)[..., None])
        rel = power - power.mean(axis=2, keepdims=True)
        features.append(np.concatenate((norm, rel), axis=2).reshape(len(cov), cov.shape[2], -1))
    return features

def spatial_loaders(pipeline: EEGDataPipeline, seconds=config.window_size):
    fs = pipeline.preprocessor.fs
    filters = [butter(4, band, fs=fs, btype="bandpass", output="sos") for band in config.bands]
    cov, labels = [], []
    for subjects in pipeline.split_subjects(pipeline.data):
        rows, y = [], []
        for idx in tqdm(subjects, desc="spatial EEG", unit="subject"):
            for label, state in enumerate(("open", "closed")):
                c = covariances(pipeline.data / state / f"{idx}.csv", filters, fs, seconds)
                rows.append(c.transpose(1, 0, 2, 3, 4))
                y.extend([label] * c.shape[1])
        cov.append(np.concatenate(rows))
        labels.append(np.asarray(y))
    train, val, test = [EEGDataset(x, y) for x, y in zip(spatial_features(cov[0], labels[0], *cov[1:]), labels)]
    rng = torch.Generator().manual_seed(pipeline.seed)
    return (
        DataLoader(train, batch_size=pipeline.batch_size, shuffle=True, generator=rng),
        DataLoader(val, batch_size=pipeline.batch_size),
        DataLoader(test, batch_size=pipeline.batch_size),
    )

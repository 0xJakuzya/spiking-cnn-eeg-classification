import numpy as np
import torch
from torch import nn
import config

class SNN():
    def __init__(self, n_channels=config.n_channels, n_neurons=config.n_neurons, fs=config.fs, max_prob=config.max_prob, scale=config.scale, seed=config.seed):
        self.n_channels = n_channels
        self.n_inputs = n_channels * 2
        self.n_neurons = n_neurons
        self.fs = fs
        self.max_prob = max_prob
        self.scale = scale
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.W = self.rng.uniform(0.18, 0.40, size=(self.n_inputs, self.n_neurons)).astype(np.float32)
        self.threshold = 1.0
        self.beta = np.exp(-1.0 / (fs * 0.05))
        self.theta_decay = np.exp(-1.0 / (fs * 0.05))
        self.A_plus = 0.0003
        self.A_minus = 0.00045
        self.trace_decay = np.exp(-1.0 / (fs * 0.02))
        self.w_min = 0.03
        self.w_max = 0.8
        self.reset_state()

    def encode(self, eeg, rng=config.seed):
        eeg = np.asarray(eeg, dtype=np.float32)
        rng = np.random.default_rng(rng)
        positive = np.maximum(eeg, 0.0)
        negative = np.maximum(-eeg, 0.0)
        amplitudes = np.concatenate([positive, negative], axis=-1)
        probabilities = self.max_prob * np.clip(amplitudes / self.scale, 0.0, 1.0)
        spikes = (rng.random(probabilities.shape) < probabilities).astype(np.float32)
        return spikes

    def reset_state(self):
        self.v = np.zeros(self.n_neurons, dtype=np.float32)
        self.theta = np.full(self.n_neurons, self.threshold, dtype=np.float32)
        self.pre_trace = np.zeros(self.n_inputs, dtype=np.float32)
        self.post_trace = np.zeros(self.n_neurons, dtype=np.float32)

    def stdp(self, pre_spikes, post_spikes):
        self.pre_trace *= self.trace_decay
        self.post_trace *= self.trace_decay
        dW_plus = self.A_plus * np.outer(self.pre_trace, post_spikes)
        dW_minus = self.A_minus * np.outer(pre_spikes, self.post_trace)
        self.W += dW_plus - dW_minus
        np.clip(self.W, self.w_min, self.w_max, out=self.W)
        self.pre_trace += pre_spikes
        self.post_trace += post_spikes

    def steps(self, input_spikes):
        self.reset_state()
        for pre_spikes in input_spikes:
            current = pre_spikes @ self.W
            self.v = self.beta * self.v + current
            voltage = self.v.copy()
            self.theta = self.threshold + (self.theta - self.threshold) * self.theta_decay
            post_spikes = (self.v >= self.theta).astype(np.float32)
            self.v[post_spikes == 1] = 0.0
            self.theta += self.threshold * post_spikes
            yield pre_spikes, post_spikes, voltage

    def train_window(self, eeg):
        input_spikes = self.encode(eeg, self.rng)
        total = 0
        for pre_spikes, post_spikes, _ in self.steps(input_spikes):
            self.stdp(pre_spikes, post_spikes)
            total += np.count_nonzero(post_spikes)
        return total

    def forward(self, eeg, rng=None):
        input_spikes = self.encode(eeg, rng or self.seed)
        output_spikes = np.empty((len(input_spikes), self.n_neurons), dtype=np.float32)
        voltages = np.empty_like(output_spikes)
        for t, (_, post_spikes, voltage) in enumerate(self.steps(input_spikes)):
            output_spikes[t] = post_spikes
            voltages[t] = voltage
        return input_spikes, output_spikes, voltages

class EEGSNN(nn.Module):
    def __init__(self, n_channels=config.n_channels, n_neurons=128, fs=config.fs, n_features=None):
        super().__init__()
        self.frame = fs
        self.hop = fs // 8
        self.register_buffer("window", torch.hann_window(self.frame))
        freq = torch.fft.rfftfreq(self.frame, d=1 / fs)
        edges = torch.tensor([4, 8, 14, 30])
        bands = (freq[:, None] >= edges[:-1]) & (freq[:, None] < edges[1:])
        self.register_buffer("bands", bands.float())
        n_features = n_features or 3 * n_channels
        self.encoder = nn.Sequential(
            nn.BatchNorm1d(n_features),
            nn.Conv1d(n_features, n_neurons, kernel_size=5, padding=2, padding_mode="replicate"),
            nn.BatchNorm1d(n_neurons),
        )
        self.decay = nn.Parameter(torch.full((n_neurons,), 0.8).logit())
        self.classifier = nn.Sequential(
            nn.Conv1d(n_neurons, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(32, 2, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool1d(1),
        )

    def features(self, eeg):
        frames = eeg.transpose(1, 2).unfold(-1, self.frame, self.hop)
        power = torch.fft.rfft(frames * self.window).abs().square()
        log_power = ((power @ self.bands) / self.window.square().sum()).log1p()
        theta, alpha, beta = log_power.unbind(dim=-1)
        return torch.cat((alpha, alpha - theta, alpha - beta), dim=1).transpose(1, 2)

    def encode(self, eeg):
        current = (0.25 * self.encoder(self.features(eeg).transpose(1, 2)) + 0.3).unbind(dim=-1)
        decay = self.decay.sigmoid()
        v = torch.zeros_like(current[0])
        spikes = []
        for i in current:
            v = decay * v + i
            u = v - 1
            hard = (u >= 0).to(v.dtype)
            soft = u / (1 + u.abs())
            spikes.append(hard + (soft - soft.detach()))
            v = v - hard
        return torch.stack(spikes, dim=-1)

    def readout(self, spikes):
        return self.classifier(spikes).squeeze(-1)

    def forward(self, eeg):
        return self.readout(self.encode(eeg))


class SpatialEEGSNN(EEGSNN):
    def features(self, x):
        return x

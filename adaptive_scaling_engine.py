from __future__ import annotations

import math
import time
import random
import numpy as np
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

from rubix_config import (
    RubixConfig, WorkloadDemand, ContainerConfig, ResourceVector, TaskProfile
)


class NumpyLSTMCell:

    def __init__(self, input_dim: int, hidden_dim: int):
        scale = 0.1
        self.Wf = np.random.randn(hidden_dim, input_dim + hidden_dim) * scale
        self.Wi = np.random.randn(hidden_dim, input_dim + hidden_dim) * scale
        self.Wg = np.random.randn(hidden_dim, input_dim + hidden_dim) * scale
        self.Wo = np.random.randn(hidden_dim, input_dim + hidden_dim) * scale
        self.bf = np.zeros(hidden_dim)
        self.bi = np.zeros(hidden_dim)
        self.bg = np.zeros(hidden_dim)
        self.bo = np.zeros(hidden_dim)
        self.hidden_dim = hidden_dim

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    def forward(self, x: np.ndarray, h: np.ndarray, c: np.ndarray
                ) -> Tuple[np.ndarray, np.ndarray]:
        xh = np.concatenate([x, h])
        f  = self._sigmoid(self.Wf @ xh + self.bf)
        i  = self._sigmoid(self.Wi @ xh + self.bi)
        g  = np.tanh(     self.Wg @ xh + self.bg)
        o  = self._sigmoid(self.Wo @ xh + self.bo)
        c_new = f * c + i * g
        h_new = o * np.tanh(c_new)
        return h_new, c_new


class LSTMPredictor:

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int,
                 output_dim: int, pred_bins: int):
        self.layers    = [NumpyLSTMCell(input_dim if i == 0 else hidden_dim,
                                        hidden_dim)
                          for i in range(num_layers)]
        self.hidden_dim = hidden_dim
        self.pred_bins  = pred_bins
        # Linear head: maps last hidden state → output_dim per bin
        self.W_out = np.random.randn(output_dim * pred_bins, hidden_dim) * 0.1
        self.b_out = np.zeros(output_dim * pred_bins)
        self.output_dim = output_dim
        self._is_trained = False

    def forward(self, seq: np.ndarray) -> np.ndarray:

        h_list = [np.zeros(self.hidden_dim) for _ in self.layers]
        c_list = [np.zeros(self.hidden_dim) for _ in self.layers]

        for t in range(seq.shape[0]):
            x = seq[t]
            for layer_idx, cell in enumerate(self.layers):
                h_list[layer_idx], c_list[layer_idx] = cell.forward(
                    x, h_list[layer_idx], c_list[layer_idx]
                )
                x = h_list[layer_idx]

        # Final hidden state → linear projection
        out_flat = self.W_out @ h_list[-1] + self.b_out
        return out_flat.reshape(self.pred_bins, self.output_dim)

    def train(self, X: np.ndarray, Y: np.ndarray,
              epochs: int = 50, lr: float = 1e-3) -> List[float]:
        
        losses = []
        N = X.shape[0]
        for epoch in range(epochs):
            epoch_loss = 0.0
            indices = np.random.permutation(N)
            for idx in indices:
                pred  = self.forward(X[idx])
                error = pred - Y[idx]
                loss  = np.mean(error ** 2)
                epoch_loss += loss

                # Gradient w.r.t. W_out, b_out (only output layer updated here
                # for efficiency; full BPTT would update LSTM weights too)
                h_final = self._get_final_hidden(X[idx])
                grad_out = (2.0 / error.size) * error.flatten()
                self.W_out -= lr * np.outer(grad_out, h_final)
                self.b_out -= lr * grad_out

            losses.append(epoch_loss / N)
        self._is_trained = True
        return losses

    def _get_final_hidden(self, seq: np.ndarray) -> np.ndarray:
        h_list = [np.zeros(self.hidden_dim) for _ in self.layers]
        c_list = [np.zeros(self.hidden_dim) for _ in self.layers]
        for t in range(seq.shape[0]):
            x = seq[t]
            for layer_idx, cell in enumerate(self.layers):
                h_list[layer_idx], c_list[layer_idx] = cell.forward(
                    x, h_list[layer_idx], c_list[layer_idx]
                )
                x = h_list[layer_idx]
        return h_list[-1]

class KalmanFilter1D:

    def __init__(self, Q: float = 1e-5, R: float = 1e-2):
        self.Q  = Q    # process noise variance
        self.R  = R    # measurement noise variance
        self.x  = 0.0  # state estimate
        self.P  = 1.0  # estimate covariance

    def update(self, predicted: float, measured: float) -> float:

        # Prediction step
        x_pred = predicted
        P_pred = self.P + self.Q

        # Update step
        K     = P_pred / (P_pred + self.R)         # Kalman gain
        self.x = x_pred + K * (measured - x_pred)  # corrected estimate
        self.P = (1 - K) * P_pred
        return self.x


class KalmanFilterND:

    def __init__(self, dims: int, Q: float = 1e-5, R: float = 1e-2):
        self.filters = [KalmanFilter1D(Q, R) for _ in range(dims)]

    def update(self, predicted: np.ndarray, measured: np.ndarray) -> np.ndarray:
        return np.array([f.update(p, m)
                         for f, p, m in zip(self.filters, predicted, measured)])


class ProfilingAgent:

    def __init__(self, window_bins: int = 120, bin_duration_s: int = 5):
        self.window_bins   = window_bins
        self.bin_duration  = bin_duration_s
        # Circular buffer: each entry is (cpu, gpu, mem, req_rate)
        self._buffer: Deque[np.ndarray] = deque(maxlen=window_bins)
        self._current_bin  = np.zeros(4)   # accumulator for current bin
        self._bin_count    = 0
        self._bin_start    = time.time()

    def record(self, task: TaskProfile, elapsed_s: float) -> None:

        self._current_bin[0] += task.demand.cpu
        self._current_bin[1] += task.demand.gpu
        self._current_bin[2] += task.demand.mem
        self._current_bin[3] += 1  # request count
        self._bin_count       += 1

    def tick(self, now: Optional[float] = None) -> Optional[np.ndarray]:

        if now is None:
            now = time.time()

        # Normalise by bin count to get averages
        count = max(self._bin_count, 1)
        obs   = self._current_bin.copy()
        obs[:3] /= count            # avg resource per invocation
        obs[3]   = count            # total invocations this bin

        self._buffer.append(obs)
        self._current_bin  = np.zeros(4)
        self._bin_count    = 0
        self._bin_start    = now

        if len(self._buffer) < self.window_bins:
            return None             # not enough history yet
        return np.array(self._buffer)  # (window_bins, 4)

    def get_latest_observation(self) -> np.ndarray:

        if self._buffer:
            return self._buffer[-1]
        return np.zeros(4)

    def synthetic_warmup(self, cfg: RubixConfig) -> None:

        rng = np.random.default_rng(42)
        for _ in range(self.window_bins):
            t      = len(self._buffer) / self.window_bins
            cpu    = 0.5 + 0.3 * math.sin(2 * math.pi * t) + rng.normal(0, 0.05)
            gpu    = 0.4 + 0.2 * math.cos(2 * math.pi * t) + rng.normal(0, 0.05)
            mem    = 0.6 + 0.15 * math.sin(4 * math.pi * t) + rng.normal(0, 0.03)
            rate   = 200 + 800 * abs(math.sin(math.pi * t)) + rng.normal(0, 20)
            self._buffer.append(np.array([
                np.clip(cpu, 0.1, 1.0),
                np.clip(gpu, 0.1, 1.0),
                np.clip(mem, 0.1, 1.0),
                max(rate, 50)
            ]))

class AdaptiveScalingEngine:

    # Feature dimensions
    INPUT_DIM  = 4  # (cpu, gpu, mem, rate)
    OUTPUT_DIM = 3  # (cpu, gpu, mem) demand predictions

    def __init__(self, cfg: RubixConfig):
        self.cfg     = cfg
        self.agent   = ProfilingAgent(cfg.lstm_window)
        self.lstm    = LSTMPredictor(
            input_dim  = self.INPUT_DIM,
            hidden_dim = cfg.lstm_hidden,
            num_layers = cfg.lstm_layers,
            output_dim = self.OUTPUT_DIM,
            pred_bins  = cfg.lstm_pred_bins,
        )
        self.kalman  = KalmanFilterND(dims=self.OUTPUT_DIM,
                                      Q=cfg.kalman_Q, R=cfg.kalman_R)
        self._history: List[WorkloadDemand] = []
        self._trained = False
        self._last_prediction: Optional[np.ndarray] = None

        # Pre-fill history for demo / evaluation
        self.agent.synthetic_warmup(cfg)
        self._offline_train()

    def _build_training_dataset(self, n_samples: int = 500
                                ) -> Tuple[np.ndarray, np.ndarray]:

        T    = self.cfg.lstm_window
        P    = self.cfg.lstm_pred_bins
        buf  = list(self.agent._buffer)

        if len(buf) < T + P:
            # Extend synthetically
            rng = np.random.default_rng(0)
            extra = []
            for k in range(T + P - len(buf) + 10):
                t = k / (T + P)
                extra.append(np.array([
                    0.5 + 0.3 * math.sin(2 * math.pi * t),
                    0.4 + 0.2 * math.cos(2 * math.pi * t),
                    0.6 + 0.1 * math.sin(4 * math.pi * t),
                    300 + 500 * abs(math.sin(math.pi * t))
                ]))
            buf = extra + buf

        X_list, Y_list = [], []
        rng = np.random.default_rng(1)
        for _ in range(n_samples):
            start = rng.integers(0, max(1, len(buf) - T - P))
            window = np.array(buf[start: start + T])
            future = np.array(buf[start + T: start + T + P])
            X_list.append(window)
            Y_list.append(future[:, :3])   # only cpu/gpu/mem as targets

        return np.array(X_list), np.array(Y_list)

    def _offline_train(self) -> None:

        X, Y = self._build_training_dataset(n_samples=300)
        losses = self.lstm.train(X, Y, epochs=30, lr=5e-4)
        self._trained = True
        print(f"[AdaptiveScalingEngine] Offline training done. "
              f"Final MSE: {losses[-1]:.4f}")
        

    def predict(self, obs_window: Optional[np.ndarray] = None
                ) -> Tuple[np.ndarray, np.ndarray]:

        buf = list(self.agent._buffer)
        if len(buf) < self.cfg.lstm_window:
            # Fall back to simple moving average
            arr   = np.array(buf) if buf else np.zeros((1, self.INPUT_DIM))
            raw   = arr[:, :self.OUTPUT_DIM].mean(axis=0)
            corr  = raw.copy()
            return raw, corr

        window = np.array(buf[-self.cfg.lstm_window:])   # (T, 4)
        # Normalise input
        maxv  = window.max(axis=0) + 1e-9
        norm  = window / maxv

        preds = self.lstm.forward(norm)   # (pred_bins, OUTPUT_DIM)
        # De-normalise
        preds_denorm = preds * maxv[:self.OUTPUT_DIM]

        # Summarise over pred_bins → single demand vector
        raw  = preds_denorm.mean(axis=0)

        # Kalman correction with latest real observation
        latest = self.agent.get_latest_observation()[:self.OUTPUT_DIM]
        corr   = self.kalman.update(raw, latest)
        corr   = np.clip(corr, 0, None)

        self._last_prediction = corr
        return raw, corr


    def scaling_decision(
        self,
        corrected_pred: np.ndarray,
        available_configs: List[ContainerConfig],
        current_containers: int,
    ) -> Tuple[int, ContainerConfig]:

        cfg  = self.cfg
        alpha = cfg.confidence_alpha
        Lmax  = cfg.max_latency_ms

        demand_vec = ResourceVector(
            cpu=float(corrected_pred[0]),
            gpu=float(corrected_pred[1]),
            mem=float(corrected_pred[2]),
        )

        best_N, best_C, best_cost = current_containers, available_configs[0], 1e18

        for container_cfg in available_configs:
            for N in range(1, cfg.max_pool_size + 1):
                # Capacity of N containers with this config
                capacity = ResourceVector(
                    cpu = container_cfg.capacity.cpu * N,
                    gpu = container_cfg.capacity.gpu * N,
                    mem = container_cfg.capacity.mem * N,
                )

                # Probabilistic capacity check (Gaussian approximation of P)
                util = demand_vec.utilization(capacity)
                # P(demand ≤ capacity) modelled as logistic function of slack
                slack = capacity.cpu - demand_vec.cpu
                prob  = 1.0 / (1.0 + math.exp(-slack))   # crude sigmoid
                if prob < alpha:
                    continue

                # Latency estimate: inversely proportional to spare capacity
                spare = max(capacity.cpu - demand_vec.cpu, 0.01)
                latency_est = max(10.0, Lmax / (1 + spare))
                if latency_est > Lmax:
                    continue

                # Cost = N * unit cost (cpu + 2*gpu)
                cost = N * (container_cfg.capacity.cpu + 2 * container_cfg.capacity.gpu)
                if cost < best_cost:
                    best_cost, best_N, best_C = cost, N, container_cfg

        return best_N, best_C

    # ------------------------------------------------------------------
    # Main entry point called by the central controller
    # ------------------------------------------------------------------

    def run_scaling_cycle(
        self,
        available_configs: List[ContainerConfig],
        current_container_count: int,
        new_tasks: Optional[List[TaskProfile]] = None,
    ) -> Tuple[int, ContainerConfig, np.ndarray]:

        # 1. Profiling: record new tasks
        if new_tasks:
            for task in new_tasks:
                self.agent.record(task, task.execution_latency)

        # 2. Flush bin (tick)
        self.agent.tick()

        # 3. Prediction
        _, corr = self.predict()

        # 4. Scaling decision
        N_star, C_star = self.scaling_decision(
            corr, available_configs, current_container_count
        )

        return N_star, C_star, corr

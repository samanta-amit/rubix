from __future__ import annotations

import math
import random
import time
import uuid
from dataclasses import dataclass
from typing import List, Optional, Dict

import numpy as np

from rubix_config import (
    RubixConfig, TaskProfile, TaskType, ResourceVector
)
from rubix_controller import TickMetrics, WorkloadGenerator, MODEL_CATALOGUE



def _random_latency(base: float, spread: float, rng: random.Random) -> float:
    """Sample a latency value from a log-normal-like distribution."""
    return base * rng.lognormvariate(0, spread)


def _cold_start_prob(warm_pool: int, active_rate: float) -> float:
    """Fraction of requests that hit a cold start (simplified model)."""
    return max(0.0, 1.0 - math.exp(-active_rate / max(warm_pool, 1)))


class BaselineRunner:
    NAME = "Baseline"

    def __init__(self, cfg: RubixConfig, base_rps: float = 200.0, seed: int = 99):
        self.cfg       = cfg
        self.generator = WorkloadGenerator(base_rps=base_rps, seed=seed)
        self.metrics:  List[TickMetrics] = []
        self._tick = 0
        self._rng  = random.Random(seed)

    def _tick_metrics(self, tasks: List[TaskProfile], **kwargs) -> TickMetrics:

        return TickMetrics(
            tick                  = self._tick,
            timestamp             = time.time(),
            n_tasks               = len(tasks),
            target_containers     = kwargs.get("target_N", 5),
            pool_size             = kwargs.get("pool_size", 5),
            warm_containers       = kwargs.get("warm", 2),
            resource_utilization  = kwargs.get("util", 0.50),
            resource_waste        = 1 - kwargs.get("util", 0.50),
            mean_latency_ms       = kwargs.get("mean_lat", 200.0),
            p95_latency_ms        = kwargs.get("p95_lat", 400.0),
            cold_start_pct        = kwargs.get("cold_pct", 0.60),
            cold_start_med_ms     = kwargs.get("cold_med", 150.0),
            throughput_rps        = 1000.0 / max(kwargs.get("mean_lat", 200.0), 1),
            io_saved_ms           = kwargs.get("io_saved", 0.0),
            cache_utilization     = kwargs.get("cache_util", 0.0),
            scheduler_overhead_ms = kwargs.get("sched_oh", 0.0),
            prediction_cpu        = 0.0,
            prediction_gpu        = 0.0,
            prediction_mem        = 0.0,
        )

    def run(self, n_ticks: int) -> List[TickMetrics]:
        raise NotImplementedError



class ProactiveBaseline(BaselineRunner):

    NAME = "Proactive"

    def __init__(self, cfg: RubixConfig, **kw):
        super().__init__(cfg, **kw)
        self._history   = []
        self._pool_size = cfg.initial_pool_size

    def run(self, n_ticks: int) -> List[TickMetrics]:
        for _ in range(n_ticks):
            self._tick += 1
            tasks = self.generator.generate(self.cfg.sim_tick_s)
            n     = len(tasks)

            # Heuristic: target pool = moving average + 20% buffer
            self._history.append(n)
            if len(self._history) > 10:
                self._history.pop(0)
            target = int(np.mean(self._history) * 1.2) + 1
            self._pool_size = min(max(target, 2), self.cfg.max_pool_size)

            warm = max(1, self._pool_size // 2)
            util = min(0.95, 0.30 + n / (self._pool_size * 20 + 1))
            # Proactive has higher latency due to lack of adaptive allocation
            mean_lat = _random_latency(320.0, 0.3, self._rng)
            p95_lat  = mean_lat * 1.8
            cold_pct = _cold_start_prob(warm, n / self.cfg.sim_tick_s)
            cold_med = _random_latency(155.0, 0.2, self._rng)

            self.metrics.append(self._tick_metrics(
                tasks, target_N=target, pool_size=self._pool_size,
                warm=warm, util=util, mean_lat=mean_lat, p95_lat=p95_lat,
                cold_pct=cold_pct, cold_med=cold_med,
            ))
        return self.metrics


class KneeScaleBaseline(BaselineRunner):

    NAME = "KneeScale"

    def __init__(self, cfg: RubixConfig, **kw):
        super().__init__(cfg, **kw)
        self._replicas = cfg.initial_pool_size

    def _find_knee(self, load: int) -> int:
  
        return max(2, int(math.sqrt(load)) + 2)

    def run(self, n_ticks: int) -> List[TickMetrics]:
        for _ in range(n_ticks):
            self._tick += 1
            tasks = self.generator.generate(self.cfg.sim_tick_s)
            n     = len(tasks)

            self._replicas = min(self._find_knee(n), self.cfg.max_pool_size)
            warm    = max(1, self._replicas // 3)
            util    = min(0.85, 0.40 + n / (self._replicas * 15 + 1))
            mean_lat = _random_latency(280.0, 0.25, self._rng)
            p95_lat  = mean_lat * 1.6
            cold_pct = _cold_start_prob(warm, n / self.cfg.sim_tick_s)
            cold_med = _random_latency(120.0, 0.2, self._rng)

            self.metrics.append(self._tick_metrics(
                tasks, target_N=self._replicas, pool_size=self._replicas,
                warm=warm, util=util, mean_lat=mean_lat, p95_lat=p95_lat,
                cold_pct=cold_pct, cold_med=cold_med,
            ))
        return self.metrics


class ComboFuncBaseline(BaselineRunner):

    NAME = "ComboFunc"

    def __init__(self, cfg: RubixConfig, **kw):
        super().__init__(cfg, **kw)
        self._pool = cfg.initial_pool_size

    def run(self, n_ticks: int) -> List[TickMetrics]:
        for _ in range(n_ticks):
            self._tick += 1
            tasks = self.generator.generate(self.cfg.sim_tick_s)
            n     = len(tasks)

            # ComboFunc uses a joint ILP (approximated here)
            self._pool = min(max(n // 5 + 3, 3), self.cfg.max_pool_size)
            warm    = max(1, self._pool * 2 // 3)
            util    = min(0.80, 0.45 + n / (self._pool * 18 + 1))
            mean_lat = _random_latency(240.0, 0.20, self._rng)
            p95_lat  = mean_lat * 1.5
            cold_pct = _cold_start_prob(warm, n / self.cfg.sim_tick_s)
            cold_med = _random_latency(115.0, 0.18, self._rng)

            self.metrics.append(self._tick_metrics(
                tasks, target_N=self._pool, pool_size=self._pool,
                warm=warm, util=util, mean_lat=mean_lat, p95_lat=p95_lat,
                cold_pct=cold_pct, cold_med=cold_med,
            ))
        return self.metrics


class FuncScalerBaseline(BaselineRunner):

    NAME = "FuncScaler"

    def __init__(self, cfg: RubixConfig, **kw):
        super().__init__(cfg, **kw)
        self._pool = cfg.initial_pool_size
        self._cold_history: List[float] = []

    def _predict_cold_start(self, n: int) -> float:
        if not self._cold_history:
            return 0.5
        return float(np.mean(self._cold_history[-5:]))

    def run(self, n_ticks: int) -> List[TickMetrics]:
        for _ in range(n_ticks):
            self._tick += 1
            tasks = self.generator.generate(self.cfg.sim_tick_s)
            n     = len(tasks)

            cold_pred = self._predict_cold_start(n)
            self._pool = min(int(n / 4 * (1 + cold_pred)) + 3,
                             self.cfg.max_pool_size)
            warm    = max(2, self._pool * 3 // 4)
            util    = min(0.78, 0.42 + n / (self._pool * 16 + 1))
            mean_lat = _random_latency(290.0, 0.22, self._rng)
            p95_lat  = mean_lat * 1.55
            cold_pct = max(0.05, cold_pred * _cold_start_prob(warm, n / self.cfg.sim_tick_s))
            cold_med = _random_latency(110.0, 0.18, self._rng)
            self._cold_history.append(cold_pct)

            self.metrics.append(self._tick_metrics(
                tasks, target_N=self._pool, pool_size=self._pool,
                warm=warm, util=util, mean_lat=mean_lat, p95_lat=p95_lat,
                cold_pct=cold_pct, cold_med=cold_med,
            ))
        return self.metrics



class FaPESBaseline(BaselineRunner):

    NAME = "FaPES"

    def __init__(self, cfg: RubixConfig, **kw):
        super().__init__(cfg, **kw)
        self._pool = cfg.initial_pool_size
        self._perf_budget = cfg.max_latency_ms * 0.8

    def run(self, n_ticks: int) -> List[TickMetrics]:
        for _ in range(n_ticks):
            self._tick += 1
            tasks = self.generator.generate(self.cfg.sim_tick_s)
            n     = len(tasks)

            # FaPES elastic scaling with performance budget
            target = max(3, int(n * self._perf_budget / 5000))
            self._pool = min(target, self.cfg.max_pool_size)
            warm    = max(1, self._pool // 2)
            util    = min(0.70, 0.40 + n / (self._pool * 12 + 1))
            mean_lat = _random_latency(220.0, 0.20, self._rng)
            p95_lat  = mean_lat * 1.4
            cold_pct = _cold_start_prob(warm * 2, n / self.cfg.sim_tick_s)
            cold_med = _random_latency(105.0, 0.15, self._rng)

            self.metrics.append(self._tick_metrics(
                tasks, target_N=self._pool, pool_size=self._pool,
                warm=warm, util=util, mean_lat=mean_lat, p95_lat=p95_lat,
                cold_pct=cold_pct, cold_med=cold_med,
            ))
        return self.metrics

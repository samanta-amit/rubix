from __future__ import annotations

import math
import time
import uuid
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Set, Tuple

from rubix_config import (
    Container, ContainerConfig, ContainerState, RubixConfig, TaskProfile
)


@dataclass
class ExecutionResult:
    task_id:        str
    container_id:   str
    total_latency:  float   # ms
    init_latency:   float   # ms  (L_init)
    exec_latency:   float   # ms  (L_exec)
    warm_start:     bool
    jit_applied:    bool
    throughput:     float   # inferences per second (1000/total_latency)


class JITOptimizer:

    def __init__(self, speedup_factor: float = 0.5):

        self.speedup_factor = speedup_factor
        self._compiled_cache: Dict[str, float] = {}   # model_id → compile_time_ms
        self._COMPILE_TIME_MS = 15.0                  # T_jit (one-off cost)

    def compile_if_needed(self, model_id: str) -> float:

        if model_id in self._compiled_cache:
            return 0.0
        self._compiled_cache[model_id] = self._COMPILE_TIME_MS
        return self._COMPILE_TIME_MS

    def optimised_exec_latency(self, baseline_exec_ms: float) -> float:
        """Returns L_opt = β' · C'(M,I) — improved execution latency."""
        return baseline_exec_ms * self.speedup_factor

    def is_compiled(self, model_id: str) -> bool:
        return model_id in self._compiled_cache

    def cache_size(self) -> int:
        return len(self._compiled_cache)



class ContainerManager:


    def __init__(self, cfg: RubixConfig, configs: List[ContainerConfig]):
        self.cfg     = cfg
        self.configs = {c.config_id: c for c in configs}
        self._pool:  Dict[str, Container] = {}   # container_id → Container
        self._free:  Deque[str]           = deque()
        self._busy:  Set[str]             = set()
        self._counter = 0

        # Pre-warm initial pool
        default_cfg = configs[0]
        for _ in range(cfg.initial_pool_size):
            self._spawn(default_cfg, warm=True)


    def _new_id(self) -> str:
        self._counter += 1
        return f"c{self._counter:04d}"

    def _spawn(self, config: ContainerConfig, warm: bool = False) -> Container:
        cid = self._new_id()
        state = ContainerState.WARM if warm else ContainerState.COLD
        c = Container(container_id=cid, config=config, state=state)
        self._pool[cid] = c
        if warm:
            self._free.append(cid)
        return c

    def _cold_start_latency_ms(self, task: TaskProfile,
                                model_size_gb: float) -> float:

        return (self.cfg.lcontainer_ms +
                self.cfg.lload_alpha * model_size_gb)

    def _warm_start_latency_ms(self) -> float:

        return random.uniform(0.5, 2.0)   # ms

    def _exec_latency_ms(self, task: TaskProfile,
                          jit_applied: bool) -> float:

        base = (50 + 200 * task.model_complexity *
                max(task.input_data_size, 0.1) *
                (1 + task.computational_intensity))
        if jit_applied:
            return base * self.cfg.jit_speedup_factor
        return base


    def pool_size(self) -> int:
        return len(self._pool)

    def warm_count(self) -> int:
        return len(self._free)

    def busy_count(self) -> int:
        return len(self._busy)

    def adjust_pool(self, target_N: int, preferred_config: ContainerConfig) -> None:

        current = len(self._pool)
        if target_N > current:
            for _ in range(target_N - current):
                self._spawn(preferred_config, warm=True)
        elif target_N < current:
            # Remove idle containers (free pool first)
            to_remove = current - target_N
            removed   = 0
            while self._free and removed < to_remove:
                cid = self._free.pop()
                self._pool.pop(cid, None)
                removed += 1

    def p_hit(self, lam: Optional[float] = None) -> float:

        lam = lam or self.cfg.container_reuse_prob_lambda
        P   = self.warm_count()
        return 1.0 - math.exp(-lam * P)



    def execute(self, task: TaskProfile,
                jit: JITOptimizer,
                model_size_gb: float = 1.0) -> ExecutionResult:

        warm_start = False
        init_lat   = 0.0

        # Determine if warm container is available
        hit_prob = self.p_hit()
        is_hit   = random.random() < hit_prob and bool(self._free)

        if is_hit:
            cid       = self._free.popleft()
            container = self._pool[cid]
            container.state = ContainerState.BUSY
            warm_start = True
            init_lat   = self._warm_start_latency_ms()
            model_match = container.model_loaded == task.task_id[:8]
        else:
            # Cold start: spawn a new container or reuse a cold one
            preferred = self.configs.get("gpu-standard") if task.computational_intensity > 0.5 \
                        else self.configs.get("cpu-large")
            if preferred is None:
                preferred = list(self.configs.values())[0]
            container = self._spawn(preferred, warm=False)
            container.state = ContainerState.BUSY
            init_lat  = self._cold_start_latency_ms(task, model_size_gb)
            model_match = False

        # JIT
        model_id = f"model:{task.task_id[:8]}"
        t_jit    = jit.compile_if_needed(model_id)
        jit_applied = jit.is_compiled(model_id)

        # Execution latency
        exec_lat = self._exec_latency_ms(task, jit_applied)

        # Total latency = init + jit (one-off) + exec
        total_lat = init_lat + (t_jit if not model_match else 0.0) + exec_lat

        # Return container to warm pool (stateful reuse)
        container.state         = ContainerState.WARM
        container.model_loaded  = model_id
        container.last_used     = time.time()
        self._free.append(container.container_id)

        return ExecutionResult(
            task_id       = task.task_id,
            container_id  = container.container_id,
            total_latency = total_lat,
            init_latency  = init_lat,
            exec_latency  = exec_lat,
            warm_start    = warm_start,
            jit_applied   = jit_applied,
            throughput    = 1000.0 / max(total_lat, 1.0),
        )



class FastPerformantRuntime:


    def __init__(self, cfg: RubixConfig, configs: List[ContainerConfig]):
        self.cfg     = cfg
        self.manager = ContainerManager(cfg, configs)
        self.jit     = JITOptimizer(cfg.jit_speedup_factor)
        self._results: List[ExecutionResult] = []


    def execute_task(self, task: TaskProfile,
                     model_size_gb: float = 1.0) -> ExecutionResult:

        result = self.manager.execute(task, self.jit, model_size_gb)
        self._results.append(result)
        return result

    def execute_batch(self, tasks: List[TaskProfile],
                      model_sizes: Optional[List[float]] = None
                      ) -> List[ExecutionResult]:

        if model_sizes is None:
            model_sizes = [1.0] * len(tasks)
        return [self.execute_task(t, s) for t, s in zip(tasks, model_sizes)]



    def adjust_pool(self, target_N: int,
                    preferred_config: ContainerConfig) -> None:

        self.manager.adjust_pool(
            min(target_N, self.cfg.max_pool_size),
            preferred_config
        )


    def cold_start_latency_stats(self) -> Dict[str, float]:
        cold = [r.init_latency for r in self._results if not r.warm_start]
        warm = [r.init_latency for r in self._results if r.warm_start]
        return {
            "cold_median": float(np.median(cold))  if cold else 0.0,
            "cold_mean":   float(np.mean(cold))    if cold else 0.0,
            "cold_p95":    float(np.percentile(cold, 95)) if cold else 0.0,
            "warm_median": float(np.median(warm))  if warm else 0.0,
            "cold_start_pct": len(cold) / max(len(self._results), 1),
        }

    def throughput_stats(self) -> Dict[str, float]:
        tp = [r.throughput for r in self._results]
        return {
            "mean_tps":  float(np.mean(tp))    if tp else 0.0,
            "max_tps":   float(np.max(tp))     if tp else 0.0,
            "p50_tps":   float(np.median(tp))  if tp else 0.0,
        }

    def latency_stats(self) -> Dict[str, float]:
        lats = [r.total_latency for r in self._results]
        return {
            "mean_ms":  float(np.mean(lats))            if lats else 0.0,
            "p50_ms":   float(np.percentile(lats, 50))  if lats else 0.0,
            "p95_ms":   float(np.percentile(lats, 95))  if lats else 0.0,
            "p99_ms":   float(np.percentile(lats, 99))  if lats else 0.0,
        }

    def jit_speedup(self) -> float:
        jit   = [r.exec_latency for r in self._results if r.jit_applied]
        no_jit= [r.exec_latency for r in self._results if not r.jit_applied]
        if not jit or not no_jit:
            return 1.0
        return float(np.mean(no_jit)) / float(np.mean(jit))


# avoid circular import
import numpy as np
from typing import Dict, Optional

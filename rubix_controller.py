from __future__ import annotations

import math
import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from rubix_config import (
    RubixConfig, TaskProfile, TaskType, ResourceVector, ContainerConfig
)
from adaptive_scaling_engine import AdaptiveScalingEngine
from heterogeneous_resource_allocation import (
    HeterogeneousResourceAllocator, build_default_configs, Assignment
)
from state_aware_scheduling import StateAwareScheduler, SchedulingResult
from fast_performant_runtime import FastPerformantRuntime, ExecutionResult


# DNN model catalogue (name, model_complexity, model_size_gb)
MODEL_CATALOGUE = [
    ("ResNet50", 0.40, 0.10),
    ("VGG16",    0.55, 0.55),
    ("ViT",      0.70, 0.33),
    ("GPT-2",    0.90, 0.60),
]


class WorkloadGenerator:


    def __init__(self, base_rps: float = 100.0, seed: int = 42):
        self.base_rps = base_rps
        self.rng      = random.Random(seed)
        self._tick    = 0

    def _arrival_rate(self) -> float:

        t   = self._tick / 720.0   # normalise over a 1-hour window
        rate = self.base_rps * (
            1.0
            + 0.8 * math.sin(2 * math.pi * t)
            + 0.3 * math.sin(6 * math.pi * t)
        )
        # Occasional spike (5% chance)
        if self.rng.random() < 0.05:
            rate *= 3.0
        return max(rate, 10.0)

    def generate(self, tick_s: int = 5) -> List[TaskProfile]:

        self._tick += 1
        rate   = self._arrival_rate()
        n_tasks = max(1, int(np.random.poisson(rate * tick_s / 60)))

        tasks = []
        for _ in range(n_tasks):
            model_name, complexity, model_size = self.rng.choice(MODEL_CATALOGUE)
            task_type = (TaskType.TRAINING
                         if self.rng.random() < 0.3
                         else TaskType.INFERENCE)

            ci = (complexity + self.rng.uniform(0, 0.2)) if task_type == TaskType.TRAINING \
                 else complexity * 0.6

            task = TaskProfile(
                task_id               = str(uuid.uuid4()),
                task_type             = task_type,
                model_complexity      = complexity,
                input_data_size       = self.rng.uniform(0.01, 2.0),
                computational_intensity = min(ci, 1.0),
                state_size            = model_size * self.rng.uniform(0.5, 1.5)
                                        if task_type == TaskType.TRAINING else 0.0,
                execution_latency     = 0.0,
            )
            tasks.append(task)
        return tasks


@dataclass
class TickMetrics:
    tick:                int
    timestamp:           float
    n_tasks:             int
    target_containers:   int
    pool_size:           int
    warm_containers:     int
    resource_utilization:float
    resource_waste:      float
    mean_latency_ms:     float
    p95_latency_ms:      float
    cold_start_pct:      float
    cold_start_med_ms:   float
    throughput_rps:      float
    io_saved_ms:         float
    cache_utilization:   float
    scheduler_overhead_ms: float
    prediction_cpu:      float
    prediction_gpu:      float
    prediction_mem:      float



class RubixController:


    def __init__(self, cfg: Optional[RubixConfig] = None):
        self.cfg       = cfg or RubixConfig()
        self.configs   = build_default_configs(self.cfg)
        self.generator = WorkloadGenerator(base_rps=200.0)

        # Initialise modules
        print("[RubixController] Initialising Adaptive Scaling Engine …")
        self.scaler    = AdaptiveScalingEngine(self.cfg)

        print("[RubixController] Initialising Heterogeneous Resource Allocator …")
        self.allocator = HeterogeneousResourceAllocator(self.cfg, self.configs)

        print("[RubixController] Initialising State-Aware Scheduler …")
        self.scheduler = StateAwareScheduler(self.cfg, self.cfg.num_servers)

        print("[RubixController] Initialising Fast-Performant Runtime …")
        self.runtime   = FastPerformantRuntime(self.cfg, self.configs)

        self.metrics_log: List[TickMetrics] = []
        self._tick = 0
        print("[RubixController] All modules ready.\n")


    def _run_tick(self) -> TickMetrics:
        self._tick += 1
        t0 = time.perf_counter()

        # 1. Generate workload
        tasks = self.generator.generate(tick_s=self.cfg.sim_tick_s)

        # 2. Adaptive scaling cycle
        target_N, chosen_cfg, pred = self.scaler.run_scaling_cycle(
            available_configs       = self.configs,
            current_container_count = self.runtime.manager.pool_size(),
            new_tasks               = tasks,
        )

        # 3. Adjust runtime pool
        self.runtime.adjust_pool(target_N, chosen_cfg)

        # 4. Heterogeneous resource allocation
        assignments: List[Assignment] = self.allocator.allocate(tasks)
        util  = self.allocator.aggregate_utilization(assignments)
        waste = self.allocator.resource_waste(assignments)

        # 5. State-aware scheduling
        sched_result: SchedulingResult = self.scheduler.schedule(tasks)

        # 6. Execute tasks via fast-performant runtime
        model_sizes = [
            next((m for n, c, m in MODEL_CATALOGUE
                  if c == t.model_complexity), 0.3)
            for t in tasks
        ]
        exec_results: List[ExecutionResult] = self.runtime.execute_batch(
            tasks, model_sizes
        )

        # Update task latencies
        for task, result in zip(tasks, exec_results):
            task.execution_latency = result.total_latency

        # 7. Release completed tasks from scheduler
        for task in tasks:
            self.scheduler.release_task(task.task_id)

        # 8. Collect metrics
        lat_stats    = self.runtime.latency_stats()
        tp_stats     = self.runtime.throughput_stats()
        cold_stats   = self.runtime.cold_start_latency_stats()

        return TickMetrics(
            tick                  = self._tick,
            timestamp             = time.time(),
            n_tasks               = len(tasks),
            target_containers     = target_N,
            pool_size             = self.runtime.manager.pool_size(),
            warm_containers       = self.runtime.manager.warm_count(),
            resource_utilization  = util,
            resource_waste        = waste,
            mean_latency_ms       = lat_stats["mean_ms"],
            p95_latency_ms        = lat_stats["p95_ms"],
            cold_start_pct        = cold_stats["cold_start_pct"],
            cold_start_med_ms     = cold_stats["cold_median"],
            throughput_rps        = tp_stats["mean_tps"],
            io_saved_ms           = sched_result.io_latency_saved_ms,
            cache_utilization     = sched_result.cache_utilization,
            scheduler_overhead_ms = sched_result.overhead_ms,
            prediction_cpu        = float(pred[0]),
            prediction_gpu        = float(pred[1]),
            prediction_mem        = float(pred[2]),
        )


    def run(self, n_ticks: Optional[int] = None) -> List[TickMetrics]:

        if n_ticks is None:
            n_ticks = self.cfg.sim_duration_s // self.cfg.sim_tick_s

        print(f"[RubixController] Starting simulation: "
              f"{n_ticks} ticks × {self.cfg.sim_tick_s}s = "
              f"{n_ticks * self.cfg.sim_tick_s}s simulated time.\n")

        for i in range(n_ticks):
            m = self._run_tick()
            self.metrics_log.append(m)
            if (i + 1) % 20 == 0:
                print(
                    f"  Tick {m.tick:4d} | Tasks: {m.n_tasks:4d} | "
                    f"Pool: {m.pool_size:3d} (warm={m.warm_containers}) | "
                    f"Util: {m.resource_utilization:.2%} | "
                    f"Lat: {m.mean_latency_ms:.1f}ms | "
                    f"ColdPct: {m.cold_start_pct:.1%}"
                )

        print("\n[RubixController] Simulation complete.")
        return self.metrics_log

    def summary(self) -> Dict[str, float]:
        if not self.metrics_log:
            return {}
        m_arr = self.metrics_log

        def avg(attr: str) -> float:
            return float(np.mean([getattr(m, attr) for m in m_arr]))

        return {
            "avg_resource_utilization": avg("resource_utilization"),
            "avg_resource_waste":       avg("resource_waste"),
            "avg_mean_latency_ms":      avg("mean_latency_ms"),
            "avg_p95_latency_ms":       avg("p95_latency_ms"),
            "avg_cold_start_pct":       avg("cold_start_pct"),
            "avg_cold_start_med_ms":    avg("cold_start_med_ms"),
            "avg_throughput_rps":       avg("throughput_rps"),
            "avg_io_saved_ms":          avg("io_saved_ms"),
            "avg_cache_utilization":    avg("cache_utilization"),
            "jit_speedup_x":            self.runtime.jit_speedup(),
            "total_tasks":              sum(m.n_tasks for m in m_arr),
        }

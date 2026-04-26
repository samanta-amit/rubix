from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from rubix_config import (
    ContainerConfig, ResourceKind, ResourceVector, RubixConfig, TaskProfile
)



def estimate_demand(task: TaskProfile,
                    beta1: float = 0.6,
                    beta2: float = 0.4) -> ResourceVector:

    d_gpu = beta1 * task.model_complexity + beta2 * task.computational_intensity
    d_cpu = (1.0 - task.computational_intensity) * task.model_complexity + 0.1
    d_mem = task.input_data_size + task.model_complexity * 4.0

    return ResourceVector(
        cpu=round(max(d_cpu, 0.05) * 8, 2),   # scale to cores
        gpu=round(max(d_gpu, 0.0),      2),    # 0–1 GPU units
        mem=round(max(d_mem, 0.5),      2),    # GB
    )


@dataclass
class Assignment:
    task_id:      str
    config_id:    str
    utilization:  float
    latency_est:  float    # ms
    assigned:     bool = True



class HeterogeneousResourceAllocator:

    # Learned regression coefficients (β₁, β₂) for GPU demand estimation.
    BETA1: float = 0.6
    BETA2: float = 0.4

    def __init__(self, cfg: RubixConfig, configs: List[ContainerConfig]):
        self.cfg         = cfg
        self.configs     = configs          # heterogeneous container types
        self._usage: Dict[str, int] = {c.config_id: 0 for c in configs}

    def _utilization(self, demand: ResourceVector, config: ContainerConfig) -> float:

        cap = config.capacity
        dims = [
            min(1.0, demand.cpu / max(cap.cpu, 1e-9)),
            min(1.0, demand.gpu / max(cap.gpu, 1e-9)),
            min(1.0, demand.mem / max(cap.mem, 1e-9)),
        ]
        return float(np.mean(dims))

    def _latency_estimate(self, demand: ResourceVector,
                          config: ContainerConfig) -> float:
 
        spare_cpu = max(config.capacity.cpu - demand.cpu, 0.0)
        spare_gpu = max(config.capacity.gpu - demand.gpu, 0.0)
        base = self.cfg.max_latency_ms * 0.5   # baseline
        reduction = 20.0 * spare_cpu + 50.0 * spare_gpu
        return max(10.0, base - reduction)

    def allocate(self, tasks: List[TaskProfile]) -> List[Assignment]:

        # Refresh usage counters
        self._usage = {c.config_id: 0 for c in self.configs}
        assignments: List[Assignment] = []

        sorted_tasks = sorted(tasks,
                              key=lambda t: t.computational_intensity,
                              reverse=True)

        for task in sorted_tasks:
            # Estimate demand vector
            demand = estimate_demand(task, self.BETA1, self.BETA2)
            task.demand = demand   # update the profile in-place

            best_util, best_cfg, best_lat = -1.0, None, 1e9

            for cfg in self.configs:
                # Capacity constraint: check if this type still has capacity
                if self._usage[cfg.config_id] >= cfg.count:
                    continue

                # Feasibility: demand must not wildly exceed capacity
                if not (demand <= ResourceVector(
                        cpu=cfg.capacity.cpu * 2,
                        gpu=cfg.capacity.gpu * 2,
                        mem=cfg.capacity.mem * 2)):
                    continue

                util = self._utilization(demand, cfg)
                lat  = self._latency_estimate(demand, cfg)

                # Prefer high-GPU containers for GPU-intensive tasks
                if task.computational_intensity > 0.5 and cfg.kind == ResourceKind.GPU:
                    util *= 1.15   # bias factor

                # Latency constraint
                if lat > self.cfg.max_latency_ms:
                    continue

                if util > best_util:
                    best_util, best_cfg, best_lat = util, cfg, lat

            if best_cfg is not None:
                self._usage[best_cfg.config_id] += 1
                assignments.append(Assignment(
                    task_id     = task.task_id,
                    config_id   = best_cfg.config_id,
                    utilization = best_util,
                    latency_est = best_lat,
                    assigned    = True,
                ))
            else:
                # No feasible resource found → signal scaling engine
                assignments.append(Assignment(
                    task_id    = task.task_id,
                    config_id  = "",
                    utilization= 0.0,
                    latency_est= 1e9,
                    assigned   = False,
                ))

        return assignments


    def aggregate_utilization(self, assignments: List[Assignment]) -> float:

        total = sum(a.utilization for a in assignments if a.assigned)
        return total / max(len(assignments), 1)

    def resource_waste(self, assignments: List[Assignment]) -> float:

        return 1.0 - self.aggregate_utilization(assignments)

    def scale_out_needed(self, assignments: List[Assignment]) -> int:

        return sum(1 for a in assignments if not a.assigned)


def build_default_configs(cfg: RubixConfig) -> List[ContainerConfig]:

    return [
        ContainerConfig(
            config_id="cpu-small",
            capacity=ResourceVector(cpu=2.0,  gpu=0.0, mem=4.0),
            kind=ResourceKind.CPU,
            count=20,
        ),
        ContainerConfig(
            config_id="cpu-large",
            capacity=ResourceVector(cpu=8.0,  gpu=0.0, mem=16.0),
            kind=ResourceKind.CPU,
            count=10,
        ),
        ContainerConfig(
            config_id="gpu-standard",
            capacity=ResourceVector(cpu=4.0,  gpu=1.0, mem=12.0),
            kind=ResourceKind.GPU,
            count=cfg.num_servers * cfg.gpus_per_server,
        ),
        ContainerConfig(
            config_id="gpu-shared",
            capacity=ResourceVector(cpu=2.0,  gpu=0.5, mem=6.0),
            kind=ResourceKind.GPU,
            count=cfg.num_servers * cfg.gpus_per_server * 2,
        ),
    ]

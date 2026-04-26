from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional
import time


class TaskType(Enum):
    TRAINING  = "training"
    INFERENCE = "inference"


class ResourceKind(Enum):
    CPU = "cpu"
    GPU = "gpu"


class ContainerState(Enum):
    COLD  = "cold"
    WARM  = "warm"
    BUSY  = "busy"
    IDLE  = "idle"


@dataclass
class ResourceVector:

    cpu:  float = 0.0
    gpu:  float = 0.0
    mem:  float = 0.0   # GB

    def __le__(self, other: "ResourceVector") -> bool:
        return self.cpu <= other.cpu and self.gpu <= other.gpu and self.mem <= other.mem

    def __add__(self, other: "ResourceVector") -> "ResourceVector":
        return ResourceVector(self.cpu + other.cpu, self.gpu + other.gpu, self.mem + other.mem)

    def __sub__(self, other: "ResourceVector") -> "ResourceVector":
        return ResourceVector(self.cpu - other.cpu, self.gpu - other.gpu, self.mem - other.mem)

    def utilization(self, capacity: "ResourceVector") -> float:

        dims = [
            min(1.0, self.cpu / max(capacity.cpu, 1e-9)),
            min(1.0, self.gpu / max(capacity.gpu, 1e-9)),
            min(1.0, self.mem / max(capacity.mem, 1e-9)),
        ]
        return sum(dims) / len(dims)


@dataclass
class TaskProfile:

    task_id:              str
    task_type:            TaskType
    model_complexity:     float   # 0-1 normalised
    input_data_size:      float   # GB
    computational_intensity: float  # 0-1 normalised (high → GPU-heavy)
    demand:               ResourceVector = field(default_factory=ResourceVector)
    state_size:           float = 0.0   # GB of intermediate state
    execution_latency:    float = 0.0   # seconds (observed)
    invocation_time:      float = field(default_factory=time.time)


@dataclass
class ContainerConfig:

    config_id:  str
    capacity:   ResourceVector
    kind:       ResourceKind = ResourceKind.CPU
    count:      int = 1       # how many instances of this type are available


@dataclass
class Container:
    """A live container instance."""
    container_id:  str
    config:        ContainerConfig
    state:         ContainerState = ContainerState.COLD
    assigned_task: Optional[str] = None
    model_loaded:  Optional[str] = None   # name of the ML model currently in memory
    last_used:     float = field(default_factory=time.time)
    creation_time: float = field(default_factory=time.time)

    @property
    def is_available(self) -> bool:
        return self.state in (ContainerState.WARM, ContainerState.IDLE)


@dataclass
class WorkloadDemand:

    timestamp:  float
    cpu_demand: float
    gpu_demand: float
    mem_demand: float
    req_rate:   float   # requests per second



@dataclass
class RubixConfig:
    # Cluster
    num_servers:     int   = 10
    gpus_per_server: int   = 1

    # Container pool
    initial_pool_size:   int   = 5
    max_pool_size:       int   = 50
    warm_pool_target:    int   = 8

    # Scaling
    prediction_horizon:  int   = 60    # seconds ahead to predict
    prediction_interval: int   = 5     # seconds between scaling decisions
    confidence_alpha:    float = 0.90  # probability threshold for constraint (2)
    max_latency_ms:      float = 500.0 # Lmax in ms

    # LSTM  (lightweight defaults; scale up for production training)
    lstm_hidden:         int   = 32
    lstm_layers:         int   = 1
    lstm_window:         int   = 40    # history bins (each bin = 5 s)
    lstm_pred_bins:      int   = 20    # predict ~100 s ahead

    # Kalman filter
    kalman_Q:  float = 1e-5   # process noise
    kalman_R:  float = 1e-2   # measurement noise

    # State-aware scheduling
    max_tasks_per_cluster: int   = 20
    local_latency_ms:      float = 1.0
    remote_latency_ms:     float = 50.0

    # JIT / execution runtime
    jit_speedup_factor:    float = 0.5   # Lexec multiplied by this when JIT applied
    container_reuse_prob_lambda: float = 0.8  # λ in p_hit = 1-e^{-λP}
    lcontainer_ms:         float = 40.0  # container creation time ms
    lload_alpha:           float = 10.0  # ms per GB of model (Lload = alpha*|M|)

    # Evaluation
    sim_duration_s:        int   = 3600   # 1 hour simulation
    sim_tick_s:            int   = 5      # seconds per tick

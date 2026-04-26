from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy import linalg as sp_linalg

from rubix_config import RubixConfig, ResourceVector, TaskProfile


@dataclass
class DependencyEdge:
    src:         str    # task_id
    dst:         str    # task_id
    weight:      float  # |S_i ∩ S_j| (state overlap in GB) or access frequency
    state_key:   str    # key of shared state in the cache


class DependencyGraph:

    def __init__(self):
        self.vertices: Dict[str, TaskProfile] = {}
        self.edges:    List[DependencyEdge]   = []
        self._adj:     Dict[str, Dict[str, float]] = {}  # adjacency

    def add_task(self, task: TaskProfile) -> None:
        self.vertices[task.task_id] = task
        if task.task_id not in self._adj:
            self._adj[task.task_id] = {}

    def add_edge(self, src: str, dst: str, weight: float, state_key: str) -> None:
        if src not in self._adj:
            self._adj[src] = {}
        if dst not in self._adj:
            self._adj[dst] = {}
        self._adj[src][dst] = weight
        self._adj[dst][src] = weight   # undirected
        self.edges.append(DependencyEdge(src, dst, weight, state_key))

    def adjacency_matrix(self) -> Tuple[np.ndarray, List[str]]:

        nodes = list(self.vertices.keys())
        n     = len(nodes)
        idx   = {nid: i for i, nid in enumerate(nodes)}
        W     = np.zeros((n, n))
        for e in self.edges:
            if e.src in idx and e.dst in idx:
                i, j = idx[e.src], idx[e.dst]
                W[i, j] = e.weight
                W[j, i] = e.weight
        return W, nodes

    def remove_task(self, task_id: str) -> None:
        self.vertices.pop(task_id, None)
        self._adj.pop(task_id, None)
        for adj in self._adj.values():
            adj.pop(task_id, None)
        self.edges = [e for e in self.edges
                      if e.src != task_id and e.dst != task_id]


@dataclass
class CacheEntry:
    key:         str
    value_size:  float   # GB
    access_count: int = 0
    last_access: float = field(default_factory=time.time)


class StateCache:


    def __init__(self, capacity_gb: float = 32.0):
        self.capacity_gb = capacity_gb
        self._store: Dict[str, CacheEntry] = {}
        self._used_gb = 0.0

    @property
    def used_gb(self) -> float:
        return self._used_gb

    @property
    def free_gb(self) -> float:
        return self.capacity_gb - self._used_gb

    def put(self, key: str, size_gb: float) -> bool:

        if key in self._store:
            return True   # already cached

        if size_gb > self.free_gb:
            self._evict(size_gb)

        if size_gb <= self.free_gb:
            self._store[key] = CacheEntry(key=key, value_size=size_gb)
            self._used_gb += size_gb
            return True
        return False   # not enough space even after eviction

    def get(self, key: str) -> Optional[CacheEntry]:

        entry = self._store.get(key)
        if entry:
            entry.access_count += 1
            entry.last_access   = time.time()
        return entry

    def evict(self, key: str) -> None:
        entry = self._store.pop(key, None)
        if entry:
            self._used_gb -= entry.value_size

    def _evict(self, needed_gb: float) -> None:

        sorted_entries = sorted(self._store.values(), key=lambda e: e.last_access)
        for entry in sorted_entries:
            if needed_gb <= self.free_gb:
                break
            self.evict(entry.key)

    def utilization(self) -> float:
        return self._used_gb / max(self.capacity_gb, 1e-9)

    def __len__(self) -> int:
        return len(self._store)


class SpectralCoLocationPlanner:

    def __init__(self, cfg: RubixConfig):
        self.cfg = cfg

    def cluster(self,
                graph: DependencyGraph,
                n_clusters: int) -> Dict[str, int]:

        W, nodes = graph.adjacency_matrix()
        n = len(nodes)

        if n == 0:
            return {}
        if n == 1:
            return {nodes[0]: 0}
        if n < n_clusters:
            n_clusters = n

        # Degree matrix
        D_diag = W.sum(axis=1)
        D_mat  = np.diag(D_diag)
        L      = D_mat - W   # Laplacian

        # Eigen-decomposition (smallest eigenvalues)
        try:
            eigenvalues, eigenvectors = sp_linalg.eigh(L)
        except sp_linalg.LinAlgError:
            # Fallback: round-robin
            return {nid: i % n_clusters for i, nid in enumerate(nodes)}

        # Select m smallest non-zero eigenvectors
        eps = 1e-8
        nonzero_idx = np.where(eigenvalues > eps)[0]
        k = min(n_clusters, len(nonzero_idx))
        if k == 0:
            return {nid: i % n_clusters for i, nid in enumerate(nodes)}

        embedding = eigenvectors[:, nonzero_idx[:k]]   # (n, k)

        # K-means on the embedding (Lloyd's algorithm)
        labels = self._kmeans(embedding, k)
        return {nid: int(labels[i]) for i, nid in enumerate(nodes)}

    @staticmethod
    def _kmeans(X: np.ndarray, k: int, max_iter: int = 100) -> np.ndarray:

        rng = np.random.default_rng(42)
        n   = X.shape[0]
        # Initialise centroids with k-means++ style
        centroids = [X[rng.integers(n)]]
        for _ in range(k - 1):
            dists = np.array([min(np.linalg.norm(x - c) ** 2
                                  for c in centroids) for x in X])
            probs = dists / dists.sum()
            centroids.append(X[rng.choice(n, p=probs)])
        centroids = np.array(centroids)

        labels = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            # Assignment step
            dists  = np.linalg.norm(X[:, None] - centroids[None], axis=2)
            new_labels = dists.argmin(axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            # Update step
            for j in range(k):
                members = X[labels == j]
                if len(members) > 0:
                    centroids[j] = members.mean(axis=0)
        return labels


@dataclass
class SchedulingResult:
    cluster_assignment:  Dict[str, int]     # task_id → node_id
    io_latency_saved_ms: float
    cache_utilization:   float
    overhead_ms:         float


class StateAwareScheduler:


    def __init__(self, cfg: RubixConfig, num_nodes: int):
        self.cfg        = cfg
        self.num_nodes  = num_nodes
        self.graph      = DependencyGraph()
        self.cache      = StateCache(capacity_gb=num_nodes * 16.0)  # 16 GB/node
        self.planner    = SpectralCoLocationPlanner(cfg)
        self._node_load: Dict[int, List[str]] = {i: [] for i in range(num_nodes)}

    # ------------------------------------------------------------------
    # Phase 1: Dependency analysis
    # ------------------------------------------------------------------

    def register_tasks(self, tasks: List[TaskProfile]) -> None:

        for task in tasks:
            self.graph.add_task(task)

        # Infer edges: tasks of the same type (e.g., training) share gradients
        task_list = list(tasks)
        for i, t1 in enumerate(task_list):
            for t2 in task_list[i + 1:]:
                if t1.task_type == t2.task_type:
                    # Weight = approximate state overlap (heuristic)
                    overlap = min(t1.state_size, t2.state_size)
                    if overlap > 0.01:
                        key = f"state:{t1.task_id[:8]}:{t2.task_id[:8]}"
                        self.graph.add_edge(t1.task_id, t2.task_id,
                                            weight=overlap, state_key=key)
                        # Pre-warm cache
                        self.cache.put(key, overlap)

    # ------------------------------------------------------------------
    # Phase 2: Co-location planning
    # ------------------------------------------------------------------

    def _assign_clusters_to_nodes(
        self, cluster_map: Dict[str, int]
    ) -> Dict[str, int]:

        # Group tasks by cluster
        cluster_tasks: Dict[int, List[str]] = {}
        for tid, cid in cluster_map.items():
            cluster_tasks.setdefault(cid, []).append(tid)

        # Assign cluster → least-loaded node
        assignment: Dict[str, int] = {}
        for cid, tids in cluster_tasks.items():
            # Find node with most free capacity
            node = min(self._node_load.keys(),
                       key=lambda n: len(self._node_load[n]))

            # Enforce Mmax
            if len(self._node_load[node]) + len(tids) > self.cfg.max_tasks_per_cluster:
                # Spill to next node
                for n in sorted(self._node_load.keys(),
                                 key=lambda x: len(self._node_load[x])):
                    if len(self._node_load[n]) + len(tids) <= self.cfg.max_tasks_per_cluster:
                        node = n
                        break

            for tid in tids:
                assignment[tid] = node
                self._node_load[node].append(tid)

        return assignment



    def _compute_io_savings(self, node_assignment: Dict[str, int]) -> float:

        saved = 0.0
        for edge in self.graph.edges:
            n_src = node_assignment.get(edge.src)
            n_dst = node_assignment.get(edge.dst)
            if n_src is not None and n_dst is not None and n_src == n_dst:
                # Co-located: save (remote - local) per access
                saved += edge.weight * (
                    self.cfg.remote_latency_ms - self.cfg.local_latency_ms
                )
        return saved



    def schedule(self, tasks: List[TaskProfile]) -> SchedulingResult:

        t0 = time.perf_counter()

        # Phase 1
        self.register_tasks(tasks)

        # Phase 2
        n_clusters = max(1, min(self.num_nodes, len(tasks) // 3 + 1))
        cluster_map = self.planner.cluster(self.graph, n_clusters)
        node_assignment = self._assign_clusters_to_nodes(cluster_map)

        # Phase 3: store states for co-located tasks
        for task in tasks:
            if task.state_size > 0:
                self.cache.put(f"state:{task.task_id}", task.state_size)

        io_saved  = self._compute_io_savings(node_assignment)
        overhead  = (time.perf_counter() - t0) * 1000   # ms

        return SchedulingResult(
            cluster_assignment  = node_assignment,
            io_latency_saved_ms = io_saved,
            cache_utilization   = self.cache.utilization(),
            overhead_ms         = overhead,
        )

    def release_task(self, task_id: str) -> None:

        for node_tasks in self._node_load.values():
            if task_id in node_tasks:
                node_tasks.remove(task_id)
        self.graph.remove_task(task_id)
        self.cache.evict(f"state:{task_id}")

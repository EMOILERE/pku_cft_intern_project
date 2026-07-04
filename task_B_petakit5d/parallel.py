"""Tile 级并行调度器：复刻 PetaKit5D "generic computing framework" 骨架。

设计要点：
- Job DAG（拓扑序保证 upstream 先于 downstream）
- Worker pool（线程；PetaKit5D 用 SLURM/local pool，这里用 ThreadPoolExecutor 演示）
- 自动重试：模拟磁盘 IO 瞬时错误
- 记录每个 job 的 (start, end, worker)，供 Gantt 图

刻意保留成"骨架"，用户可以往里插自己的算子。
"""
from __future__ import annotations

import time
import threading
from concurrent.futures import ThreadPoolExecutor, Future
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


@dataclass
class Job:
    name: str
    fn: Callable                 # 无参 callable
    upstream: List[str] = field(default_factory=list)
    max_retries: int = 2
    # 运行时状态
    status: str = "pending"      # pending / running / done / failed
    start: Optional[float] = None
    end: Optional[float] = None
    worker: Optional[int] = None
    result: object = None
    error: Optional[str] = None


class Scheduler:
    def __init__(self, n_workers: int = 4):
        self.n_workers = n_workers
        self.jobs: Dict[str, Job] = {}

    def add(self, job: Job) -> None:
        self.jobs[job.name] = job

    def _ready(self) -> List[str]:
        ready = []
        for name, j in self.jobs.items():
            if j.status != "pending":
                continue
            if all(self.jobs[u].status == "done" for u in j.upstream):
                ready.append(name)
        return ready

    def run(self, verbose=False):
        t0 = time.perf_counter()
        n_active = 0
        futures: Dict[Future, Job] = {}
        pool = ThreadPoolExecutor(max_workers=self.n_workers)
        # 简易 worker-id 分配
        worker_counter = {"i": 0}
        wid_lock = threading.Lock()

        def wrap(job: Job):
            with wid_lock:
                worker_counter["i"] = (worker_counter["i"] + 1) % self.n_workers
                job.worker = worker_counter["i"]
            job.start = time.perf_counter() - t0
            last_err = None
            for attempt in range(job.max_retries + 1):
                try:
                    job.result = job.fn()
                    job.status = "done"
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    if verbose:
                        print(f"    [{job.name}] retry {attempt+1}: {e}")
                    time.sleep(0.02 * (attempt + 1))
            if last_err is not None:
                job.status = "failed"; job.error = str(last_err)
            job.end = time.perf_counter() - t0
            return job

        while any(j.status in ("pending", "running") for j in self.jobs.values()):
            for name in self._ready():
                j = self.jobs[name]; j.status = "running"
                fut = pool.submit(wrap, j); futures[fut] = j
            # 收一个已完成的
            done_futs = [f for f in list(futures) if f.done()]
            if not done_futs:
                time.sleep(0.005); continue
            for f in done_futs:
                del futures[f]
        pool.shutdown()
        total = time.perf_counter() - t0
        return total

    def stats(self) -> dict:
        n = len(self.jobs)
        n_done = sum(1 for j in self.jobs.values() if j.status == "done")
        n_fail = sum(1 for j in self.jobs.values() if j.status == "failed")
        durations = [(j.end - j.start) for j in self.jobs.values()
                     if j.start is not None and j.end is not None]
        return {"total_jobs": n, "done": n_done, "failed": n_fail,
                "total_wall": max(j.end for j in self.jobs.values()
                                  if j.end is not None),
                "sum_serial": sum(durations),
                "speedup": sum(durations) / max([j.end for j in self.jobs.values()
                                                if j.end is not None]),
                }


def gantt_chart(scheduler: Scheduler, out_path):
    """画 worker Gantt 图。"""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, max(3, scheduler.n_workers * 0.5)))
    colors = plt.get_cmap("tab10").colors
    stage_colors = {}
    for j in scheduler.jobs.values():
        if j.start is None or j.end is None:
            continue
        stage = j.name.split("_")[0]
        c = stage_colors.setdefault(stage, colors[len(stage_colors) % 10])
        ax.barh(j.worker, j.end - j.start, left=j.start, height=0.7,
                color=c, edgecolor="k", linewidth=0.3)
    ax.set_yticks(range(scheduler.n_workers))
    ax.set_yticklabels([f"worker {i}" for i in range(scheduler.n_workers)])
    ax.set_xlabel("time (s, 相对开始)")
    ax.set_title(f"Worker Gantt · {len(scheduler.jobs)} jobs on "
                 f"{scheduler.n_workers} workers")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in stage_colors.values()]
    ax.legend(handles, list(stage_colors.keys()), loc="upper right",
              fontsize=8, ncol=len(stage_colors))
    fig.tight_layout(); fig.savefig(out_path, dpi=120)
    import matplotlib.pyplot as _plt; _plt.close(fig)

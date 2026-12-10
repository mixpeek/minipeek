"""miniray's ray.train: the subset of Ray Train the training lifecycle uses, run in this process (one thread per
worker). The contract is tests/test_miniray_train_tune_contract.py, which also passes on real Ray (RAY_REAL=1).

- A trainer (DataParallelTrainer, torch.TorchTrainer) runs train_loop_per_worker on ScalingConfig.num_workers
  threads, each with a disjoint shard of every dataset (get_dataset_shard), and .fit() returns a Result: metrics
  (rank 0's last report), checkpoint (the latest), best_checkpoints (by CheckpointConfig's score), metrics_dataframe
  (every report) and path.
- train.report(metrics, checkpoint=) persists the checkpoint under RunConfig.storage_path/name, as Ray does.
- A failure restarts every worker from the latest checkpoint (train.get_checkpoint) up to FailureConfig.max_failures;
  past that, fit raises TrainingFailedError with the loop's exception as its cause.

Not copied: GPUs, several nodes, process isolation between workers, and the barrier Ray's report keeps between
workers (each worker here reports on its own; Result reads rank 0).
"""
from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

_LOCAL = threading.local()


# ---- configs -------------------------------------------------------------------------------------------------------

@dataclass
class ScalingConfig:
    num_workers: int = 1
    use_gpu: bool = False
    resources_per_worker: dict | None = None
    trainer_resources: dict | None = None
    placement_strategy: str = "PACK"
    accelerator_type: str | None = None


@dataclass
class CheckpointConfig:
    num_to_keep: int | None = None
    checkpoint_score_attribute: str | None = None
    checkpoint_score_order: str = "max"
    checkpoint_frequency: int = 0
    checkpoint_at_end: bool | None = None


@dataclass
class FailureConfig:
    max_failures: int = 0
    fail_fast: bool = False


@dataclass
class RunConfig:
    name: str | None = None
    storage_path: str | None = None
    checkpoint_config: CheckpointConfig | None = None
    failure_config: FailureConfig | None = None
    stop: Any = None
    callbacks: list | None = None
    verbose: int | None = None
    log_to_file: bool = False
    sync_config: Any = None
    storage_filesystem: Any = None
    progress_reporter: Any = None


def _storage(rc: RunConfig | None) -> str:
    return os.path.abspath(os.path.expanduser((rc and rc.storage_path) or "~/ray_results"))


# ---- checkpoints ---------------------------------------------------------------------------------------------------

class Checkpoint:
    """A directory of files. from_directory keeps the path; report copies it into the run's storage."""

    def __init__(self, path: str, filesystem=None):
        self.path = os.fspath(path)
        self.filesystem = filesystem

    @classmethod
    def from_directory(cls, path) -> "Checkpoint":
        return cls(os.path.abspath(os.fspath(path)))

    def to_directory(self, path=None) -> str:
        dest = os.fspath(path) if path else tempfile.mkdtemp(prefix="checkpoint_")
        shutil.copytree(self.path, dest, dirs_exist_ok=True)
        return dest

    @contextlib.contextmanager
    def as_directory(self):
        yield self.path

    def get_metadata(self) -> dict:
        return {}

    def __repr__(self):
        return f"Checkpoint(filesystem=local, path={self.path})"


def _persist(ckpts: list[Checkpoint], dest: str) -> Checkpoint:
    os.makedirs(dest, exist_ok=True)
    for c in ckpts:
        shutil.copytree(c.path, dest, dirs_exist_ok=True)
    return Checkpoint(dest)


# ---- the per-worker context ----------------------------------------------------------------------------------------

class TrainContext:
    def __init__(self, rank: int = 0, world_size: int = 1, run: "_Run | None" = None, trial=None):
        self._rank, self._world, self._run, self._trial = rank, world_size, run, trial

    def get_world_rank(self) -> int:
        return self._rank

    def get_world_size(self) -> int:
        return self._world

    def get_local_rank(self) -> int:
        return self._rank

    def get_local_world_size(self) -> int:
        return self._world

    def get_node_rank(self) -> int:
        return 0

    def get_experiment_name(self) -> str:
        return (self._run and self._run.name) or (self._trial and self._trial.experiment) or ""

    def get_trial_name(self) -> str:
        return (self._trial and self._trial.name) or (self._run and self._run.trial_name) or ""

    def get_trial_id(self) -> str:
        return (self._trial and self._trial.trial_id) or (self._run and self._run.trial_id) or ""

    def get_trial_dir(self) -> str:
        return (self._trial and self._trial.path) or (self._run and self._run.path) or ""

    def get_storage(self):
        return None


def get_context() -> TrainContext:
    return getattr(_LOCAL, "ctx", None) or TrainContext()


def get_dataset_shard(name: str = "train"):
    run = getattr(_LOCAL, "run", None)
    if run is None or name not in run.shards:
        raise KeyError(f"no dataset named '{name}' was given to the trainer")
    return run.shards[name][get_context().get_world_rank()]


def get_checkpoint() -> Checkpoint | None:
    return getattr(_LOCAL, "restore", None)


class _Stop(BaseException):
    """Raised inside a loop when a scheduler or stop rule ends the trial (BaseException: a loop's `except Exception`
    must not swallow it)."""


def report(metrics: dict, checkpoint: Checkpoint | None = None, **kw) -> None:
    sink = getattr(_LOCAL, "sink", None)
    if sink is None:
        raise RuntimeError("train.report / tune.report is called from inside a training loop or a trainable")
    sink(dict(metrics), checkpoint)


# ---- a run: workers, reports, checkpoints, retries -----------------------------------------------------------------

class TrainingFailedError(RuntimeError):
    pass


@dataclass
class Result:
    metrics: dict | None
    checkpoint: Checkpoint | None
    error: BaseException | None = None
    path: str | None = None
    metrics_dataframe: Any = None
    best_checkpoints: list = field(default_factory=list)
    config: dict | None = None
    _items: list = field(default_factory=list, repr=False)

    @property
    def filesystem(self):
        return None


class _Run:
    """One trainer run (or one Tune trial's run): the reports in order, the checkpoints kept, the stop rules."""

    def __init__(self, path: str, name: str, ckpt_cfg: CheckpointConfig | None, on_report: Callable | None = None):
        self.path, self.name = path, name
        self.trial_id, self.trial_name = uuid.uuid4().hex[:5], os.path.basename(path)
        os.makedirs(path, exist_ok=True)
        self.cfg = ckpt_cfg or CheckpointConfig()
        self.history: list[dict] = []
        self.ckpts: list[tuple[Checkpoint, dict]] = []
        self.latest: Checkpoint | None = None
        self.shards: dict = {}
        self.on_report = on_report
        self.t0 = time.time()
        self.lock = threading.Lock()
        self.pending: dict[int, list[Checkpoint]] = {}
        self.stopped = False
        self.saved = 0

    def sink_for(self, rank: int, world: int) -> Callable:
        counter = {"n": 0}

        def sink(metrics: dict, ckpt: Checkpoint | None):
            if self.stopped:
                raise _Stop()
            i = counter["n"]
            counter["n"] += 1
            with self.lock:
                if ckpt is not None:
                    self.pending.setdefault(i, []).append(ckpt)
                if rank != 0:
                    return
                saved = None
                if self.pending.get(i):
                    # numbered by checkpoints ever saved, not kept: pruning must not hand a kept one's folder out again
                    saved = _persist(self.pending.pop(i), os.path.join(self.path, f"checkpoint_{self.saved:06d}"))
                    self.saved += 1
                row = {**metrics, "training_iteration": len(self.history) + 1, "timestamp": int(time.time()),
                       "time_total_s": round(time.time() - self.t0, 3), "trial_id": self.trial_id, "done": False}
                self.history.append(row)
                if saved is not None:
                    self.latest = saved
                    self.ckpts.append((saved, row))
                    self._prune()
                with open(os.path.join(self.path, "result.json"), "a") as f:
                    import json

                    f.write(json.dumps(row, default=str) + "\n")
            if self.on_report is not None and self.on_report(row, self.latest if saved is not None else None):
                self.stopped = True
                raise _Stop()
        return sink

    def _prune(self) -> None:
        n, attr = self.cfg.num_to_keep, self.cfg.checkpoint_score_attribute
        if not n or len(self.ckpts) <= n:
            return
        if attr:
            sign = 1 if self.cfg.checkpoint_score_order == "max" else -1
            ranked = sorted(self.ckpts, key=lambda cm: sign * float(cm[1].get(attr, float("-inf") * sign)), reverse=True)
        else:
            ranked = sorted(self.ckpts, key=lambda cm: cm[1]["training_iteration"], reverse=True)
        keep = {id(c) for c, _ in ranked[:n]} | ({id(self.latest)} if self.latest else set())
        for c, _ in self.ckpts:
            if id(c) not in keep:
                shutil.rmtree(c.path, ignore_errors=True)
        self.ckpts = [cm for cm in self.ckpts if id(cm[0]) in keep]

    def best(self) -> list:
        n, attr = self.cfg.num_to_keep, self.cfg.checkpoint_score_attribute
        items = list(self.ckpts)
        if attr:
            sign = 1 if self.cfg.checkpoint_score_order == "max" else -1
            items = sorted(items, key=lambda cm: sign * float(cm[1].get(attr, 0)), reverse=True)[: n or None]
        elif n:
            items = items[-n:]
        return items

    def result(self, error=None, config=None) -> Result:
        import pandas as pd

        last = dict(self.history[-1]) if self.history else {}
        return Result(metrics=last or None, checkpoint=self.latest, error=error, path=self.path,
                      metrics_dataframe=pd.DataFrame(self.history), best_checkpoints=self.best(), config=config)


def _split(ds, n: int) -> list:
    from ray import data as rd

    df = ds._run() if hasattr(ds, "_run") else ds.to_pandas()
    size, extra = divmod(len(df), n)
    out, start = [], 0
    for i in range(n):
        end = start + size + (1 if i < extra else 0)
        out.append(_Shard(rd.from_pandas(df.iloc[start:end].reset_index(drop=True))))
        start = end
    return out


class _Shard:
    """A worker's part of a dataset, as Ray's DataIterator offers it."""

    def __init__(self, ds):
        self._ds = ds

    def iter_rows(self):
        return self._ds.iter_rows()

    def iter_batches(self, **kw):
        return self._ds.iter_batches(**kw)

    def iter_torch_batches(self, *, batch_size: int | None = 256, dtypes=None, device=None, **kw):
        import torch

        for b in self._ds.iter_batches(batch_size=batch_size, batch_format="numpy"):
            yield {k: torch.as_tensor(v) for k, v in b.items()}

    def materialize(self):
        return self._ds.materialize()

    def count(self) -> int:
        return self._ds.count()


def _call(loop: Callable, config: dict | None):
    import inspect

    try:
        takes = len(inspect.signature(loop).parameters) > 0
    except (TypeError, ValueError):
        takes = True
    return loop(config or {}) if takes else loop()


def run_workers(loop: Callable, config: dict | None, scaling: ScalingConfig | None, datasets: dict | None,
                run: _Run, failure: FailureConfig | None, trial=None) -> None:
    """The workers of one run, restarted from the latest checkpoint after a failure up to max_failures."""
    world = max(1, int((scaling or ScalingConfig()).num_workers or 1))
    run.shards = {k: _split(v, world) for k, v in (datasets or {}).items()}
    allowed = (failure or FailureConfig()).max_failures
    failures = 0
    while True:
        errors: list[BaseException] = []
        stop = threading.Event()

        def work(rank: int, restore=run.latest):
            _LOCAL.ctx, _LOCAL.run, _LOCAL.restore = TrainContext(rank, world, run, trial), run, restore
            _LOCAL.sink = run.sink_for(rank, world)
            try:
                _call(loop, config)
            except _Stop:
                stop.set()
            except BaseException as e:  # noqa: BLE001 - every worker's failure fails the attempt
                errors.append(e)
            finally:
                _LOCAL.ctx = _LOCAL.run = _LOCAL.restore = _LOCAL.sink = None
        threads = [threading.Thread(target=work, args=(r,), name=f"miniray-train-{r}") for r in range(world)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if stop.is_set() or run.stopped:
            raise _Stop()
        if not errors:
            return
        failures += 1
        if allowed == -1 or failures <= allowed:
            run.pending.clear()
            continue
        raise errors[0]


class DataParallelTrainer:
    """Ray's DataParallelTrainer: train_loop_per_worker on num_workers workers, each with its shards."""

    _name = "DataParallelTrainer"

    def __init__(self, train_loop_per_worker: Callable, *, train_loop_config: dict | None = None,
                 backend_config=None, scaling_config: ScalingConfig | None = None, run_config: RunConfig | None = None,
                 datasets: dict | None = None, dataset_config=None, resume_from_checkpoint: Checkpoint | None = None,
                 metadata: dict | None = None, **kw):
        self.train_loop_per_worker = train_loop_per_worker
        self.train_loop_config = dict(train_loop_config or {})
        self.scaling_config = scaling_config or ScalingConfig()
        self.run_config = run_config or RunConfig()
        self.datasets = datasets or {}
        self.resume_from_checkpoint = resume_from_checkpoint

    def _with(self, overrides: dict) -> "DataParallelTrainer":
        """This trainer with a Tune trial's config merged in (param_space keys are the trainer's arguments)."""
        import copy

        t = copy.copy(self)
        for k, v in (overrides or {}).items():
            if k == "train_loop_config":
                t.train_loop_config = {**self.train_loop_config, **v}
            elif k == "scaling_config" and isinstance(v, dict):
                t.scaling_config = ScalingConfig(**{**self.scaling_config.__dict__, **v})
            else:
                setattr(t, k, v)
        return t

    def _execute(self, run: _Run, trial=None) -> None:
        if self.resume_from_checkpoint is not None and run.latest is None:
            run.latest = self.resume_from_checkpoint
        run_workers(self.train_loop_per_worker, self.train_loop_config, self.scaling_config, self.datasets, run,
                    self.run_config.failure_config, trial)

    def fit(self) -> Result:
        rc = self.run_config
        name = rc.name or f"{self._name}_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
        uid = uuid.uuid4().hex[:5]
        path = os.path.join(_storage(rc), name, f"{self._name}_{uid}_00000_0_{time.strftime('%Y-%m-%d_%H-%M-%S')}")
        run = _Run(path, name, rc.checkpoint_config)
        try:
            self._execute(run)
        except _Stop:
            pass
        except BaseException as e:  # noqa: BLE001
            raise TrainingFailedError(
                "The Ray Train run failed. Please inspect the previous error messages for a cause.") from e
        return run.result(config={"train_loop_config": self.train_loop_config})

    @classmethod
    def can_restore(cls, path) -> bool:
        return False


from . import base_trainer, data_parallel_trainer, torch  # noqa: E402,F401

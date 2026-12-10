"""miniray's ray.tune: the subset of Ray Tune the training lifecycle uses, in this process. The contract is
tests/test_miniray_train_tune_contract.py, which also passes on real Ray (RAY_REAL=1).

- Tuner(trainable, param_space=, tune_config=TuneConfig(...), run_config=RunConfig(...)).fit() -> ResultGrid. The
  trainable is a function of its config that calls tune.report, or a trainer (DataParallelTrainer, TorchTrainer),
  whose param_space keys are its own arguments (train_loop_config, ...).
- Search spaces: grid_search (every combination, times num_samples), choice, uniform, quniform, loguniform, randint,
  sample_from. Nested dicts resolve the same way.
- Early stopping: schedulers.ASHAScheduler (Ray's asynchronous successive halving, its cutoff rule) and
  RunConfig.stop (a dict of metric thresholds, or a function of (trial_id, result)).
- A trial that raises is recorded (ResultGrid.errors) and the others finish; FailureConfig.max_failures retries it.
- Trials run on at most max_concurrent_trials threads, and never more than MINIPEEK_THREADS (default 4): the machine
  is shared.
"""
from __future__ import annotations

import concurrent.futures as _cf
import itertools
import math
import os
import random
import time
import uuid
from typing import Any, Callable

from ..train import (Checkpoint, CheckpointConfig, FailureConfig, Result, RunConfig, _call, _LOCAL, _Run, _Stop,  # noqa: F401
                     _storage, TrainContext, get_checkpoint, report)
from . import schedulers, search  # noqa: F401
from .schedulers import FIFOScheduler


class TuneError(RuntimeError):
    pass


# ---- search spaces -------------------------------------------------------------------------------------------------

class Domain:
    def sample(self, rng: random.Random):
        raise NotImplementedError


class _Choice(Domain):
    def __init__(self, categories):
        self.categories = list(categories)

    def sample(self, rng):
        return rng.choice(self.categories)


class _Uniform(Domain):
    def __init__(self, lo, hi, q=None):
        self.lo, self.hi, self.q = lo, hi, q

    def sample(self, rng):
        v = rng.uniform(self.lo, self.hi)
        return round(v / self.q) * self.q if self.q else v


class _LogUniform(Domain):
    def __init__(self, lo, hi, base=10):
        self.lo, self.hi, self.base = lo, hi, base

    def sample(self, rng):
        return self.base ** rng.uniform(math.log(self.lo, self.base), math.log(self.hi, self.base))


class _RandInt(Domain):
    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi

    def sample(self, rng):
        return rng.randrange(self.lo, self.hi)  # upper bound exclusive, as Ray's


class _SampleFrom(Domain):
    def __init__(self, fn):
        self.fn = fn

    def sample(self, rng, spec=None):
        return self.fn(spec)


def choice(categories):
    return _Choice(categories)


def uniform(lower, upper):
    return _Uniform(lower, upper)


def quniform(lower, upper, q):
    return _Uniform(lower, upper, q)


def loguniform(lower, upper, base=10):
    return _LogUniform(lower, upper, base)


def randint(lower, upper):
    return _RandInt(lower, upper)


def sample_from(fn):
    return _SampleFrom(fn)


def grid_search(values):
    return {"grid_search": list(values)}


def _grids(space, path=()):
    if isinstance(space, dict):
        if set(space) == {"grid_search"}:
            return [(path, space["grid_search"])]
        return [g for k, v in space.items() for g in _grids(v, path + (k,))]
    return []


def _resolve(space, picks: dict, rng: random.Random, path=()):
    if isinstance(space, dict):
        if set(space) == {"grid_search"}:
            return picks[path]
        return {k: _resolve(v, picks, rng, path + (k,)) for k, v in space.items()}
    if isinstance(space, _SampleFrom):
        return space.sample(rng)
    if isinstance(space, Domain):
        return space.sample(rng)
    return space


def variants(space: dict, num_samples: int, seed: int | None = None) -> list[dict]:
    """Every grid combination, num_samples times, with the random domains sampled in each (Ray's order: the first
    grid key varies fastest)."""
    rng = random.Random(seed)
    grids = _grids(space or {})
    keys = [p for p, _ in grids]
    combos = list(itertools.product(*[vals for _, vals in reversed(grids)])) if grids else [()]
    out = []
    for _ in range(max(1, num_samples)):
        for combo in combos:
            out.append(_resolve(space or {}, dict(zip(reversed(keys), combo)), rng))
    return out


# ---- configs and results -------------------------------------------------------------------------------------------

class TuneConfig:
    def __init__(self, metric: str | None = None, mode: str | None = None, num_samples: int = 1,
                 max_concurrent_trials: int | None = None, scheduler=None, search_alg=None, time_budget_s=None,
                 reuse_actors: bool = False, trial_name_creator=None, trial_dirname_creator=None, **kw):
        self.metric, self.mode, self.num_samples = metric, mode, num_samples
        self.max_concurrent_trials, self.scheduler, self.search_alg = max_concurrent_trials, scheduler, search_alg
        self.time_budget_s, self.trial_name_creator = time_budget_s, trial_name_creator
        self.seed = kw.get("seed")


class ResultGrid:
    def __init__(self, results: list[Result], metric: str | None, mode: str | None, path: str):
        self._results, self._metric, self._mode, self.experiment_path = results, metric, mode, path

    def __len__(self):
        return len(self._results)

    def __getitem__(self, i):
        return self._results[i]

    def __iter__(self):
        return iter(self._results)

    @property
    def errors(self) -> list:
        return [r.error for r in self._results if r.error is not None]

    @property
    def num_errors(self) -> int:
        return len(self.errors)

    @property
    def num_terminated(self) -> int:
        return len(self._results) - self.num_errors

    def get_best_result(self, metric: str | None = None, mode: str | None = None, scope: str = "last",
                        filter_nan_and_inf: bool = True) -> Result:
        metric, mode = metric or self._metric, mode or self._mode
        if not metric or not mode:
            raise ValueError("get_best_result needs metric and mode, here or in TuneConfig")
        sign = 1 if mode == "max" else -1

        def value(r: Result):
            if scope == "last":
                v = (r.metrics or {}).get(metric)
            else:
                vals = [row.get(metric) for row in (r._items or []) if row.get(metric) is not None]
                v = (max if (scope == "all" and mode == "max") or scope == "all-max" else min)(vals) if vals else None
            if v is None or (filter_nan_and_inf and (isinstance(v, float) and (math.isnan(v) or math.isinf(v)))):
                return None
            return v
        ok = [(value(r), r) for r in self._results if r.error is None and value(r) is not None]
        if not ok:
            raise RuntimeError(f"no trial reported {metric}")
        return max(ok, key=lambda vr: sign * vr[0])[1]

    def get_dataframe(self, filter_metric: str | None = None, filter_mode: str | None = None):
        import pandas as pd

        rows = []
        for r in self._results:
            row = dict(r.metrics or {})
            for k, v in _flatten(r.config or {}).items():
                row[f"config/{k}"] = v
            row["logdir"] = r.path
            rows.append(row)
        return pd.DataFrame(rows)


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "/"))
        else:
            out[key] = v
    return out


# ---- trials --------------------------------------------------------------------------------------------------------

class _Trial:
    def __init__(self, i: int, config: dict, experiment: str, root: str, trainable_name: str):
        self.trial_id = f"{uuid.uuid4().hex[:5]}_{i:05d}"
        self.name = f"{trainable_name}_{self.trial_id}"
        self.config, self.experiment = config, experiment
        self.path = os.path.join(root, f"{self.name}_{i}_{time.strftime('%Y-%m-%d_%H-%M-%S')}")


def _stop_rule(stop, trial_id: str, result: dict) -> bool:
    if stop is None:
        return False
    if callable(stop):
        return bool(stop(trial_id, result))
    return any(k in result and result[k] is not None and result[k] >= v for k, v in stop.items())


class Tuner:
    def __init__(self, trainable=None, *, param_space: dict | None = None, tune_config: TuneConfig | None = None,
                 run_config: RunConfig | None = None, **kw):
        self.trainable = trainable
        self.param_space = param_space or {}
        self.tune_config = tune_config or TuneConfig()
        self.run_config = run_config or getattr(trainable, "run_config", None) or RunConfig()

    @classmethod
    def restore(cls, path, trainable=None, **kw):
        raise NotImplementedError("miniray does not restore a Tune experiment from storage")

    @classmethod
    def can_restore(cls, path) -> bool:
        return False

    def fit(self) -> ResultGrid:
        tc, rc = self.tune_config, self.run_config
        sched = tc.scheduler or FIFOScheduler()
        if hasattr(sched, "set_search_properties"):
            sched.set_search_properties(tc.metric, tc.mode)
        tname = getattr(self.trainable, "_name", None) or getattr(self.trainable, "__name__", "trainable")
        experiment = rc.name or f"{tname}_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
        root = os.path.join(_storage(rc), experiment)
        os.makedirs(root, exist_ok=True)
        configs = variants(self.param_space, tc.num_samples, getattr(tc, "seed", None))
        trials = [_Trial(i, c, experiment, root, tname) for i, c in enumerate(configs)]
        cap = int(os.environ.get("MINIPEEK_THREADS") or 4)
        width = max(1, min(tc.max_concurrent_trials or cap, cap, len(trials)))
        with _cf.ThreadPoolExecutor(max_workers=width, thread_name_prefix="miniray-tune") as pool:
            results = list(pool.map(lambda t: self._run_trial(t, sched), trials))
        return ResultGrid(results, tc.metric, tc.mode, root)

    def _run_trial(self, trial: _Trial, sched) -> Result:
        rc = self.run_config
        failure = rc.failure_config or FailureConfig()
        ckpt_cfg = rc.checkpoint_config or CheckpointConfig()

        def on_report(row: dict, ckpt) -> bool:
            if _stop_rule(rc.stop, trial.trial_id, row):
                return True
            return sched.on_trial_result(trial.trial_id, row) == "STOP"

        run = _Run(trial.path, trial.experiment, ckpt_cfg, on_report)
        run.trial_id, run.trial_name = trial.trial_id, trial.name
        error = None
        if hasattr(self.trainable, "_with"):  # a trainer: the trial's config is its arguments
            trainer = self.trainable._with(trial.config)
            try:
                trainer._execute(run, trial)
            except _Stop:
                pass
            except BaseException as e:  # noqa: BLE001 - a failed trial is recorded, the others go on
                error = TuneError(f"Trial {trial.name} failed: {e!r}")
                error.__cause__ = e
        else:
            attempts = 0
            while True:
                _LOCAL.ctx, _LOCAL.run, _LOCAL.restore = TrainContext(0, 1, run, trial), run, run.latest
                _LOCAL.sink = run.sink_for(0, 1)
                try:
                    _call(self.trainable, trial.config)
                    break
                except _Stop:
                    break
                except BaseException as e:  # noqa: BLE001
                    attempts += 1
                    if failure.max_failures == -1 or attempts <= failure.max_failures:
                        continue
                    error = TuneError(f"Trial {trial.name} failed: {e!r}")
                    error.__cause__ = e
                    break
                finally:
                    _LOCAL.ctx = _LOCAL.run = _LOCAL.restore = _LOCAL.sink = None
        sched.on_trial_complete(trial.trial_id)
        res = run.result(error=error, config=trial.config)
        res._items = list(run.history)
        return res


def with_parameters(trainable: Callable, **kwargs) -> Callable:
    def wrapped(config):
        return trainable(config, **kwargs)
    wrapped.__name__ = getattr(trainable, "__name__", "trainable")
    return wrapped


def with_resources(trainable, resources):
    return trainable


def get_context() -> TrainContext:
    from ..train import get_context as g

    return g()

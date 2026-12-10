"""miniray's ray.tune.schedulers: FIFO (never stops a trial) and ASHA (Ray's asynchronous successive halving: at each
rung, a trial below the top 1/reduction_factor of the results already recorded at that rung stops)."""
from __future__ import annotations

import math
import threading

import numpy as np


class FIFOScheduler:
    def set_search_properties(self, metric, mode):
        return True

    def on_trial_result(self, trial_id: str, result: dict) -> str:
        return "CONTINUE"

    def on_trial_complete(self, trial_id: str) -> None:
        pass


class AsyncHyperBandScheduler(FIFOScheduler):
    def __init__(self, time_attr: str = "training_iteration", metric: str | None = None, mode: str | None = None,
                 max_t: int = 100, grace_period: int = 1, reduction_factor: float = 4, brackets: int = 1,
                 stop_last_trials: bool = True):
        self.time_attr, self.metric, self.mode = time_attr, metric, mode
        self.max_t, self.grace, self.rf, self.stop_last = max_t, grace_period, reduction_factor, stop_last_trials
        n = int(math.log(max_t / grace_period) / math.log(reduction_factor) + 1)
        self.rungs = [(grace_period * reduction_factor ** k, {}) for k in reversed(range(n))]
        self.lock = threading.Lock()

    def set_search_properties(self, metric, mode):
        self.metric = self.metric or metric
        self.mode = self.mode or mode
        return True

    def on_trial_result(self, trial_id: str, result: dict) -> str:
        t, v = result.get(self.time_attr), result.get(self.metric)
        if t is None or v is None:
            return "CONTINUE"
        v = v if self.mode != "min" else -v
        action = "CONTINUE"
        with self.lock:
            for milestone, recorded in self.rungs:
                if t < milestone or trial_id in recorded:
                    continue
                if recorded:
                    cutoff = np.nanpercentile(list(recorded.values()), (1 - 1 / self.rf) * 100)
                    if v < cutoff:
                        action = "STOP"
                recorded[trial_id] = v
                break
        if self.stop_last and t >= self.max_t:
            action = "STOP"
        return action


ASHAScheduler = AsyncHyperBandScheduler

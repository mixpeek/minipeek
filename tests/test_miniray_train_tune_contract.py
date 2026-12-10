"""The execution port's train and tune contract: the subset of Ray Train and Ray Tune the lifecycle uses
(annotations and signals -> frozen dataset -> teacher labels -> train -> tune -> eval -> registry -> manifest),
written as assertions that hold on miniray (default) and on real Ray (RAY_REAL=1, a local ray.init).

Train: a trainer takes a dataset and a config and gives back a Result (metrics, checkpoint, history). Workers see
disjoint shards of the dataset, report metrics with checkpoints, resume from the latest checkpoint after a failure,
and keep the best checkpoints by a score.
Tune: a Tuner searches a space (grid, choice, uniform, loguniform, randint) over a function or a trainer, stops a
trial early (ASHA, or a stop rule), records a failed trial without losing the others, and picks the best result.

Not covered, by design (miniray runs in one process): GPU placement, multi-node scaling, process isolation between
workers, and a worker's death that is not an exception. Code that relies on them behaves differently on miniray.
The contract is in mixpeek research/minipeek-parity/TRAIN-TUNE-CONTRACT.md.
"""
import json
import os
import tempfile
from pathlib import Path

import pytest

if not os.environ.get("RAY_REAL"):
    from minipeek import miniray

    miniray.activate(force=True)
import ray  # noqa: E402
from ray import train, tune  # noqa: E402
from ray.train import Checkpoint, CheckpointConfig, FailureConfig, RunConfig, ScalingConfig  # noqa: E402
from ray.train.data_parallel_trainer import DataParallelTrainer  # noqa: E402

REAL = bool(os.environ.get("RAY_REAL"))


@pytest.fixture(scope="module", autouse=True)
def _ray():
    here = str(Path(__file__).resolve().parent)  # Ray's worker processes import this module's helpers
    ray.init(num_cpus=4, include_dashboard=False, ignore_reinit_error=True, log_to_driver=False,
             runtime_env={"env_vars": {"PYTHONPATH": os.pathsep.join([here, os.environ.get("PYTHONPATH", "")])}})
    yield
    ray.shutdown()


@pytest.fixture()
def store(tmp_path):
    return str(tmp_path / "runs")


def _save(d: dict) -> Checkpoint:
    tmp = tempfile.mkdtemp()
    Path(tmp, "state.json").write_text(json.dumps(d))
    return Checkpoint.from_directory(tmp)


def _load(ckpt: Checkpoint) -> dict:
    with ckpt.as_directory() as d:
        return json.loads(Path(d, "state.json").read_text())


# ---- Train ---------------------------------------------------------------------------------------------------------

def test_checkpoint_round_trips_a_directory(tmp_path):
    src = tmp_path / "w"
    src.mkdir()
    (src / "weights.bin").write_bytes(b"\x00\x01")
    c = Checkpoint.from_directory(str(src))
    out = c.to_directory(str(tmp_path / "copy"))
    assert Path(out, "weights.bin").read_bytes() == b"\x00\x01"
    with c.as_directory() as d:
        assert Path(d, "weights.bin").exists()


def test_a_trainer_runs_its_loop_on_disjoint_shards_and_returns_a_result(store, tmp_path):
    seen = tmp_path / "seen"
    seen.mkdir()

    def loop(config):
        ctx = train.get_context()
        rows = [r["x"] for r in train.get_dataset_shard("train").iter_rows()]
        Path(seen, f"rank{ctx.get_world_rank()}.json").write_text(json.dumps(rows))
        for epoch in range(config["epochs"]):
            train.report({"epoch": epoch, "rows": len(rows), "world_size": ctx.get_world_size()},
                         checkpoint=_save({"epoch": epoch}) if ctx.get_world_rank() == 0 else None)

    result = DataParallelTrainer(loop, train_loop_config={"epochs": 3}, datasets={"train": ray.data.from_items([{"x": i} for i in range(20)])},
                                 scaling_config=ScalingConfig(num_workers=2),
                                 run_config=RunConfig(name="dp", storage_path=store)).fit()
    assert result.error is None
    assert result.metrics["epoch"] == 2 and result.metrics["world_size"] == 2
    assert _load(result.checkpoint) == {"epoch": 2}
    assert len(result.metrics_dataframe) == 3
    shards = [json.loads(p.read_text()) for p in sorted(seen.iterdir())]
    assert len(shards) == 2 and all(shards) and sorted(sum(shards, [])) == list(range(20))


def test_a_failed_run_resumes_from_its_latest_checkpoint(store, tmp_path):
    marker = tmp_path / "failed_once"

    def loop(config):
        start = 0
        if train.get_checkpoint():
            start = _load(train.get_checkpoint())["epoch"] + 1
        for epoch in range(start, 4):
            train.report({"epoch": epoch, "start": start}, checkpoint=_save({"epoch": epoch}))
            if epoch == 1 and not marker.exists():
                marker.write_text("x")
                raise RuntimeError("worker lost")

    result = DataParallelTrainer(loop, scaling_config=ScalingConfig(num_workers=1),
                                 run_config=RunConfig(name="resume", storage_path=store,
                                                      failure_config=FailureConfig(max_failures=1))).fit()
    assert result.error is None
    assert result.metrics["epoch"] == 3 and result.metrics["start"] == 2


def test_an_unrecovered_failure_is_the_results_error(store):
    def loop(config):
        raise ValueError("bad labels")

    with pytest.raises(Exception) as e:
        DataParallelTrainer(loop, scaling_config=ScalingConfig(num_workers=1),
                            run_config=RunConfig(name="fail", storage_path=store)).fit()
    # the error a caller gets is Ray's TrainingFailedError; the loop's own exception is in its cause chain
    chain, x = [], e.value
    while x is not None:
        chain.append(str(x))
        x = x.__cause__ or x.__context__
    assert any("bad labels" in c for c in chain)


def test_the_best_checkpoints_are_kept_by_score(store):
    def loop(config):
        for epoch, loss in enumerate([0.9, 0.3, 0.5, 0.2, 0.7]):
            train.report({"epoch": epoch, "loss": loss}, checkpoint=_save({"epoch": epoch}))

    result = DataParallelTrainer(loop, scaling_config=ScalingConfig(num_workers=1),
                                 run_config=RunConfig(name="best", storage_path=store, checkpoint_config=CheckpointConfig(
                                     num_to_keep=2, checkpoint_score_attribute="loss", checkpoint_score_order="min"))).fit()
    kept = sorted(m["loss"] for _, m in result.best_checkpoints)
    assert kept == [0.2, 0.3]
    assert sorted(_load(c)["epoch"] for c, _ in result.best_checkpoints) == [1, 3]


def test_a_torch_trainer_trains_and_its_checkpoint_loads(store):
    torch = pytest.importorskip("torch")
    from ray.train.torch import TorchTrainer

    def loop(config):
        torch.manual_seed(0)
        model = torch.nn.Linear(1, 1)
        opt = torch.optim.SGD(model.parameters(), lr=config["lr"])
        xs = torch.arange(0, 1, 0.05).view(-1, 1)
        ys = 3 * xs + 1
        for epoch in range(config["epochs"]):
            loss = torch.nn.functional.mse_loss(model(xs), ys)
            opt.zero_grad()
            loss.backward()
            opt.step()
            d = tempfile.mkdtemp()
            torch.save(model.state_dict(), os.path.join(d, "model.pt"))
            train.report({"epoch": epoch, "loss": loss.item()}, checkpoint=Checkpoint.from_directory(d))

    result = TorchTrainer(loop, train_loop_config={"lr": 0.5, "epochs": 30}, scaling_config=ScalingConfig(num_workers=1),
                          run_config=RunConfig(name="torch", storage_path=store)).fit()
    hist = result.metrics_dataframe["loss"].tolist()
    assert hist[-1] < hist[0] / 10
    with result.checkpoint.as_directory() as d:
        state = torch.load(os.path.join(d, "model.pt"))
    m = torch.nn.Linear(1, 1)
    m.load_state_dict(state)
    assert abs(m(torch.tensor([[0.5]])).item() - 2.5) < 0.3


# ---- Tune ----------------------------------------------------------------------------------------------------------

def test_a_grid_search_finds_the_best_config(store):
    def trainable(config):
        tune.report({"score": -abs(config["threshold"] - 0.6) + (0.1 if config["fusion"] == "rrf" else 0.0)})

    grid = tune.Tuner(trainable, param_space={"threshold": tune.grid_search([0.2, 0.4, 0.6, 0.8]),
                                              "fusion": tune.grid_search(["rrf", "weighted"])},
                      tune_config=tune.TuneConfig(metric="score", mode="max"),
                      run_config=RunConfig(name="grid", storage_path=store)).fit()
    assert len(grid) == 8 and grid.num_errors == 0
    best = grid.get_best_result()
    assert best.config == {"threshold": 0.6, "fusion": "rrf"}
    assert best.metrics["score"] == pytest.approx(0.1)
    df = grid.get_dataframe()
    assert len(df) == 8 and {"score", "config/threshold", "config/fusion"} <= set(df.columns)


def test_sampled_spaces_stay_in_their_bounds(store):
    def trainable(config):
        tune.report({"ok": 1})

    space = {"k": tune.randint(5, 50), "min_score": tune.uniform(0.1, 0.9), "lr": tune.loguniform(1e-5, 1e-2),
             "rerank": tune.choice([True, False])}
    grid = tune.Tuner(trainable, param_space=space, tune_config=tune.TuneConfig(num_samples=12),
                      run_config=RunConfig(name="sample", storage_path=store)).fit()
    assert len(grid) == 12
    for r in grid:
        c = r.config
        assert 5 <= c["k"] < 50 and isinstance(c["k"], int)
        assert 0.1 <= c["min_score"] <= 0.9 and 1e-5 <= c["lr"] <= 1e-2 and c["rerank"] in (True, False)


def test_asha_stops_the_weak_trials_early(store):
    def trainable(config):
        for i in range(1, 17):
            tune.report({"score": config["quality"] * i})

    grid = tune.Tuner(trainable, param_space={"quality": tune.grid_search([1.0, 0.1, 0.2, 0.3, 0.05, 0.15])},
                      tune_config=tune.TuneConfig(metric="score", mode="max", max_concurrent_trials=1,
                                                  scheduler=tune.schedulers.ASHAScheduler(max_t=16, grace_period=1,
                                                                                          reduction_factor=2)),
                      run_config=RunConfig(name="asha", storage_path=store)).fit()
    iters = {r.config["quality"]: r.metrics["training_iteration"] for r in grid}
    assert iters[1.0] == 16
    assert sum(iters.values()) < 16 * len(iters) and min(iters.values()) < 16
    assert grid.get_best_result().config["quality"] == 1.0


def test_a_stop_rule_ends_each_trial(store):
    def trainable(config):
        for i in range(1, 100):
            tune.report({"score": i * config["step"]})

    grid = tune.Tuner(trainable, param_space={"step": tune.grid_search([0.1, 0.25])},
                      run_config=RunConfig(name="stop", storage_path=store, stop={"score": 1.0})).fit()
    by = {r.config["step"]: r.metrics for r in grid}
    assert by[0.25]["training_iteration"] == 4 and by[0.1]["training_iteration"] == 10
    grid = tune.Tuner(trainable, param_space={"step": tune.grid_search([0.1])},
                      run_config=RunConfig(name="stop_it", storage_path=store, stop={"training_iteration": 3})).fit()
    assert grid[0].metrics["training_iteration"] == 3


def test_a_failed_trial_is_recorded_and_the_others_finish(store):
    def trainable(config):
        if config["x"] == 2:
            raise ValueError("trial blew up")
        tune.report({"score": config["x"]})

    grid = tune.Tuner(trainable, param_space={"x": tune.grid_search([1, 2, 3])},
                      tune_config=tune.TuneConfig(metric="score", mode="max"),
                      run_config=RunConfig(name="err", storage_path=store)).fit()
    assert grid.num_errors == 1 and "trial blew up" in str(grid.errors[0])
    assert grid.get_best_result().config["x"] == 3


def test_a_trial_checkpoints_and_the_best_results_checkpoint_loads(store):
    def trainable(config):
        for i in range(3):
            tune.report({"score": config["w"] * (i + 1)}, checkpoint=_save({"w": config["w"], "i": i}))

    grid = tune.Tuner(trainable, param_space={"w": tune.grid_search([1, 5, 2])},
                      tune_config=tune.TuneConfig(metric="score", mode="max"),
                      run_config=RunConfig(name="ck", storage_path=store)).fit()
    assert _load(grid.get_best_result().checkpoint) == {"w": 5, "i": 2}


def test_tuning_a_trainer_searches_its_loop_config(store):
    def loop(config):
        for epoch in range(3):
            train.report({"loss": abs(config["lr"] - 0.01) * (3 - epoch)},
                         checkpoint=_save({"lr": config["lr"], "epoch": epoch}))

    trainer = DataParallelTrainer(loop, train_loop_config={"lr": 0.1}, scaling_config=ScalingConfig(num_workers=1))
    grid = tune.Tuner(trainer, param_space={"train_loop_config": {"lr": tune.grid_search([0.1, 0.01, 0.001])}},
                      tune_config=tune.TuneConfig(metric="loss", mode="min"),
                      run_config=RunConfig(name="tt", storage_path=store)).fit()
    best = grid.get_best_result()
    assert best.config["train_loop_config"]["lr"] == 0.01
    assert _load(best.checkpoint) == {"lr": 0.01, "epoch": 2}

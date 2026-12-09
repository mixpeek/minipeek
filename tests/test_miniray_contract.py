"""The Ray calls Mixpeek makes, as one contract (mixpeek research/minipeek-parity/DESIGN.md). The same assertions run
on miniray (default) and on real Ray (RAY_REAL=1, a local ray.init). Not covered, by design: process isolation,
memory limits and retries after a worker dies; code that relies on them behaves differently on miniray."""
import os
import time

import pandas as pd
import pytest

if not os.environ.get("RAY_REAL"):
    from minipeek import miniray

    miniray.activate(force=True)
import ray  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _ray():
    ray.init(num_cpus=2, include_dashboard=False, ignore_reinit_error=True, log_to_driver=False)
    yield
    ray.shutdown()


def test_tasks_get_put_wait_and_options():
    @ray.remote
    def sq(x):
        return x * x

    refs = [sq.remote(i) for i in range(5)]
    assert ray.get(refs) == [0, 1, 4, 9, 16]
    assert ray.get(sq.remote(ray.put(7))) == 49
    ready, rest = ray.wait(refs, num_returns=2)
    assert len(ready) == 2 and len(rest) == 3
    assert ray.get(sq.options(num_cpus=1).remote(3)) == 9
    assert isinstance(refs[0], ray.ObjectRef)


def test_a_task_error_raises_on_get():
    @ray.remote
    def boom():
        raise ValueError("no")

    with pytest.raises(Exception) as e:
        ray.get(boom.remote())
    assert "no" in str(e.value)


def test_actors_keep_state_in_order_and_are_named():
    @ray.remote
    class Counter:
        def __init__(self, start):
            self.n = start

        def inc(self):
            self.n += 1
            return self.n

    c = Counter.options(name="ctr", namespace="t").remote(10)
    assert ray.get([c.inc.remote() for _ in range(3)]) == [11, 12, 13]
    assert ray.get(ray.get_actor("ctr", namespace="t").inc.remote()) == 14
    ray.kill(c)
    with pytest.raises(ValueError):
        ray.get_actor("ctr", namespace="t")


def test_runtime_and_resources():
    assert ray.is_initialized()
    assert ray.cluster_resources().get("CPU", 0) >= 1
    assert isinstance(ray.available_resources(), dict)
    assert ray.get_runtime_context().get_job_id()
    assert isinstance(ray.nodes(), list) and ray.nodes()


def test_get_timeout_raises():
    @ray.remote
    def slow():
        time.sleep(2)
        return 1

    with pytest.raises(ray.exceptions.GetTimeoutError):
        ray.get(slow.remote(), timeout=0.2)


def test_data_map_batches_class_filter_and_block_roundtrip():
    from ray.data.block import BlockAccessor

    class AddOne:
        def __init__(self, k):
            self.k = k

        def __call__(self, b):
            b["y"] = b["x"] + self.k
            return b

    ds = ray.data.from_items([{"x": i} for i in range(10)])
    out = (ds.map_batches(AddOne, fn_constructor_kwargs={"k": 1}, batch_size=3, batch_format="pandas",
                          compute=ray.data.ActorPoolStrategy(size=1))
             .filter(lambda r: r["x"] % 2 == 0).materialize())
    rows = sorted(out.take_all(), key=lambda r: r["x"])
    assert [r["y"] for r in rows] == [1, 3, 5, 7, 9]
    df = pd.DataFrame({"a": [1, 2]})
    assert BlockAccessor.for_block(BlockAccessor.batch_to_block(df)).to_pandas()["a"].tolist() == [1, 2]
    assert ray.data.from_pandas(df).map(lambda r: {"a": r["a"] * 10}).take_all() == [{"a": 10}, {"a": 20}]


def test_data_flat_map_and_iter_batches():
    ds = ray.data.from_items([{"x": 1}, {"x": 2}]).flat_map(lambda r: [{"x": r["x"]}, {"x": -r["x"]}])
    assert sorted(r["x"] for r in ds.take_all()) == [-2, -1, 1, 2]
    n = sum(len(b["x"]) for b in ray.data.from_items([{"x": i} for i in range(7)]).iter_batches(batch_size=3, batch_format="pandas"))
    assert n == 7


def test_serve_deployment_handle_and_batch():
    from ray import serve

    @serve.deployment
    class Echo:
        def __init__(self, prefix):
            self.prefix = prefix

        def __call__(self, x):
            return f"{self.prefix}{x}"

    serve.run(Echo.bind("e:"), name="echo_app", route_prefix=None)
    h = serve.get_app_handle("echo_app")
    assert h.remote("a").result() == "e:a"
    assert "echo_app" in serve.status().applications
    serve.delete("echo_app")

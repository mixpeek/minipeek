"""ray.serve in one process: a deployment is its class, constructed once; a handle calls it on a thread."""
from __future__ import annotations

import asyncio
import inspect
import threading

_APPS: dict[str, object] = {}
_LOCK = threading.Lock()


class _Response:
    def __init__(self, value):
        self._v = value

    def result(self, timeout_s=None):
        return self._v

    def __await__(self):
        async def _f():
            return self._v
        return _f().__await__()


class _Method:
    def __init__(self, obj, name):
        self._obj, self._name = obj, name

    def options(self, **kw):
        return self

    def remote(self, *a, **kw):
        fn = getattr(self._obj, self._name)
        out = fn(*a, **kw)
        if inspect.iscoroutine(out):
            out = asyncio.run(out) if not _running_loop() else _run_in_thread(out)
        return _Response(out)


def _running_loop():
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


def _run_in_thread(coro):
    box = {}
    t = threading.Thread(target=lambda: box.setdefault("v", asyncio.run(coro)))
    t.start()
    t.join()
    return box["v"]


class DeploymentHandle:
    def __init__(self, obj):
        self._obj = obj

    def options(self, **kw):
        return self

    def remote(self, *a, **kw):
        return _Method(self._obj, "__call__").remote(*a, **kw)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return _Method(self._obj, name)


class Deployment:
    def __init__(self, cls, opts):
        self.func_or_class, self._opts, self._args = cls, opts, ((), {})

    def options(self, **kw):
        return Deployment(self.func_or_class, {**self._opts, **kw})

    def bind(self, *a, **kw):
        d = Deployment(self.func_or_class, self._opts)
        d._args = (a, kw)
        return d

    @property
    def name(self):
        return self._opts.get("name") or self.func_or_class.__name__


def deployment(_cls=None, **opts):
    if _cls is not None and (inspect.isclass(_cls) or callable(_cls)) and not opts:
        return Deployment(_cls, {})
    return lambda c: Deployment(c, opts)


def run(app: Deployment, *, name: str = "default", route_prefix=None, **kw) -> DeploymentHandle:
    a, k = app._args
    with _LOCK:
        _APPS[name] = app.func_or_class(*a, **k)
    return DeploymentHandle(_APPS[name])


def get_app_handle(name: str) -> DeploymentHandle:
    if name not in _APPS:
        raise KeyError(f"no serve app {name!r}")
    return DeploymentHandle(_APPS[name])


def get_deployment_handle(deployment_name: str, app_name: str = "default") -> DeploymentHandle:
    return get_app_handle(app_name)


def delete(name: str, _blocking=True):
    _APPS.pop(name, None)


def status():
    return type("Status", (), {"applications": {n: type("A", (), {"status": "RUNNING"})() for n in _APPS}})()


def start(*a, **kw):
    pass


def shutdown():
    _APPS.clear()


def batch(_fn=None, *, max_batch_size=10, batch_wait_timeout_s=0.0, **kw):
    """As Serve's: the method is written for a list, callers pass one item. Here each call is a batch of one."""
    import functools

    def wrap(fn):
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def a(self, item, *rest, **k):
                return (await fn(self, [item], *rest, **k))[0]
            return a

        @functools.wraps(fn)
        def s(self, item, *rest, **k):
            return fn(self, [item], *rest, **k)[0]
        return s

    return wrap(_fn) if _fn is not None else wrap


def ingress(app):
    return lambda cls: cls

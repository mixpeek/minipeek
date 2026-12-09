"""miniray: the slice of Ray's API that Mixpeek calls, in one process (threads), for minipeek.

Tasks run on a thread pool and return ObjectRefs (futures); actors are objects whose method calls run on the
actor's own single thread, in order, as Ray serialises an actor's calls. Named actors live in a registry. Resource
queries answer for this machine. Anything Mixpeek imports from ray that miniray lacks is recorded in MISSING (a
placeholder stands in), so a run lists exactly what is left to implement instead of failing at import.
"""
from __future__ import annotations

import concurrent.futures as _cf
import os
import sys
import threading
import types
import uuid

__version__ = "0.0-miniray"
MISSING: set[str] = set()
_POOL = _cf.ThreadPoolExecutor(max_workers=int(os.environ.get("MINIRAY_THREADS", "8")), thread_name_prefix="miniray")
_NAMED: dict[tuple[str, str], "ActorHandle"] = {}
_INIT = {"on": False, "namespace": "default"}


class ObjectRef:
    def __init__(self, fut: _cf.Future):
        self._fut = fut
        self._id = uuid.uuid4().hex

    def hex(self) -> str:
        return self._id

    def future(self) -> _cf.Future:
        return self._fut

    def __await__(self):
        import asyncio

        return asyncio.wrap_future(self._fut).__await__()


def _done(value) -> ObjectRef:
    f: _cf.Future = _cf.Future()
    f.set_result(value)
    return ObjectRef(f)


def init(*a, **kw):
    _INIT.update(on=True, namespace=kw.get("namespace") or _INIT["namespace"])
    return types.SimpleNamespace(address_info={"address": "miniray"}, dashboard_url=None)


def is_initialized() -> bool:
    return _INIT["on"]


def shutdown(*a, **kw):
    _INIT["on"] = False
    _NAMED.clear()


def put(value, **kw) -> ObjectRef:
    return _done(value)


def get(refs, *, timeout=None):
    if isinstance(refs, list):
        return [get(r, timeout=timeout) for r in refs]
    if isinstance(refs, ObjectRef):
        try:
            return refs._fut.result(timeout=timeout)
        except _cf.TimeoutError:
            raise exceptions.GetTimeoutError(f"get timed out after {timeout}s") from None
    return refs


def wait(refs, *, num_returns=1, timeout=None, fetch_local=True):
    futs = {r._fut: r for r in refs}
    done, _ = _cf.wait(list(futs), timeout=timeout, return_when=_cf.ALL_COMPLETED if num_returns >= len(refs) else _cf.FIRST_COMPLETED)
    ready = [futs[f] for f in futs if f in done][:num_returns]
    return ready, [r for r in refs if r not in ready]


def cancel(ref, *, force=False, recursive=True):
    ref._fut.cancel()


def kill(actor, *, no_restart=True):
    for k, v in list(_NAMED.items()):
        if v is actor:
            del _NAMED[k]
    actor._dead = True


def cluster_resources() -> dict:
    return {"CPU": float(os.cpu_count() or 1), "memory": 8e9, "object_store_memory": 2e9}


def available_resources() -> dict:
    return cluster_resources()


def nodes() -> list[dict]:
    return [{"NodeID": "miniray-node", "Alive": True, "Resources": cluster_resources(), "NodeManagerAddress": "127.0.0.1"}]


class _RuntimeContext:
    def get_job_id(self):
        return "miniray-job"

    def get_node_id(self):
        return "miniray-node"

    def get_task_id(self):
        return threading.current_thread().name

    def get_actor_id(self):
        return getattr(_tls, "actor_id", None)

    @property
    def namespace(self):
        return _INIT["namespace"]

    def get_assigned_resources(self):
        return {}

    def get_accelerator_ids(self):
        return {"GPU": []}


_tls = threading.local()


def get_runtime_context() -> _RuntimeContext:
    return _RuntimeContext()


class _RemoteFunction:
    def __init__(self, fn, opts):
        self._fn, self._opts = fn, opts

    def options(self, **kw):
        return _RemoteFunction(self._fn, {**self._opts, **kw})

    def remote(self, *a, **kw) -> ObjectRef:
        a = [get(x) if isinstance(x, ObjectRef) else x for x in a]
        return ObjectRef(_POOL.submit(self._fn, *a, **kw))

    def __call__(self, *a, **kw):
        raise TypeError("Remote functions cannot be called directly; use .remote()")


class _ActorMethod:
    def __init__(self, handle, name):
        self._h, self._name = handle, name

    def options(self, **kw):
        return self

    def remote(self, *a, **kw) -> ObjectRef:
        if self._h._dead:
            raise exceptions.RayActorError("actor is dead")
        a = [get(x) if isinstance(x, ObjectRef) else x for x in a]
        return ObjectRef(self._h._exec.submit(getattr(self._h._obj, self._name), *a, **kw))


class ActorHandle:
    def __init__(self, cls, a, kw, opts):
        self._exec = _cf.ThreadPoolExecutor(max_workers=max(1, int(opts.get("max_concurrency") or 1)),
                                            thread_name_prefix=f"actor-{cls.__name__}")
        self._dead = False
        self._obj = self._exec.submit(cls, *a, **kw).result()  # __init__ runs on the actor's own thread

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return _ActorMethod(self, name)


class _ActorClass:
    def __init__(self, cls, opts):
        self._cls, self._opts = cls, opts

    def options(self, **kw):
        return _ActorClass(self._cls, {**self._opts, **kw})

    def remote(self, *a, **kw) -> ActorHandle:
        name, ns = self._opts.get("name"), self._opts.get("namespace") or _INIT["namespace"]
        if name and (ns, name) in _NAMED:
            if self._opts.get("get_if_exists"):
                return _NAMED[(ns, name)]
            raise ValueError(f"actor {name!r} already exists")
        h = ActorHandle(self._cls, a, kw, self._opts)
        if name:
            _NAMED[(ns, name)] = h
        return h


def remote(*args, **opts):
    def wrap(obj):
        return _ActorClass(obj, opts) if isinstance(obj, type) else _RemoteFunction(obj, opts)

    if len(args) == 1 and callable(args[0]) and not opts:
        return wrap(args[0])
    return wrap


def method(*a, **kw):
    return lambda f: f


def get_actor(name: str, namespace: str | None = None):
    h = _NAMED.get((namespace or _INIT["namespace"], name))
    if h is None:
        raise ValueError(f"Failed to look up actor with name '{name}'")
    return h


class _Exceptions(types.ModuleType):
    class RayError(Exception):
        pass

    class RayTaskError(RayError):
        pass

    class RayActorError(RayError):
        pass

    class GetTimeoutError(RayError, TimeoutError):
        pass

    class ObjectLostError(RayError):
        pass

    class TaskCancelledError(RayError):
        pass

    class OutOfMemoryError(RayError):
        pass

    class ActorDiedError(RayActorError):
        pass

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        MISSING.add(f"ray.exceptions.{name}")
        return type(name, (self.RayError,), {})


exceptions = _Exceptions("ray.exceptions")
sys.modules["ray.exceptions"] = exceptions


def _stub_module(fullname: str) -> types.ModuleType:
    """A module whose missing attributes are recorded and stand in as permissive placeholders."""
    m = types.ModuleType(fullname)

    def __getattr__(name, _m=fullname):
        if name.startswith("__"):
            raise AttributeError(name)
        MISSING.add(f"{_m}.{name}")
        return type(name, (), {"__init__": lambda self, *a, **k: None,
                               "__call__": lambda self, *a, **k: None,
                               "__getattr__": lambda self, n: (lambda *a, **k: None)})

    m.__getattr__ = __getattr__
    m.__path__ = []  # a package, so submodule imports resolve through the finder below
    return m


class _Finder:
    """Any ray.* submodule miniray does not define is a recording stub."""

    def find_spec(self, name, path, target=None):
        import importlib.machinery

        if name.startswith("ray.") and name not in sys.modules:
            here = os.path.join(os.path.dirname(__file__), *name.split(".")[1:])
            if os.path.isdir(here) or os.path.exists(here + ".py"):
                return None  # a real miniray module
            return importlib.machinery.ModuleSpec(name, self)
        return None

    def create_module(self, spec):
        MISSING.add(spec.name)
        return _stub_module(spec.name)

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, _Finder())

from . import actor, data, serve, util  # noqa: E402,F401

cloudpickle = __import__("pickle")

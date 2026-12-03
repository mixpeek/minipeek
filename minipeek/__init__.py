"""minipeek: a local, single-process Mixpeek. Same API, same manifests, Parquet on disk."""

__version__ = "0.1.0"

from .plugins import extractor  # noqa: E402,F401


def local(home: str | None = None):
    """The in-process service over a store directory: minipeek.local().apply_manifest(open("ns.yaml").read())."""
    from .service import Service
    from .store import Store

    return Service(Store(home))

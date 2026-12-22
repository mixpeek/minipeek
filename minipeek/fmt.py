"""The MVS format library (github.com/mixpeek/mvs-format, `pip install mvs-format`), minipeek's store codec and its
source for which vector structures exist.

Since 0.2.0 the library imports as `mvs_format` (`mvs` stays as an alias), a name that cannot clash with Mixpeek's
server package, which is also `mvs`. wal() loads only the codec, which imports nothing else from the package, so a
process that writes and reads its own namespaces does not load the format's reader, search and connectors; lib() loads
the whole library. A process started under another interpreter that lacks the package (Mixpeek's server venv, for the
shared core) finds it through MINIPEEK_MVS_FORMAT, the package folder, which this module sets.
"""
from __future__ import annotations

import importlib
import importlib.util
import inspect
import os
import re
import sys
from importlib import metadata
from pathlib import Path

NAME = "mvs_format"


def _folder() -> Path:
    spec = importlib.util.find_spec(NAME)
    if spec is not None and spec.submodule_search_locations:
        return Path(list(spec.submodule_search_locations)[0])
    if os.environ.get("MINIPEEK_MVS_FORMAT"):
        return Path(os.environ["MINIPEEK_MVS_FORMAT"])
    raise ImportError("minipeek stores in the MVS format through the mvs-format package: pip install 'mvs-format>=0.2' "
                      "(or set MINIPEEK_MVS_FORMAT to an installed copy's mvs_format/ folder)")


def _load(name: str, file: Path, package: bool = False):
    spec = importlib.util.spec_from_file_location(name, file, **({"submodule_search_locations": [str(file.parent)]}
                                                                  if package else {}))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[name]
        raise
    return mod


def wal():
    """The format's codec (mvs_format.wal), and nothing else of the library."""
    if f"{NAME}.wal" in sys.modules:
        return sys.modules[f"{NAME}.wal"]
    folder = _folder()
    os.environ.setdefault("MINIPEEK_MVS_FORMAT", str(folder))
    return _load(f"{NAME}.wal", folder / "wal.py")  # `import mvs_format` later reuses this same module


def lib():
    """The whole library: its reader (open), search, tables and connectors."""
    if NAME in sys.modules and hasattr(sys.modules[NAME], "open"):
        return sys.modules[NAME]
    wal()
    try:
        return importlib.import_module(NAME)
    except ModuleNotFoundError:  # not installed in this interpreter: the folder another one named
        return _load(NAME, _folder() / "__init__.py", package=True)


def version() -> str:
    try:
        return metadata.version("mvs-format")
    except metadata.PackageNotFoundError:
        return "from MINIPEEK_MVS_FORMAT"


def vector_kinds() -> list[str]:
    """The vector kinds the installed format defines: its published structure list when it has one, else the tags its
    codec decodes. A kind added to the format shows up here on the next pin bump."""
    listed = structures()
    if listed:
        return sorted({s.get("wal_kind") or s.get("kind") or s.get("name") for s in listed})
    return sorted(set(re.findall(r'tag == "(\w+)"', inspect.getsource(wal()._vec))))


def structures() -> list[dict]:
    """The format's own structure list (mvs-format 0.2.1 and later): each vector kind with a fixture (docs, query,
    expected order) a consumer round-trips and queries. Empty on a release that predates it."""
    return [s for s in getattr(lib(), "STRUCTURES", None) or [] if isinstance(s, dict)]


def multivec():
    """The format's multi-vector module (MVS_MVF1 objects and the shard's MaxSim), or None on a release without it
    (mvs-format 0.2.0 on PyPI predates it)."""
    try:
        return importlib.import_module(f"{NAME}.multivec") if lib() else None
    except ModuleNotFoundError:
        return None


def maxsim(query, doc) -> float:
    """Late-interaction score: per query token the best cosine over the document's tokens, summed (0 for a zero token).
    The format's own scorer when the installed release has it, which returns the shard's scores bit for bit; else the
    same sum in numpy, equal to float32 rounding."""
    mv = multivec()
    if mv is not None:
        return mv.maxsim(query, doc)
    import numpy as np

    q, d = np.asarray(query, dtype=np.float32), np.asarray(doc, dtype=np.float32)
    nq, nd = np.linalg.norm(q, axis=1), np.linalg.norm(d, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos = (q @ d.T) / (nq[:, None] * nd[None, :])
    cos = np.where((nq[:, None] * nd[None, :]) == 0, 0.0, cos)
    return float(np.float32(cos.max(axis=1).sum()))

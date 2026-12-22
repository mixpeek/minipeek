"""The MVS format library (github.com/mixpeek/mvs-format, `pip install mvs-format`), minipeek's store codec and its
source for which vector structures exist.

The library imports as `mvs`, the name Mixpeek's server package also has, so with Mixpeek's code on the path
(MINIPEEK_MIXPEEK_REPO) a plain `import mvs` can find the wrong one. lib() loads the installed distribution from its
own files under the name `mvs_format` (every import inside the library is relative), so minipeek always gets the
format whatever else is importable. When the library ships `mvs_format` as an import name, lib() takes it directly.
"""
from __future__ import annotations

import importlib
import importlib.util
import inspect
import re
import sys
from importlib import metadata

NAME = "mvs_format"


def lib():
    if NAME in sys.modules:
        return sys.modules[NAME]
    try:  # a release that ships the name itself
        return importlib.import_module(NAME)
    except ModuleNotFoundError:
        pass
    import os
    from pathlib import Path

    try:
        init = Path(str(metadata.distribution("mvs-format").locate_file("mvs/__init__.py")))
    except metadata.PackageNotFoundError:
        # another interpreter (Mixpeek's server venv, running minipeek for the shared core) names the library's
        # folder of the interpreter that has it
        if not os.environ.get("MINIPEEK_MVS_FORMAT"):
            raise ImportError("minipeek stores in the MVS format through the mvs-format package: pip install mvs-format "
                              "(or set MINIPEEK_MVS_FORMAT to an installed copy's mvs/ folder)") from None
        init = Path(os.environ["MINIPEEK_MVS_FORMAT"]) / "__init__.py"
    # a process minipeek starts under another interpreter (the shared core, a record's own environment) finds it too
    os.environ.setdefault("MINIPEEK_MVS_FORMAT", str(init.parent))
    spec = importlib.util.spec_from_file_location(NAME, init, submodule_search_locations=[str(init.parent)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[NAME] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[NAME]
        raise
    return mod


def wal():
    lib()
    return importlib.import_module(f"{NAME}.wal")


def version() -> str:
    return metadata.version("mvs-format")


def vector_kinds() -> list[str]:
    """The vector kinds the installed format defines: its published structure list when it has one, else the tags its
    codec decodes. A kind added to the format shows up here on the next pin bump."""
    m = lib()
    listed = getattr(m, "STRUCTURES", None)
    if listed:
        return sorted({(s.get("kind") if isinstance(s, dict) else str(s)) for s in listed})
    return sorted(set(re.findall(r'tag == "(\w+)"', inspect.getsource(wal()._vec))))

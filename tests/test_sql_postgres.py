"""minipeek sql --postgres, with Docker replaced by a recorder: what it starts and what it refuses to touch."""

import pytest

from minipeek import sql
from minipeek.store import Store


class FakeDocker:
    def __init__(self, image=True, foreign=False, mine=False):
        self.calls, self.image, self.foreign, self.mine = [], image, foreign, mine

    def __call__(self, *args, check=True):
        self.calls.append(args)
        if args[:2] == ("image", "inspect"):
            return "sha256:x" if self.image else ""
        if args[:2] == ("ps", "-a"):
            labelled = any(a.startswith("label=") for a in args)
            return "c1" if self.mine or (self.foreign and not labelled) else ""
        if args[0] == "exec":
            return "1"
        return ""


def test_starts_read_only_on_localhost(tmp_path, monkeypatch):
    d = FakeDocker()
    monkeypatch.setattr(sql, "_docker", d)
    info = sql.postgres(Store(tmp_path), port=5999)
    run = next(c for c in d.calls if c[0] == "run")
    assert "127.0.0.1:5999:5432" in run
    assert f"{tmp_path / 'mvs'}:/data:ro" in run
    assert ("--label", sql.POSTGRES_LABEL) == run[run.index("--label"):run.index("--label") + 2]
    assert info["dsn"].startswith("postgresql://mvs_reader:") and info["dsn"].endswith("@127.0.0.1:5999/postgres")
    assert not any(c[0] == "build" for c in d.calls)


def test_builds_the_image_when_missing(tmp_path, monkeypatch):
    d = FakeDocker(image=False)
    monkeypatch.setattr(sql, "_docker", d)
    sql.postgres(Store(tmp_path))
    build = next(c for c in d.calls if c[0] == "build")
    assert build[-1] == sql.POSTGRES_SOURCE and "sql/postgres/Dockerfile" in build


def test_replaces_only_its_own_container(tmp_path, monkeypatch):
    mine = FakeDocker(mine=True)
    monkeypatch.setattr(sql, "_docker", mine)
    sql.postgres(Store(tmp_path))
    assert ("rm", "-f", "minipeek-postgres") in mine.calls

    other = FakeDocker(foreign=True)
    monkeypatch.setattr(sql, "_docker", other)
    with pytest.raises(SystemExit, match="did not start it"):
        sql.postgres(Store(tmp_path))
    assert not any(c[0] == "rm" for c in other.calls)

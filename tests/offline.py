"""A pytest plugin that turns the network off for the whole run: any connection to a host other than this one fails.

    python -m pytest -p tests.offline tests

Used to show that minipeek runs with nothing from outside once installed. Subprocesses are not covered; a test that
needs the network should fail here, and one that skips says why.
"""
import ipaddress
import os
import socket

for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[_k] = "1"

_connect = socket.socket.connect
_getaddrinfo = socket.getaddrinfo


def _local(host) -> bool:
    if host in (None, "", "localhost") or str(host).endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(str(host).split("%")[0]).is_loopback
    except ValueError:
        return False


def _guard_connect(self, address):
    if self.family in (socket.AF_INET, socket.AF_INET6) and not _local(address[0]):
        raise OSError(101, f"network is off for this run (tests/offline.py): {address[0]}")
    return _connect(self, address)


def _guard_getaddrinfo(host, *args, **kwargs):
    if not _local(host):
        raise socket.gaierror(-3, f"network is off for this run (tests/offline.py): {host}")
    return _getaddrinfo(host, *args, **kwargs)


socket.socket.connect = _guard_connect
socket.getaddrinfo = _guard_getaddrinfo

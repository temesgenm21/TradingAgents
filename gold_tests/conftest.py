import socket

import pytest


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("Gold tests must not make network requests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture(scope="session")
def episodes():
    from tradingagents.gold.cli import demo_snapshots
    from tradingagents.gold.config import GoldConfig
    from tradingagents.gold.outcomes import make_episodes

    config = GoldConfig()
    return make_episodes(demo_snapshots(config, 500), config)

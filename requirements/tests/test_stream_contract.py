"""Backend side of the WebSocket contract in contracts/stream_contract.json.

The frontend checks the same file in frontend/lib/streamContract.test.mjs.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.utils.data_loader import DATA_SOURCES, DataLoader

CONTRACT = json.loads(
    (Path(__file__).resolve().parents[2] / "contracts" / "stream_contract.json").read_text(encoding="utf-8"))


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def check(kind, value, path):
    n = CONTRACT["grid_size"]
    ok = {
        "string": lambda v: isinstance(v, str),
        "number": _finite,
        "object": lambda v: isinstance(v, dict),
        "source": lambda v: v in CONTRACT["sources"],
        "status": lambda v: v in CONTRACT["guidance_status"],
        "grid": lambda v: isinstance(v, list) and len(v) == n and all(
            isinstance(r, list) and len(r) == n and all(_finite(x) for x in r) for r in v),
    }[kind](value)
    assert ok, f"{path}: expected {kind}, got {str(value)[:80]}"


def validate(message):
    fields = CONTRACT["messages"][message["type"]]
    for name, kind in fields.items():
        assert name in message, f"{message['type']} missing {name}"
        check(kind, message[name], f"{message['type']}.{name}")
        for sub, sub_kind in CONTRACT["nested"].get(name, {}).items():
            assert sub in message[name], f"{name} missing {sub}"
            check(sub_kind, message[name][sub], f"{name}.{sub}")


def replay(monkeypatch, n_samples=32, **start):
    monkeypatch.setattr(DataLoader, "load_data", lambda difficulty: (np.ones((n_samples, 1024)), None))
    messages = []
    with TestClient(app).websocket_connect("/ws/stream") as ws:
        messages.append(ws.receive_json())
        ws.send_json({"action": "start", **start})
        while True:
            messages.append(ws.receive_json())
            if messages[-1]["type"] in ("stream_complete", "error"):
                break
    for m in messages:
        validate(m)
    return messages


def test_backend_sources_match_contract():
    assert list(DATA_SOURCES) == CONTRACT["sources"]


def test_replay_messages_match_contract(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    messages = replay(monkeypatch, n_samples=40)
    types = [m["type"] for m in messages]
    assert types[:2] == ["connected", "stream_started"]
    assert types[-1] == "stream_complete"
    frames = [m for m in messages if m["type"] == "frame"]
    assert len(frames) == messages[-1]["total_frames"] > 1
    # Without provenance.json the replay must not claim to be recorded or synthetic.
    assert {m["source"] for m in messages if "source" in m} == {"unspecified"}


@pytest.mark.parametrize("declared,expected", [
    ({"source": "recorded"}, "recorded"),
    ({"source": "synthetic"}, "synthetic"),
    ({"source": "neural"}, "unspecified"),
    ("not json", "unspecified"),
])
def test_declared_provenance_reaches_every_frame(monkeypatch, tmp_path, declared, expected):
    (tmp_path / "medium").mkdir()
    text = declared if isinstance(declared, str) else json.dumps(declared)
    (tmp_path / "medium" / "provenance.json").write_text(text, encoding="utf-8")
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    messages = replay(monkeypatch, difficulty="medium")
    assert {m["source"] for m in messages if m["type"] in ("stream_started", "frame")} == {expected}


@pytest.mark.parametrize("speed", [0, -1, "fast", None])
def test_invalid_speed_is_rejected(monkeypatch, speed):
    messages = replay(monkeypatch, speed=speed)
    assert messages[-1]["type"] == "error"
    assert "speed" in messages[-1]["message"]

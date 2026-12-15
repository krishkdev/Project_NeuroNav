import numpy as np
from fastapi.testclient import TestClient
from app.main import app
from app.utils.data_loader import DataLoader


def test_replay(monkeypatch):
    monkeypatch.setattr(DataLoader, "load_data", lambda difficulty: (np.ones((32, 1024)), None))
    with TestClient(app).websocket_connect("/ws/stream") as ws:
        assert ws.receive_json()["type"] == "connected"
        ws.send_json({"action": "start"})
        assert ws.receive_json()["source"] == "parquet"
        frame = ws.receive_json()
        assert frame["type"] == "frame"
        assert np.shape(frame["heatmap"]) == (32, 32)
        assert np.isfinite(frame["guidance"]["offset_col"])

"""Service layer: availability, staleness (NO_DATA), room rules and history."""
import time

import pytest
from fastapi.testclient import TestClient

from espacios.server.app import create_app


@pytest.fixture()
def client():
    app = create_app(db_path=":memory:", history_every_s=0)
    return TestClient(app), app


def _vec(room, labels, ts=None, status="OK"):
    return {"room_id": room, "status": status, "timestamp": ts or time.time(),
            "seats": [{"seat_id": f"P{i+1}", "label": l, "value": 0.1, "membership": 0.9,
                       "low_confidence": False, "warmup": False} for i, l in enumerate(labels)]}


def test_all_free_room_is_alta(client):
    c, _ = client
    r = c.post("/api/nodes/n1/state", json=_vec("sala1", ["LIBRE", "LIBRE", "LIBRE"]))
    assert r.status_code == 200
    a = c.get("/api/availability").json()["rooms"][0]
    assert a["status"] == "OK" and a["level"] == "ALTA"
    assert a["counts"]["LIBRE"] == 3


def test_full_room_is_nula(client):
    c, _ = client
    c.post("/api/nodes/n1/state", json=_vec("sala1", ["PERSONA", "OBJETO", "PERSONA"]))
    assert c.get("/api/availability?room_id=sala1").json()["level"] == "NULA"


def test_low_confidence_libre_is_not_counted_as_free(client):
    c, _ = client
    v = _vec("sala1", ["LIBRE", "LIBRE"])
    v["seats"][1]["low_confidence"] = True
    c.post("/api/nodes/n1/state", json=v)
    a = c.get("/api/availability?room_id=sala1").json()
    assert a["counts"]["LIBRE"] == 1 and a["counts"]["INCIERTO"] == 1


def test_silent_node_becomes_no_data(client):
    c, app = client
    c.post("/api/nodes/n1/state", json=_vec("sala1", ["LIBRE"] * 3, ts=time.time() - 60))
    a = c.get("/api/availability?room_id=sala1").json()
    assert a["status"] == "NO_DATA" and a["level"] is None     # never shown as available


def test_recalibrate_status_suspends_level(client):
    c, _ = client
    c.post("/api/nodes/n1/state", json=_vec("sala1", ["LIBRE"] * 3, status="RECALIBRATE"))
    a = c.get("/api/availability?room_id=sala1").json()
    assert a["status"] == "RECALIBRATE" and a["level"] is None


def test_history_and_seats_endpoints(client):
    c, _ = client
    c.post("/api/nodes/n1/state", json=_vec("sala1", ["LIBRE", "PERSONA"]))
    assert c.get("/api/history?room_id=sala1").json()["rows"]
    s = c.get("/api/rooms/sala1/seats").json()
    assert [x["seat_id"] for x in s["seats"]] == ["P1", "P2"]
    assert c.get("/api/rooms/nope/seats").status_code == 404


def test_dashboard_is_served(client):
    c, _ = client
    assert "Disponibilidad" in c.get("/").text

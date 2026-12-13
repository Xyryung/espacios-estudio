"""Contratos JSON de datos del campus (data/campus/): deben seguir coincidiendo con el codigo.

conocimiento_dominio.json  conocimiento declarativo exportado (salas, variables, reglas)
memoria_trabajo.json       instantanea de la memoria de trabajo por puesto
dictamen_salida.json       peticion del nodo (puerto Estado) y respuesta del servicio
"""
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from espacios.config import load_knowledge
from espacios.server.app import create_app

ROOT = Path(__file__).resolve().parents[1]
CAMPUS = ROOT / "data" / "campus"


def _load(name):
    return json.loads((CAMPUS / name).read_text(encoding="utf-8"))


def test_domain_contract_matches_knowledge_base():
    dom = _load("conocimiento_dominio.json")
    kb = load_knowledge(ROOT / "knowledge")
    assert len(dom["reglas_estado"]) == len(kb.state_system.rules) == 27
    assert len(dom["reglas_sala"]) == len(kb.room_system.rules) == 9
    for rule in dom["reglas_estado"]:
        for var, term in rule["si"].items():
            assert term in dom["variables_estado"][var]["terminos"]
        assert rule["entonces"]["E"] in dom["estados_puesto"]
    for rule in dom["reglas_sala"]:
        assert rule["entonces"]["D"] in dom["niveles_disponibilidad"]


def test_every_room_lists_the_seats_of_its_roi_file():
    dom = _load("conocimiento_dominio.json")
    for room in dom["salas"]:
        rois = json.loads((ROOT / room["archivo_rois"]).read_text(encoding="utf-8"))
        assert room["puestos"] == [s["seat_id"] for s in rois["seats"]]


def test_working_memory_snapshot_is_in_range():
    mem = _load("memoria_trabajo.json")
    assert mem["ventana"]["segundos"] == mem["ventana"]["cuadros"] / mem["ventana"]["fps"]
    for p in mem["puestos"]:
        for k in ("G", "V", "P"):
            assert 0.0 <= p["entradas_mamdani"][k] <= 1.0
        for x in p["evidencias"].values():
            assert 0.0 <= x <= 1.0


@pytest.fixture()
def client():
    return TestClient(create_app(db_path=":memory:", history_every_s=0))


def test_output_contract_is_accepted_by_the_service_and_reproduced(client):
    doc = _load("dictamen_salida.json")
    body = dict(doc["peticion"]["cuerpo"])
    body["timestamp"] = time.time()                      # fresh, so the room is not NO_DATA
    r = client.post(doc["peticion"]["ruta"], json=body)
    assert r.status_code == 200
    room = r.json()["room"]
    expected = doc["respuesta"]["room"]
    assert room["level"] == expected["level"]
    assert room["counts"] == expected["counts"]
    assert room["status"] == "OK"


def test_labels_in_the_contract_follow_from_the_stored_inputs():
    mem = {p["seat_id"]: p["entradas_mamdani"] for p in _load("memoria_trabajo.json")["puestos"]}
    kb = load_knowledge(ROOT / "knowledge")
    doc = _load("dictamen_salida.json")
    for s in doc["peticion"]["cuerpo"]["seats"]:
        res = kb.state_system.infer(mem[s["seat_id"]])
        assert res.label == s["label"]

"""Service layer (Hito 2, section 4.1): receives state vectors from the nodes, runs the
room-level Mamdani system, keeps the occupancy history and serves availability.

Ports (Hito 2, section 4.2):
  Estado          POST /api/nodes/{node_id}/state      node -> server, JSON over HTTP
  Disponibilidad  GET  /api/availability               server -> presentation
                  GET  /api/stream  (SSE)              'Presentar': pushes only when a room's
                                                       linguistic level or status changes
  Persistencia    SQLite                                history of counts per room
Diagnostics       GET  /api/rooms/{room_id}/seats      latest seat states with full traces

Degradation (Hito 2, section 11.4): a room whose node is silent for longer than
room.stale_after_s is reported NO_DATA, never as available.

Run:  uvicorn espacios.server.app:app --reload
"""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..config import load_knowledge
from ..pipeline.room import RoomAggregator

STATIC = Path(__file__).parent / "static"


class SeatState(BaseModel):
    seat_id: str
    label: Optional[str] = None
    value: Optional[float] = None
    membership: float = 0.0
    low_confidence: bool = True
    warmup: bool = False
    trace: Optional[Dict[str, Any]] = None
    model_config = {"extra": "allow"}


class StateVector(BaseModel):
    node_id: Optional[str] = None
    room_id: str
    t: float = 0.0
    status: str = "OK"
    timestamp: float = Field(default_factory=time.time)
    seats: List[SeatState]


class History:
    def __init__(self, path: str):
        self.path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.conn.execute("""CREATE TABLE IF NOT EXISTS history (
            ts REAL, room_id TEXT, status TEXT, total INTEGER, libre INTEGER, objeto INTEGER,
            persona INTEGER, incierto INTEGER, level TEXT, level_value REAL)""")
        self.conn.commit()

    def add(self, ts: float, st) -> None:
        c = st.counts
        with self.lock:
            self.conn.execute("INSERT INTO history VALUES (?,?,?,?,?,?,?,?,?,?)",
                              (ts, st.room_id, st.status, st.total, c.get("LIBRE", 0), c.get("OBJETO", 0),
                               c.get("PERSONA", 0), c.get("INCIERTO", 0), st.level, st.level_value))
            self.conn.commit()

    def query(self, room_id: Optional[str], limit: int) -> List[Dict]:
        sql = "SELECT * FROM history"
        args: list = []
        if room_id:
            sql += " WHERE room_id = ?"
            args.append(room_id)
        sql += " ORDER BY ts DESC LIMIT ?"
        args.append(int(limit))
        with self.lock:
            cur = self.conn.execute(sql, args)
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]


def create_app(knowledge_dir: Optional[str] = None, db_path: Optional[str] = None,
               history_every_s: float = 10.0) -> FastAPI:
    kb = load_knowledge(knowledge_dir)
    stale_after = float(kb.measures.get("room", {}).get("stale_after_s", 15))
    hist = History(db_path or os.environ.get("ESPACIOS_DB", "data/history.db"))
    rooms: Dict[str, Dict[str, Any]] = {}
    app = FastAPI(title="Disponibilidad de espacios de estudio", version="0.1.0")

    def snapshot(room_id: str, now: Optional[float] = None) -> Dict:
        now = now or time.time()
        r = rooms[room_id]
        st = r["status"].as_dict()
        age = now - r["last_ts"]
        st["age_s"] = round(age, 1)
        st["node_id"] = r["node_id"]
        if age > stale_after:                     # absence of data is not absence of occupation
            st.update(status="NO_DATA", level=None, level_value=None, proportion_free=None,
                      explanation=f"sin datos desde hace {age:.0f} s")
        return st

    @app.post("/api/nodes/{node_id}/state")
    def post_state(node_id: str, vec: StateVector):
        now = time.time()
        r = rooms.get(vec.room_id)
        if r is None:
            r = rooms[vec.room_id] = {"agg": RoomAggregator(kb, vec.room_id), "last_hist": 0.0,
                                       "node_id": node_id, "last_ts": 0.0}
        seats = [s.model_dump() for s in vec.seats]
        r["node_id"] = node_id
        r["last_ts"] = max(r["last_ts"], min(vec.timestamp, now))
        r["seats"] = seats
        # trend uses the node's session clock (t): identical for live runs and fast replays
        r["status"] = r["agg"].update(vec.t, seats, vec.status)
        if now - r["last_hist"] >= history_every_s:
            hist.add(vec.timestamp, r["status"])
            r["last_hist"] = now
        return {"ok": True, "room": snapshot(vec.room_id, now)}

    @app.get("/api/availability")
    def availability(room_id: Optional[str] = None):
        if room_id:
            if room_id not in rooms:
                raise HTTPException(404, f"unknown room {room_id}")
            return snapshot(room_id)
        return {"rooms": [snapshot(k) for k in sorted(rooms)], "server_time": time.time()}

    @app.get("/api/rooms/{room_id}/seats")
    def seats(room_id: str):
        if room_id not in rooms:
            raise HTTPException(404, f"unknown room {room_id}")
        return {"room": snapshot(room_id), "seats": rooms[room_id].get("seats", [])}

    @app.get("/api/history")
    def history(room_id: Optional[str] = None, limit: int = 500):
        return {"rows": hist.query(room_id, limit)}

    @app.get("/api/stream")
    async def stream():
        async def gen():
            last: Dict[str, tuple] = {}
            yield "retry: 3000\n\n"
            while True:
                for rid in sorted(rooms):
                    s = snapshot(rid)
                    key = (s["status"], s["level"])
                    if last.get(rid) != key:
                        last[rid] = key
                        yield f"event: availability\ndata: {json.dumps(s)}\n\n"
                yield ": keep-alive\n\n"
                await asyncio.sleep(1.0)
        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.state.rooms = rooms
    app.state.history = hist
    return app


app = create_app(os.environ.get("ESPACIOS_KNOWLEDGE"))

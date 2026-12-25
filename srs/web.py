"""小网页：今天复习什么、每道题的遗忘曲线。只在自己的电脑上打开。"""

from __future__ import annotations

import threading
from datetime import date
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .memory import after_failure, after_success, recall
from .store import Store

PAGE = Path(__file__).resolve().parent / "static" / "index.html"


class Result(BaseModel):
    rating: int = Field(ge=1, le=4)
    took: int | None = Field(default=None, ge=1, le=600)


def create_app(db: str | Path) -> FastAPI:
    app = FastAPI(title="智能复习排期")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
    store, lock = Store(db), threading.Lock()       # SQLite 的一个连接不能同时给几个线程用，排队就好

    @app.exception_handler(ValueError)
    def bad_request(_: Request, error: ValueError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(PAGE)

    @app.get("/api/today")
    def today(minutes: int = 45, exam: date | None = None) -> dict:
        with lock:
            picks, stats = store.plan(min(max(minutes, 0), 600), exam=exam), store.stats()
            topics = {r["id"]: (r["topic"], r["url"]) for r in store.db.execute("SELECT id, topic, url FROM items")}
            new = store.items()[1]
        return {
            "picks": [{"id": p.item.id, "name": p.item.name, "topic": topics[p.item.id][0], "url": topics[p.item.id][1],
                       "minutes": p.item.minutes, "recall": p.recall, "gain": p.gain} for p in picks],
            "total": sum(p.item.minutes for p in picks), "stats": stats, "new": new,
        }

    @app.get("/api/items/{item_id}/curve")
    def curve(item_id: int, days: int = 60) -> dict:
        """两条曲线：今天复习，和今天不复习。"""
        with lock:
            item = next((i for i in store.items()[0] if i.id == item_id), None)
            w = store.params
            rows = [dict(r) for r in store.db.execute("SELECT day, rating, took FROM reviews WHERE item_id = ? ORDER BY day, id", (item_id,))]
        if item is None:
            raise ValueError("这道题还没有做过")
        t = np.arange(min(max(days, 7), 365) + 1)
        gone = date.today().toordinal() - item.last_day
        r = recall(gone, item.s, w)
        with_review = r * recall(t, after_success(item.s, item.d, r, w), w) + (1 - r) * recall(t, after_failure(item.s, item.d, r, w), w)
        return {"name": item.name, "history": rows, "stability": item.s, "difficulty": item.d,
                "review": [round(float(x), 4) for x in with_review], "skip": [round(float(x), 4) for x in recall(gone + t, item.s, w)]}

    @app.post("/api/items/{item_id}/done")
    def done(item_id: int, r: Result) -> dict:
        with lock:
            return {"id": store.record(item_id, r.rating, took=r.took)}

    @app.post("/api/undo")
    def undo() -> dict:
        with lock:
            return {"name": store.undo()}

    return app

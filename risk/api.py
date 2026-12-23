import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from risk import investigate as graph

WEB = Path(__file__).resolve().parent.parent / "web"


def create_app(run=Path("runs/elliptic")):
    app = FastAPI(title="Transaction Graph Risk", version="1.0.0", docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
            "img-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    def ready():
        database = run / "graph.sqlite"
        if not database.is_file() or not (run / "metrics.json").is_file():
            raise HTTPException(503, "Replay unavailable. Run python -m risk.train.")
        return database

    def record(db, tx):
        row = graph.transaction(db, tx)
        if row is None:
            raise HTTPException(404, "Transaction not found")
        return row

    @app.get("/api/metrics")
    def metrics():
        ready()
        return json.loads((run / "metrics.json").read_text())

    @app.get("/api/replay-study")
    def replay_study():
        directory = run / "stream"
        return {key: json.loads(path.read_text()) if path.is_file() else None
                for key, path in {"stream": directory / "metrics.json",
                                  "allocation": directory / "allocation.json"}.items()}

    @app.get("/api/queue")
    def queue(limit: int = Query(15, ge=1, le=100), step: int | None = Query(None, ge=35, le=49),
              connected: bool = False):
        with graph.connect(ready()) as db:
            conditions = "score IS NOT NULL"
            params = []
            if step is not None:
                conditions += " AND step=?"
                params.append(step)
            if connected:
                conditions += " AND review=1 AND incoming>=2"
            total = db.execute(f"SELECT count(*) FROM transaction_node WHERE {conditions}", params)
            items = db.execute(f"""
                SELECT * FROM transaction_node WHERE {conditions}
                ORDER BY review DESC, score DESC, incoming DESC, tx LIMIT ?
            """, (*params, limit))
            return {"transactions": [dict(item) for item in items], "count": total.fetchone()[0]}

    @app.get("/api/transactions/{tx}")
    def transaction(tx: int):
        with graph.connect(ready()) as db:
            return record(db, tx)

    @app.get("/api/transactions/{tx}/graph")
    def topology(tx: int, depth: int = Query(1, ge=1, le=2), limit: int = Query(14, ge=2, le=24)):
        with graph.connect(ready()) as db:
            return graph.neighborhood(db, record(db, tx), depth, limit)

    @app.get("/api/transactions/{tx}/prediction")
    def prediction(tx: int):
        with graph.connect(ready()) as db:
            return graph.prediction(db, record(db, tx))

    @app.get("/api/transactions/{tx}/compare/{other}")
    def compare(tx: int, other: int):
        with graph.connect(ready()) as db:
            result = graph.compare(db, record(db, tx), other)
            if result is None:
                raise HTTPException(404, "No visible connection")
            return result

    @app.get("/api/statistics")
    def statistics(start: int = Query(ge=1, le=49), end: int = Query(ge=1, le=49)):
        if start > end or end - start > 14:
            raise HTTPException(422, "Use an ordered window of at most 15 steps")
        with graph.connect(ready()) as db:
            return graph.statistics(db, start, end)

    @app.get("/api/flows/{source}/{target}")
    def flow(source: int, target: int):
        with graph.connect(ready()) as db:
            edge = db.execute("SELECT * FROM money_flow WHERE source=? AND target=?",
                              (source, target)).fetchone()
            if edge is None:
                raise HTTPException(404, "Money-flow evidence not found")
            return {**dict(edge), "relation": "money_flow"}

    @app.post("/api/evidence")
    def evidence(query: graph.EvidenceQuery, request: Request):
        origin = request.headers.get("origin")
        if origin and origin != str(request.base_url).rstrip("/"):
            raise HTTPException(403, "Use the local investigation workstation")
        with graph.connect(ready()) as db:
            facts = graph.collect_facts(db, record(db, query.tx), query.intent)
        return graph.infer(query.intent, facts)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB / "index.html")

    app.mount("/assets", StaticFiles(directory=WEB), name="assets")
    return app


def configured_app():
    return create_app(Path(os.environ.get("RISK_RUN", "runs/elliptic")))

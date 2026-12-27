"""Private dashboard, exports and offline replay endpoints for the paper lab."""

import csv
import io
import json
import logging
import sqlite3
import os
import tempfile
import time
from threading import Lock
from functools import wraps
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from collections import Counter
from starlette.concurrency import run_in_threadpool

from . import adaptive_lab as lab, adaptive_replay as replay, paper_ev

router = APIRouter()


def private(request: Request):
    try:
        paper_ev.require_access(
            request.client.host if request.client else "",
            request.headers.get("x-paper-key", ""),
            host=request.headers.get("host", ""),
            origin=request.headers.get("origin", ""),
            fetch_site=request.headers.get("sec-fetch-site", ""),
        )
    except paper_ev.PaperError as exc:
        raise HTTPException(exc.status, str(exc)) from exc


api = APIRouter(prefix="/api/adaptive", dependencies=[Depends(private)])


_cache_lock = Lock()


def _snapshot_path():
    return lab.database_path().with_suffix(".overview.json")


def _snapshot():
    """Display only. Never use a saved overview to make a paper decision."""
    try:
        if not lab.database_path().is_file():
            return None
        saved = json.loads(_snapshot_path().read_text(encoding="utf-8"))
        if (saved["format"] == 1 and 0 <= time.time() - saved["as_of"] < 86400
                and isinstance(saved["metrics"], dict) and isinstance(saved["settings"], dict)):
            return saved
    except (OSError, TypeError, ValueError, KeyError):
        pass
    return None


def _save_snapshot(result, as_of):
    target = _snapshot_path()
    temp = None
    try:
        metrics = result["metrics"]
        preview = {k: metrics[k] for k in (
            "bankroll", "cash", "profit", "roi", "win_rate", "settled", "open_exposure",
            "current_drawdown", "max_drawdown", "breakdown", "history"
        )}
        # Keep initial HTML bounded without truncating the live chart.
        if len(preview["history"]) > 1000:
            preview["history"] = None
        payload = dict(
            format=1, as_of=as_of, metrics=preview,
            settings={k: result["settings"][k] for k in
                      ("start", "stake", "game_cap", "daily_cap", "paused")},
        )
        with _cache_lock:
            current = _snapshot()
            if current and current["as_of"] >= as_of:
                return
            with tempfile.NamedTemporaryFile(mode="w", dir=target.parent,
                                             encoding="utf-8", delete=False) as f:
                temp = Path(f.name)
                json.dump(payload, f, allow_nan=False)
            os.replace(temp, target)
    except (OSError, ValueError, TypeError, KeyError):
        logging.getLogger(__name__).warning("Unable to save adaptive overview", exc_info=True)
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass


def warm_overview():
    """Refresh an existing account at most once per minute from the scanner."""
    try:
        if not lab.database_path().is_file():
            return
        saved = _snapshot()
        if saved and time.time() - saved["as_of"] < 60:
            return
        started = time.time()
        _, settings, positions, _ = lab.rows(include_counts=False)
        _save_snapshot(dict(settings=settings, metrics=replay.metrics(positions, settings)), started)
    except Exception:
        logging.getLogger(__name__).exception("Adaptive preview refresh failed")


@router.get("/adaptive-lab", include_in_schema=False)
def page(request: Request):
    html = (Path(__file__).resolve().parents[1] / "static/adaptive_lab.html").read_text(
        encoding="utf-8"
    )
    try:
        private(request)
    except HTTPException:
        saved = None
    else:
        saved = _snapshot()
    if saved:
        safe = json.dumps(saved, allow_nan=False).replace("<", "\\u003c")
        html = html.replace("<!--overview-preview-->",
                            f'<script id="preview" type="application/json">{safe}</script>')
    return HTMLResponse(html, headers={"Cache-Control": "private, no-store"})


@api.get("/preview")
def preview():
    return JSONResponse(_snapshot(), headers={"Cache-Control": "private, no-store"})


def dashboard_read(fn):
    @wraps(fn)
    def read(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except HTTPException:
            raise
        except Exception as exc:
            logging.getLogger(__name__).exception("Adaptive lab %s failed", fn.__name__)
            if isinstance(exc, sqlite3.Error) and getattr(exc, "sqlite_errorcode", 0) in (5, 6):
                raise HTTPException(503, "Paper database busy. Retry shortly.") from exc
            code = getattr(exc, "sqlite_errorname", None) or type(exc).__name__
            raise HTTPException(500, f"Lab {fn.__name__} failed ({code}). Check the server traceback.") from exc
    return read


@api.get("")
@dashboard_read
def summary(quick: bool = False):
    started = time.time()
    activity = {}
    version, c, positions, rejected = lab.rows(activity=activity, include_counts=not quick)
    result = dict(
        version=version,
        activity=activity,
        settings=c,
        positions=None if quick else positions,
        rejected=rejected,
        metrics=replay.metrics(positions, c),
        paper_only=True,
    )
    if quick:
        from starlette.background import BackgroundTask

        return JSONResponse(result, headers={"Cache-Control": "private, no-store"},
                            background=BackgroundTask(_save_snapshot, result, started))
    return result


@api.get("/positions")
@dashboard_read
def position_list():
    activity = {}
    version, _, positions, _ = lab.rows(activity=activity, include_counts=False)
    return JSONResponse(dict(version=version, positions=positions, activity=activity))


@api.get("/activity")
@dashboard_read
def activity_counts(through: int, version: int, first: int):
    # Decisions and versions are immutable once committed. The upper ID keeps
    # counts aligned with the overview even while the scanner appends rows.
    counts = Counter()
    detected = invalid = cursor = 0
    while cursor < through:
        with lab.database(read_only=True) as db:
            batch = db.execute(
                "SELECT id, version, decision FROM observations "
                "WHERE id > ? AND id <= ? ORDER BY id LIMIT 4096",
                (cursor, through),
            ).fetchall()
        if not batch:
            break
        cursor = batch[-1]["id"]
        for row in batch:
            if row["version"] is not None and first <= row["version"] <= version:
                detected += 1
            decision = lab._metadata(row["decision"])
            reason = decision.get("reason")
            if not decision:
                invalid += 1
            elif isinstance(reason, str):
                counts[reason] += 1
    return dict(rejected=dict(counts), detected=detected, invalid_decisions=invalid)


@api.get("/risk")
@dashboard_read
def risk():
    _, c, p, _ = lab.rows(include_counts=False)
    return replay.bootstrap(p, c["start"])


@api.get("/logs")
@dashboard_read
def logs(before: int = 9223372036854775807, version: Optional[int] = None, first: Optional[int] = None):
    with lab.database(read_only=True) as db:
        return [
            dict(x)
            for x in db.execute(
                "SELECT * FROM observations WHERE id<? AND (? IS NULL OR version BETWEEN ? AND ?) ORDER BY id DESC LIMIT 100",
                (before, version, first if first is not None else version, version),
            )
        ]


@api.get("/export/{kind}")
@dashboard_read
def export(kind: str):
    if kind not in ("positions", "observations", "settings"):
        raise HTTPException(404)
    with lab.database(read_only=True) as db:
        cur = db.execute("SELECT * FROM " + kind + " ORDER BY 1")
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow([c[0] for c in cur.description])
        writer.writerows(cur)
    return Response(
        out.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="adaptive_{kind}.csv"'},
    )


@api.post("/void")
def void_market(body: dict):
    try:
        lab.confirm_void(body["game_id"], body["market_id"], body["evidence"])
        return {"saved": True}
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from exc


@api.post("/settings")
def settings(body: dict):
    try:
        lab.save_settings(body, expected_version=body.pop("expected_version", None))
        return {"saved": True}
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from exc


@api.post("/replay")
async def backtest(request: Request):
    data = bytearray()
    async for part in request.stream():
        data.extend(part)
        if len(data) > 16_000_000:
            raise HTTPException(413, "File exceeds 16 MB")
    try:
        body = json.loads(data)
        return await run_in_threadpool(replay.evaluate, body["csv"], body["options"])
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise HTTPException(422, f"Invalid replay input: {exc}") from exc


router.include_router(api)


@router.get("/live-reader", include_in_schema=False)
def reader_page():
    return HTMLResponse(
        (Path(__file__).resolve().parents[1] / "static" / "reader.html").read_text(encoding="utf-8"),
        headers={"Cache-Control":"no-store"},
    )


@router.get("/api/adaptive/reader", dependencies=[Depends(private)])
@dashboard_read
def reader_data(request: Request):
    from . import reader

    with lab.database(read_only=True) as db:
        v,c = lab.settings(db)
        try:
            data = reader.query(db, request.query_params, v, c)
        except (ValueError, OverflowError) as exc:
            raise HTTPException(422,"Invalid reader filter or version") from exc
    return JSONResponse(data, headers={"Cache-Control":"private, no-store"})

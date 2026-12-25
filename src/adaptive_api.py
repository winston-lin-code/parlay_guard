"""Private dashboard, exports and offline replay endpoints for the paper lab."""

import csv
import io
import json
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, Response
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


@router.get("/adaptive-lab", include_in_schema=False)
def page():
    return FileResponse(
        Path(__file__).resolve().parents[1] / "static/adaptive_lab.html"
    )


@api.get("")
def summary():
    activity = {}
    version, c, positions, rejected = lab.rows(activity=activity)
    return dict(
        version=version,
        activity=activity,
        settings=c,
        positions=positions,
        rejected=rejected,
        metrics=replay.metrics(positions, c),
        paper_only=True,
    )


@api.get("/risk")
def risk():
    _, c, p, _ = lab.rows()
    return replay.bootstrap(p, c["start"])


@api.get("/logs")
def logs(before: int = 9223372036854775807, version: Optional[int] = None, first: Optional[int] = None):
    with lab.database() as db:
        return [
            dict(x)
            for x in db.execute(
                "SELECT * FROM observations WHERE id<? AND (? IS NULL OR version BETWEEN ? AND ?) ORDER BY id DESC LIMIT 100",
                (before, version, first if first is not None else version, version),
            )
        ]


@api.get("/export/{kind}")
def export(kind: str):
    if kind not in ("positions", "observations", "settings"):
        raise HTTPException(404)
    with lab.database() as db:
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

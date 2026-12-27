"""Simulated exchange only. No keys, network or order endpoints."""

import socket
from datetime import datetime, timezone, timedelta
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from src import adaptive_execution as ex
from src import adaptive_lab as lab

NOW = datetime(2026, 12, 26, 23, tzinfo=timezone.utc)
TIP = NOW - timedelta(minutes=12)
EVENT = "nba-gs-ny-2026-12-26"


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setattr(
        socket.socket, "connect", lambda *args: pytest.fail("Unexpected network")
    )
    monkeypatch.setenv("PG_PAPER_EV_DB", str(tmp_path / "paper.sqlite"))
    monkeypatch.setattr(ex, "now", lambda: NOW)
    game = dict(espn_id="1", period=1, clock="08:30", tip=TIP)
    books = {
        key: dict(
            timestamp=NOW.timestamp() * 1000,
            min_order_size=1,
            asks=[dict(price=px, size=500)],
        )
        for key, px in [("a", 0.40), ("b", 0.55)]
    }
    market = dict(
        conditionId="fixture",
        question="GS vs NY: O/U 210.5",
        sportsMarketType="totals",
        line=210.5,
    )
    r = lab.capture(
        game,
        market,
        [("a", "Under", 0.8), ("b", "Over", 0.2)],
        (0, 1),
        books,
        NOW,
        "live",
        "NBA",
        "GS @ NY",
        EVENT,
        "9–10",
    )[0]
    lab.save_settings({"min_ev": 0.001})  # Create active v2.
    lab.ingest([dict(r, reader=True, clean_pass=True)], now=NOW)
    with ex.closing(ex.read_lab()) as db:
        approved = ex.settings(db)
    (signal,) = ex.new_signals(0, approved)
    contract = dict(
        slug="total-gs-ny",
        gameStartTime=TIP.isoformat(),
        active=True,
        closed=False,
        sportsMarketType="basketball_team_full_game_total",
        marketType="totals",
        line="210.5",
        marketSides=[
            dict(description="Under", long=True, tradable=True),
            dict(description="Over", long=False, tradable=True),
        ],
        minimumTradeQty=1,
        orderPriceMinTickSize=".01",
        question="Total 210.5",
        description="Overtime is included",
    )
    event = dict(slug=EVENT, active=True, closed=False, markets=[contract])
    book = dict(
        marketSlug=contract["slug"],
        state="MARKET_STATE_OPEN",
        transactTime=NOW.isoformat(),
        bids=[dict(px=dict(currency="USD", value=".48"), qty=500)],
    )
    monkeypatch.setattr(
        ex.us, "public", lambda path, **kw: dict(event=event, marketData=book)
    )
    scores = dict(
        id="1",
        date=TIP.isoformat(),
        competitions=[
            dict(
                status=dict(
                    type=dict(name="STATUS_IN_PROGRESS", state="in"),
                    clock=507,
                    period=1,
                ),
                competitors=[
                    dict(homeAway="home", score="10", team=dict(abbreviation="NY")),
                    dict(homeAway="away", score="9", team=dict(abbreviation="GS")),
                ],
            )
        ],
    )
    monkeypatch.setattr(ex.feed, "scores", lambda *a: [scores])
    exchange = Mock()
    exchange.orders.list.return_value = {"orders": []}
    usd = dict(currency="USD", buyingPower="100", openOrders=0)
    exchange.account.balances.return_value = dict(balances=[usd])
    exchange.portfolio.positions.return_value = dict(positions={}, eof=True)
    exchange.orders.preview.side_effect = lambda obj: dict(order=obj["request"])
    exchange.orders.create.return_value = dict(id="simulated")
    with ex.closing(ex.ledger(tmp_path / "test.sqlite")) as store:
        yield SimpleNamespace(**locals())


def attempt(s, live=True):
    return ex.execute(s.store, s.exchange, s.signal, s.approved, live, ex.current)


def test_preview_and_automatic_reversal(session):
    s = session
    assert attempt(s, False)[0] == "Preview only"
    s.exchange.orders.create.assert_not_called()
    assert attempt(s)[0].startswith("Submitted")
    body = s.exchange.orders.create.call_args.args[0]
    assert body["quantity"] == 9 and body["price"]["value"] == "0.48"
    assert body["intent"] == "ORDER_INTENT_BUY_SHORT"
    assert body["tif"] == "TIME_IN_FORCE_FILL_OR_KILL"
    assert body["manualOrderIndicator"] == "MANUAL_ORDER_INDICATOR_AUTOMATIC"
    with pytest.raises(ex.Skip):
        attempt(s)
    s.exchange.orders.create.assert_called_once()
    s.exchange.orders.retrieve.return_value = dict(
        order=dict(body, id="simulated", state="ORDER_STATE_FILLED", cumQuantity="9")
    )
    ex.reconcile(s.store, s.exchange)
    assert (
        s.store.execute("select state from attempts").fetchone()[0]
        == "ORDER_STATE_FILLED"
    )


def test_uncertain_order_blocks_after_restart(session):
    s = session
    s.exchange.orders.create.side_effect = TimeoutError()
    with pytest.raises(ex.Halt):
        attempt(s)
    with ex.closing(ex.ledger(s.tmp_path / "test.sqlite")) as reopened:
        with pytest.raises(ex.Halt):
            ex.reconcile(reopened, s.exchange)
    s.exchange.orders.create.assert_called_once()


@pytest.mark.parametrize(
    "reason",
    [
        "stale",
        "quote",
        "score",
        "settings",
        "feed",
        "wallet",
        "unknown",
        "preview",
        "depth",
        "clock",
        "line",
        "open",
        "version",
    ],
)
def test_fail_closed(session, reason):
    s = session
    if reason == "stale":
        s.signal[1]["detected"] = (NOW - timedelta(minutes=2)).isoformat()
    if reason == "quote":
        s.book["bids"][0]["px"]["value"] = ".35"
    if reason == "score":
        s.scores["competitions"][0]["competitors"][0]["score"] = "11"
    if reason == "settings":
        lab.save_settings({"paused": True})
    if reason == "feed":
        s.signal[1]["clean_pass"] = False
    if reason == "wallet":
        s.usd["buyingPower"] = "0.05"
    if reason == "unknown":
        s.exchange.portfolio.positions.return_value["eof"] = False
    if reason == "preview":
        s.exchange.orders.preview.side_effect = lambda obj: dict(
            order=dict(obj["request"], quantity=500)
        )
    if reason == "depth":
        s.book["bids"] = []
    if reason == "clock":
        s.scores["competitions"][0]["status"]["period"] = 2
    if reason == "line":
        s.contract["line"] = "220.5"
    if reason == "open":
        s.usd["openOrders"] = 1
    if reason == "version":
        lab.save_settings({"stake": 0.01})
    with pytest.raises((ex.Halt, ex.Skip, ex.us.WagerError)):
        attempt(s)
    s.exchange.orders.create.assert_not_called()


def test_single_live_session_and_read_only_status(session):
    from src.inplay_api import reader_activity

    s = session
    with ex.closing(
        ex.ledger(lab.database_path().with_name("adaptive_us_orders.sqlite3"))
    ) as store:
        with ex.ownership(store, 1, True) as beat:
            beat()
            assert b"Live automation active" in reader_activity().body
            with pytest.raises(ex.Halt):
                with ex.ownership(store, 1, True):
                    pytest.fail()
        assert b"Live automation active" not in reader_activity().body


def test_shrinking_balance_blocks_before_submission(session):
    s = session
    s.exchange.account.balances.side_effect = [
        dict(balances=[s.usd]),
        dict(balances=[dict(s.usd, buyingPower=10)]),
    ]
    with pytest.raises(ex.Skip):
        attempt(s)
    s.exchange.orders.create.assert_not_called()


def test_only_new_signals_and_no_remote_reconfiguration(session):
    s = session
    assert ex.new_signals(s.signal[0], s.approved) == []
    lab.save_settings({"stake": 0.02})
    with pytest.raises(ex.Halt):
        ex.new_signals(s.signal[0], s.approved)


def test_preview_only_is_default(monkeypatch, tmp_path):
    (tmp_path / "private.env").touch()
    monkeypatch.setattr(
        ex.sys, "argv", ["pg", "--env-file", str(tmp_path / "private.env")]
    )
    run = Mock()
    monkeypatch.setattr(ex, "run", run)
    client = Mock()
    monkeypatch.setattr(ex, "live_client", client)
    ex.main()
    run.assert_called_once()
    factory, live, profile = run.call_args.args
    assert live is False and profile is None
    client.assert_not_called()
    assert factory() is client.return_value.return_value
    client.assert_called_once_with(tmp_path / "private.env")


def test_sdk_transport_is_offline(session, monkeypatch):
    import base64
    import json
    import httpx

    sdk = pytest.importorskip("polymarket_us")
    sent = []

    def fake(req):
        path = req.url.path
        if path == "/v1/account/balances":
            data = dict(balances=[session.usd])
        elif path == "/v1/orders/open":
            data = dict(orders=[])
        elif path == "/v1/portfolio/positions":
            data = dict(positions={}, eof=True)
        elif path == "/v1/order/preview":
            data = dict(order=json.loads(req.content)["request"])
        elif path == "/v1/orders":
            sent.append(json.loads(req.content))
            data = dict(id="fake")
        elif path == "/v1/order/fake":
            data = dict(
                order=dict(
                    sent[0], id="fake", state="ORDER_STATE_FILLED", cumQuantity=9
                )
            )
        else:
            pytest.fail(path)
        return httpx.Response(200, json=data)

    stub = httpx.Client(transport=httpx.MockTransport(fake))
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: stub)
    with sdk.PolymarketUS(
        key_id="test", secret_key=base64.b64encode(bytes(32)).decode(), max_retries=0
    ) as exchange:
        session.exchange = exchange
        attempt(session, False)
        assert not sent
        attempt(session)
        ex.reconcile(session.store, exchange)
        assert len(sent) == 1 and sent[0]["quantity"] == 9


def test_wallet_resizes_and_preexisting_positions(session):
    s = session
    s.usd["buyingPower"] = "50"
    assert attempt(s, False)[1]["quantity"] == 4
    s.exchange.portfolio.positions.return_value["positions"] = {
        "contract": {"netPosition": "2", "marketMetadata": {"eventSlug": EVENT}}
    }
    with pytest.raises(ex.Skip):
        attempt(s)
    s.exchange.orders.create.assert_not_called()


def test_moneyline_maps_team_and_rejects_wrong_orientation(session):
    s = session
    r, d = s.signal[1:]
    r.update(
        market_type="moneyline",
        market="GS vs NY",
        side="NY",
        bound=["margin", "home", 0],
    )
    d.update(action="enable", side="NY", probability=r["probability"], bound=r["bound"])
    s.contract.update(
        marketType="moneyline",
        sportsMarketType="basketball_team_full_game_winner",
        marketSides=[
            dict(team=dict(abbreviation="NY"), long=True, tradable=True),
            dict(team=dict(abbreviation="GS"), long=False, tradable=True),
        ],
    )
    s.book["offers"] = [dict(px=dict(currency="USD", value=".39"), qty=200)]
    assert attempt(s, False)[1]["side"] == "NY"
    d["bound"] = ["margin", "away", 0]
    with pytest.raises(ex.Skip):
        attempt(s)
    s.exchange.orders.create.assert_not_called()


def test_five_percent_live_budget_ignores_unrelated_positions(session):
    s = session
    s.usd["buyingPower"] = "98.94"
    with s.store:
        s.store.execute(
            """INSERT INTO attempts(game,event,budget,payload,state)
                        VALUES ('NBA:2','nba-second','6.50','{"marketSlug":"game-two"}','ORDER_STATE_FILLED')"""
        )
    s.exchange.portfolio.positions.return_value["positions"] = {
        "game-two": dict(
            netPosition="13",
            marketMetadata=dict(eventSlug="nba-second"),
            cost=dict(currency="USD", value="6.48"),
        ),
        "other": dict(
            netPosition="5",
            marketMetadata=dict(eventSlug="unrelated"),
            cost=dict(currency="USD", value="4.50"),
        ),
    }
    funds = ex.wallet(s.exchange, EVENT, store=s.store)
    cfg = lab.DEFAULT | dict(profile="all_percent_5")
    assert sum(funds) == ex.D("105.42")
    assert ex.budget(s.store, cfg, funds) == ex.D("5.27")
    assert ex.budget(s.store, cfg, (ex.D("81"), ex.D("19"))) == ex.D("1")
    assert ex.budget(s.store, cfg, (ex.D("80"), ex.D("20"))) == 0


def test_profile_mismatch_prevents_exchange_access(session):
    factory = Mock()
    with pytest.raises(ex.Halt, match="Wrong strategy"):
        ex.run(factory, True, "all_percent_5")
    factory.assert_not_called()


@pytest.mark.parametrize("version", [1, 3])
def test_real_orders_require_active_v2(session, version):
    assert session.approved[0] == 2
    with lab.database() as db:
        if version == 1:
            db.execute("DELETE FROM settings WHERE version=2")
        else:
            db.execute("INSERT INTO settings SELECT 3,body FROM settings WHERE version=2")
    factory = Mock()
    with pytest.raises(ex.Halt, match="require active strategy v2"):
        ex.run(factory, True)
    factory.assert_not_called()
    session.approved = (version, session.approved[1])
    with pytest.raises(ex.Halt, match="require active strategy v2"):
        attempt(session)
    session.exchange.orders.create.assert_not_called()


def test_reject_mislabeled_v2_signal(session):
    with lab.database() as db:
        db.execute("UPDATE observations SET version=1")
    assert ex.new_signals(0, session.approved) == []
    with pytest.raises(ex.Skip, match="No longer pending"):
        attempt(session)
    session.exchange.orders.create.assert_not_called()


def test_real_status_separates_attempts_and_fills(session):
    from src.inplay_api import reader_activity
    import json

    def status():
        return json.loads(reader_activity().body)

    assert "No active" in status()["execution"]
    with ex.closing(ex.ledger(lab.database_path().with_name("adaptive_us_orders.sqlite3"))) as db:
        with db:
            db.executemany("INSERT INTO attempts(game,version,state) VALUES(?,?,?)", [
                ("old", 1, "ORDER_STATE_FILLED"), ("new", 2, "ORDER_STATE_FILLED"),
                ("unknown", 2, "pending"), ("missed", 2, "ORDER_STATE_EXPIRED"),
            ])
        with ex.ownership(db, 2, True):
            data = status()
            assert data["v2_orders"] == {"attempts": 3, "filled": 1}
            assert "Live automation active" in data["execution"]
            assert "unconfirmed" in data["execution"]


def test_local_check_never_opens_exchange(tmp_path, monkeypatch, capsys):
    path = tmp_path / "local.env"
    path.touch()
    factory = Mock()
    monkeypatch.setattr(ex, "live_client", lambda path: factory)
    monkeypatch.setattr(ex.sys, "argv", ["pg", "--env-file", str(path), "--check-config"])
    ex.main()
    factory.assert_not_called()
    assert "format OK" in capsys.readouterr().out
    monkeypatch.setattr(ex.sys, "argv", ex.sys.argv + ["--live"])
    with pytest.raises(SystemExit) as error:
        ex.main()
    assert error.value.code == 2
    factory.assert_not_called()


def test_missing_file_and_redacted_errors(tmp_path, monkeypatch):
    path = tmp_path / "missing.env"
    with pytest.raises(ex.Halt, match="not found"):
        ex.credential_factory(path)
    path.touch()
    monkeypatch.setattr(ex, "live_client", Mock(side_effect=ValueError("private marker")))
    with pytest.raises(ex.Halt, match="Invalid credential file") as error:
        ex.credential_factory(path)
    assert "private marker" not in str(error.value)


@pytest.mark.parametrize("count", [0, 2])
def test_usd_count_diagnostic(count):
    exchange = Mock()
    exchange.account.balances.return_value = {"balances": [{"currency": "USD"}] * count}
    with pytest.raises(ex.Halt, match=f"received {count}"):
        ex.wallet(exchange)


def test_heartbeat_expires_and_recovers(session):
    import json
    from src.inplay_api import reader_activity

    path = lab.database_path().with_name("adaptive_us_orders.sqlite3")
    with ex.closing(ex.ledger(path)) as store:
        with ex.ownership(store, 2, True) as beat:
            with store:
                store.execute("UPDATE live_session SET beat=beat-35")
            data = json.loads(reader_activity().body)
            assert data["executor"]["age"] >= 35
            assert "unknown" in data["execution"]
            beat()
            assert json.loads(reader_activity().body)["executor"]["age"] < 30
        assert "executor" not in json.loads(reader_activity().body)


@pytest.mark.parametrize("live", [False, True])
def test_idle_watch_reports_live_only(session, monkeypatch, capsys, live):
    clock = Mock(monotonic=Mock(side_effect=[0, 0, 0, 10, 30, 30]),
                 sleep=Mock(side_effect=[None, None, KeyboardInterrupt]))
    monkeypatch.setattr(ex, "time", clock)
    monkeypatch.setattr(ex, "new_signals", Mock(return_value=[]))
    with pytest.raises(KeyboardInterrupt):
        ex.watch(session.store, session.exchange, session.approved, 0, NOW, live, Mock())
    output = capsys.readouterr().out
    assert output.count("REAL MONEY v2") == (2 if live else 0)
    if live:
        assert "3 checks · 0 signals reviewed" in output
    session.exchange.orders.create.assert_not_called()

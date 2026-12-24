"""Submit and record one automatic Polymarket US order per NHL or MLB game."""

from contextlib import closing
from decimal import Decimal, InvalidOperation, ROUND_DOWN
import json
from pathlib import Path
import sqlite3
from urllib.parse import quote as url_quote

from .inplay_scan import utc
from .pro_live_ev import MAX_BOOK_AGE, now
from .live_kelly import TRADE_CAP, Wallet, limit_for_quote

LIVE_BANKROLL = Decimal("50.00")
STAKE_FRACTION = TRADE_CAP
OPEN_FRACTION = Decimal(".20")
LIVE_STAKE = LIVE_BANKROLL * STAKE_FRACTION
DEFAULT_LIVE_DB = Path("data/live_orders/pro_halftime.sqlite3")
FILLED = "ORDER_STATE_FILLED"
CLOSED_STATES = {"ORDER_STATE_CANCELED", "ORDER_STATE_REJECTED", "ORDER_STATE_EXPIRED"}
RESOLUTION = "ACTIVITY_TYPE_POSITION_RESOLUTION"


def wallet_budget(exchange):
    """Use account-wide exposure so existing positions consume the same budget."""
    balances = exchange.account.balances()["balances"]
    usd, = (balance for balance in balances if balance["currency"] == "USD")
    cash = Decimal(str(usd["buyingPower"]))
    reserved = Decimal(str(usd["openOrders"]))
    positions = exchange.portfolio.positions({"limit": 100})
    if positions.get("nextCursor") or positions.get("eof") is False:
        raise ValueError("Incomplete position snapshot")
    open_cost = reserved
    for position in positions["positions"].values():
        if Decimal(position.get("netPositionDecimal") or position["netPosition"]):
            cost = position["cost"]
            if cost["currency"] != "USD":
                raise ValueError("Unexpected position currency")
            open_cost += abs(Decimal(cost["value"]))
    if not all(value.is_finite() and value >= 0 for value in (cash, reserved, open_cost)):
        raise ValueError("Invalid wallet totals")
    equity = min(LIVE_BANKROLL, cash + open_cost)
    cap = max(Decimal(0), min(equity * STAKE_FRACTION, cash, equity * OPEN_FRACTION - open_cost))
    return Wallet(equity, cap.quantize(Decimal(".01"), rounding=ROUND_DOWN))


def wallet_stake(exchange):
    return wallet_budget(exchange).cap


def position_quantity(position):
    return Decimal(position.get("netPositionDecimal") or position["netPosition"])


def usd_amount(amount):
    value = Decimal(amount["value"])
    if amount["currency"] != "USD" or not value.is_finite():
        raise ValueError("Expected a finite USD amount")
    return value


def exchange_settlement(detail, activity):
    """Attribute a resolution only if its position matches the runner's fill."""
    resolution = activity.get("positionResolution") or {}
    before, after = resolution.get("beforePosition") or {}, resolution.get("afterPosition") or {}
    resolved_at = utc(resolution.get("updateTime"))
    opened = utc(detail["recorded_at"])
    if activity.get("type") != RESOLUTION or not resolved_at or not opened or resolved_at < opened:
        return None
    if (before.get("marketMetadata") or {}).get("slug") != detail["market_slug"]:
        return None
    try:
        if position_quantity(before) != Decimal(detail["filled_position"]) or position_quantity(after):
            return None
        pnl = usd_amount(after["realized"]) - usd_amount(before["realized"])
    except (KeyError, TypeError, ValueError, InvalidOperation):
        return None
    return {
        "settled_at": resolved_at.isoformat(), "realized_pnl": str(pnl),
        "outcome": "win" if pnl > 0 else "loss" if pnl < 0 else "even",
    }


class HalftimeOrders:
    def __init__(self, path, exchange_client):
        self.path = path
        self.exchange_client = exchange_client
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as store, store:
            store.execute("""CREATE TABLE IF NOT EXISTS pro_halftime_orders (
                league TEXT NOT NULL, official_game_id TEXT NOT NULL, event TEXT NOT NULL UNIQUE,
                recorded_at TEXT NOT NULL, state TEXT NOT NULL, detail TEXT NOT NULL,
                PRIMARY KEY (league, official_game_id)
            )""")

    def connect(self):
        return sqlite3.connect(self.path, timeout=5)

    def recent(self, limit=20):
        with closing(self.connect()) as store:
            return [{**json.loads(detail), "state": state} for state, detail in store.execute(
                "SELECT state, detail FROM pro_halftime_orders ORDER BY recorded_at DESC, event LIMIT ?", (limit,)
            )]

    def refresh_results(self):
        """Fetch exchange confirmations and persist results without placing orders."""
        with closing(self.connect()) as store:
            rows = store.execute("SELECT event, state, detail FROM pro_halftime_orders").fetchall()
        pending = [(event, state, json.loads(raw)) for event, state, raw in rows]
        pending = [(event, state, detail) for event, state, detail in pending
                   if detail.get("order_id") and not detail.get("settlement") and state not in CLOSED_STATES]
        updates = []
        if not pending:
            return
        with self.exchange_client() as exchange:
            for event, state, detail in pending:
                if state != FILLED or "filled_position" not in detail:
                    order = exchange.orders.retrieve(detail["order_id"])["order"]
                    if order.get("id") != detail["order_id"] or order.get("marketSlug") != detail["market_slug"]:
                        continue
                    state = order.get("state") or state
                    if state == FILLED and order.get("cumQuantity") and order.get("intent") in (
                            "ORDER_INTENT_BUY_LONG", "ORDER_INTENT_BUY_SHORT"):
                        sign = 1 if order["intent"] == "ORDER_INTENT_BUY_LONG" else -1
                        detail["filled_position"] = str(sign * Decimal(str(order["cumQuantity"])))
                if state == FILLED and "filled_position" in detail:
                    result = exchange.portfolio.activities({
                        "marketSlug": detail["market_slug"], "types": [RESOLUTION], "limit": 20,
                    })
                    for activity in result["activities"]:
                        if settlement := exchange_settlement(detail, activity):
                            detail["settlement"] = settlement
                            break
                updates.append((state, json.dumps(detail), event))
        with closing(self.connect()) as store, store:
            store.executemany("UPDATE pro_halftime_orders SET state=?, detail=? WHERE event=?", updates)

    def dashboard(self):
        entries = self.recent(limit=-1)
        current, history = [], []
        record = {"wins": 0, "losses": 0, "even": 0, "realized_pnl": Decimal(0)}
        for entry in entries:
            quote = entry["quote"]
            if quote.get("market_url"):
                entry["market_url"] = quote["market_url"]
            elif entry.get("market_slug"):
                entry["market_url"] = (f"https://polymarket.us/sports/{url_quote(entry['league'], safe='')}/"
                                       f"{url_quote(entry['event'], safe='')}?marketSlug="
                                       f"{url_quote(entry['market_slug'], safe='')}")
            if settlement := entry.get("settlement"):
                counter = {"win": "wins", "loss": "losses", "even": "even"}[settlement["outcome"]]
                record[counter] += 1
                record["realized_pnl"] += Decimal(settlement["realized_pnl"])
                history.append(entry)
            elif entry["state"] in CLOSED_STATES:
                history.append(entry)
            else:
                current.append(entry)
        return {"record": {**record, "realized_pnl": str(record["realized_pnl"])},
                "current": current, "history": history}

    def account_positions(self):
        """Return open positions from the whole account for the dashboard."""
        positions = []
        params = {"limit": 100}
        with self.exchange_client() as exchange:
            while True:
                page = exchange.portfolio.positions(params)
                for market, position in page["positions"].items():
                    quantity = position_quantity(position)
                    if not quantity:
                        continue
                    meta = position.get("marketMetadata") or {}
                    event = meta.get("eventSlug")
                    positions.append({
                        "title": meta.get("title") or market,
                        "outcome": meta.get("outcome"),
                        "quantity": str(abs(quantity)),
                        "direction": "Long" if quantity > 0 else "Short",
                        "market_url": (
                            f"https://polymarket.us/event/{url_quote(event, safe='')}"
                            f"?marketSlug={url_quote(meta.get('slug') or market, safe='')}"
                        ) if event else None,
                    })
                cursor = page.get("nextCursor")
                if not cursor or page.get("eof"):
                    return positions
                if cursor == params.get("cursor"):
                    raise ValueError("Repeated position cursor")
                params["cursor"] = cursor

    def stake_cap(self):
        wallet = self.wallet()
        return wallet.cap if wallet else None

    def wallet(self):
        try:
            with self.exchange_client() as exchange:
                return wallet_budget(exchange)
        except Exception:
            return None

    def place(self, entry, payload):
        quote = entry["quote"]
        quoted = utc(quote["quote_utc"])
        if quoted is None or not 0 <= (now() - quoted).total_seconds() <= MAX_BOOK_AGE:
            return {"status": "quote_expired_before_order"}
        if Decimal(quote["total_estimate"]) > LIVE_STAKE:
            return {"status": "outside_live_stake_cap"}

        body = {**payload, "manualOrderIndicator": "MANUAL_ORDER_INDICATOR_AUTOMATIC"}
        detail = {**entry, "market_slug": body["marketSlug"]}
        key = entry["league"], str(entry["official_game_id"])
        with closing(self.connect()) as store:
            # Acquire the exchange client before reserving a slot. A client setup failure
            # cannot result in an order and should leave the game eligible for a later scan.
            with self.exchange_client() as exchange:
                with store:
                    store.execute("BEGIN IMMEDIATE")
                    if store.execute("""SELECT 1 FROM pro_halftime_orders
                        WHERE (league=? AND official_game_id=?) OR event=?""",
                                     (*key, entry["event"])).fetchone():
                        return {"status": "live_order_already_attempted"}
                    if store.execute("""SELECT 1 FROM pro_halftime_orders
                        WHERE state IN ('pending', 'unknown', 'submitted')""").fetchone():
                        return {"status": "unresolved_live_order"}
                    try:
                        wallet = wallet_budget(exchange)
                        cap = limit_for_quote(quote, wallet)
                    except Exception:
                        return {"status": "live_wallet_unavailable"}
                    if Decimal(quote["total_estimate"]) > cap:
                        return {"status": "outside_live_wallet_cap"}
                    detail["wallet_stake_cap"] = str(cap)
                    detail["wallet_equity"] = str(wallet.equity)
                    cursor = store.execute("""INSERT INTO pro_halftime_orders VALUES (?, ?, ?, ?, 'pending', ?)
                        ON CONFLICT DO NOTHING""", (*key, entry["event"], entry["recorded_at"], json.dumps(detail)))
                    if cursor.rowcount == 0:
                        return {"status": "live_order_already_attempted"}

                # The reservation stays committed if the request or process fails after this point.
                if not 0 <= (now() - quoted).total_seconds() <= MAX_BOOK_AGE:
                    with store:
                        store.execute("DELETE FROM pro_halftime_orders WHERE league=? AND official_game_id=?", key)
                    return {"status": "quote_expired_before_order"}

                state = "unknown"
                try:
                    result = exchange.orders.create(body)
                    order_id = result.get("id")
                    if isinstance(order_id, str) and order_id:
                        detail["order_id"] = order_id
                        state = "submitted"
                        executions = result.get("executions") or []
                        if executions:
                            reported = (executions[-1].get("order") or {}).get("state")
                            if isinstance(reported, str) and reported:
                                state = reported
                except Exception:
                    # A missing response may still mean the exchange received the order.
                    pass
                with store:
                    store.execute("UPDATE pro_halftime_orders SET state=?, detail=? WHERE league=? AND official_game_id=?",
                                  (state, json.dumps(detail), *key))
        return {"status": "live_order_unknown" if state == "unknown" else "live_order_recorded", "state": state}

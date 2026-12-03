"""Prospective auto-paper-only strategy tests: no exchange client or network access."""
from datetime import datetime, timedelta, timezone

import pytest

from src import paper_strategies as lab
from src import paper_ev


NOW = datetime(2026, 12, 3, 19, 30, tzinfo=timezone.utc)


def make_snapshot(*specs, at=NOW):
    games = []
    picks = []
    for i, spec in enumerate(specs):
        name, probability, price = spec
        event = "nba-aaa-bbb-2026-12-03-" + name
        token = "token-" + name
        games.append({"event": event, "slug": event, "sport": "Basketball", "league": "NBA",
                      "title": name + " @ BBB", "start_utc": (at + timedelta(hours=2)).isoformat()})
        picks.append({"event": event, "matchup": name + " @ BBB", "side": name,
                      "market": "Winner", "market_type": "moneyline",
                      "phase": "pregame", "token_id": token,
                      "probability": probability, "break_even_probability": price,
                      "quote_utc": at.isoformat(), "screened_ev": .10})
    return {"games": games, "opportunities": picks}


def trades(path, name):
    with lab.connect(path) as db:
        lab.init(db)
        return lab._by_strategy(db, name)


def test_original_paper_manual_ledger_is_unchanged(tmp_path):
    path = tmp_path / "lab.sqlite"
    paper_ev.record(make_snapshot(("one", .8, .5)), "clob:token-one", path=path, now=NOW)
    lab.tick(make_snapshot(("one", .8, .5)), path=path, now=NOW)
    with lab.connect(path) as db:
        assert db.execute("SELECT count(*) FROM trades").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM auto_strategy_trades").fetchone()[0] > 1


def test_all_positive_versus_5_and_10_percent_filters(tmp_path):
    path = tmp_path / "lab.sqlite"
    # Small +EV: screened p .46, price .45 -> +2.22%.
    # Strong +EV: screened p .85, price .70 -> +21.43%.
    slate = make_snapshot(("small", .51, .45), ("strong", .90, .70))
    lab.tick(slate, path=path, now=NOW)
    assert {r["side"] for r in trades(path, "all_flat")} == {"small", "strong"}
    assert [r["side"] for r in trades(path, "ev5_kelly")] == ["strong"]
    assert [r["side"] for r in trades(path, "ev10_kelly")] == ["strong"]
    assert [r["side"] for r in trades(path, "high_both")] == ["strong"]
    assert trades(path, "all_kelly_fixed")
    assert trades(path, "all_kelly")
    assert trades(path, "tiers_fixed")
    assert trades(path, "tiers_compound")
    assert trades(path, "tiers_kelly")


def test_tier_increases_only_when_both_confidence_and_ev_increase():
    low = {"screened_probability": .60, "screened_ev": .05, "unit_cost": .50}
    medium = {"screened_probability": .70, "screened_ev": .06, "unit_cost": .55}
    high = {"screened_probability": .82, "screened_ev": .16, "unit_cost": .60}
    elite = {"screened_probability": .92, "screened_ev": .30, "unit_cost": .65}
    assert [lab.tier(r)[0] for r in (low, medium, high, elite)] == [
        "low", "medium", "high", "elite"]
    for mode in ("tier_fixed", "tier_percent", "tier_kelly"):
        strategy = lab.INDEX[{"tier_fixed":"tiers_fixed", "tier_percent":"tiers_compound",
                              "tier_kelly":"tiers_kelly"}[mode]]
        values = [lab.stake_size(strategy, r, 100)[0] for r in (low, medium, high, elite)]
        assert values == sorted(values)
        assert values[0] < values[-1]
    assert lab.tier({"screened_probability": .95, "screened_ev": .01})[0] == "low"
    assert lab.tier({"screened_probability": .30, "screened_ev": .99})[0] == "low"


def test_kelly_fixed_base_versus_compounding(tmp_path):
    path = tmp_path / "lab.sqlite"
    slate = make_snapshot(("strong", .90, .70))
    lab.tick(slate, path=path, now=NOW)
    for name in ["all_kelly_fixed", "all_kelly"]:
        assert trades(path, name)[0]["stake"] == 2.0
    selection = trades(path, "all_kelly")[0]
    lab.settle(selection["id"], "win", path=path, now=NOW + timedelta(minutes=1))
    future = NOW + timedelta(days=1)
    lab.tick(make_snapshot(("new", .90, .70), at=future), path=path, now=future)
    assert trades(path, "all_kelly_fixed")[0]["stake"] == pytest.approx(2.0)
    # Compounding will use 2% of equity after the first trade won.
    assert trades(path, "all_kelly")[0]["stake"] > 2.0


def test_duplicate_entries_and_stale_quotes_are_rejected(tmp_path):
    path = tmp_path / "lab.sqlite"
    slate = make_snapshot(("strong", .90, .70))
    first = lab.tick(slate, path=path, now=NOW)
    second = lab.tick(slate, path=path, now=NOW)
    assert first["inserted"] > 0
    assert second["inserted"] == 0
    before = len(trades(path, "all_flat"))
    later = NOW + timedelta(minutes=3)
    assert lab.tick(slate, path=path, now=later)["candidates"] == 0
    assert len(trades(path, "all_flat")) == before


def test_pause_and_resume_persist(tmp_path):
    path = tmp_path / "lab.sqlite"
    lab.set_enabled(False, path=path)
    lab.tick(make_snapshot(("a", .90, .70)), path=path, now=NOW)
    assert len(trades(path, "all_flat")) == 0
    assert not lab.dashboard(path=path)["enabled"]
    lab.set_enabled(True, path=path)
    lab.tick(make_snapshot(("a", .90, .70)), path=path, now=NOW)
    assert len(trades(path, "all_flat")) == 1


def test_daily_and_open_exposure_limits(tmp_path):
    path = tmp_path / "lab.sqlite"
    names = [(str(x), .95, .55) for x in range(40)]
    lab.tick(make_snapshot(*names), path=path, now=NOW)
    all_flat = trades(path, "all_flat")
    assert sum(r["stake"] for r in all_flat) <= 5.001  # 5% day one
    assert all(r["stake"] <= 3.001 for r in all_flat)
    assert lab.dashboard("all_flat", path)["stats"]["all_flat"]["open_stake"] <= 20.001


def test_one_confirmation_applies_to_same_selection_across_strategies(tmp_path):
    path = tmp_path / "lab.sqlite"
    lab.tick(make_snapshot(("strong", .90, .70)), path=path, now=NOW)
    row = trades(path, "all_kelly")[0]
    result = lab.settle(row["id"], "win", path=path, now=NOW + timedelta(hours=2))
    assert result["settled_count"] >= 8
    assert all(r["status"] == "win" for r in trades(path, "all_flat"))
    assert lab.dashboard("all_kelly", path)["stats"]["all_kelly"]["settled_roi"] > 0
    assert lab.dashboard("ev10_kelly", path)["stats"]["ev10_kelly"]["wins"] == 1
    with pytest.raises(paper_ev.PaperError, match="already been settled"):
        lab.settle(row["id"], "win", path=path)


def test_void_and_half_resolution_provide_correct_returns(tmp_path):
    path = tmp_path / "lab.sqlite"
    lab.tick(make_snapshot(("strong", .90, .70)), path=path, now=NOW)
    lab.settle(trades(path, "all_flat")[0]["id"], "half", path=path, now=NOW)
    stats = lab.dashboard("all_flat", path)["stats"]["all_flat"]
    assert stats["halves"] == 1
    # $2 at 70c, settlement at half-payout 50c -> loss.
    assert stats["settled_roi"] == pytest.approx((.5 / .7) - 1)
    later = NOW + timedelta(days=1)
    lab.tick(make_snapshot(("second", .90, .70), at=later), path=path, now=later)
    lab.settle(trades(path, "all_flat")[0]["id"], "void", path=path, now=later)
    assert lab.dashboard("all_flat", path)["stats"]["all_flat"]["voids"] == 1


def test_all_strategy_csv_includes_strategy_and_sport(tmp_path):
    path = tmp_path / "lab.sqlite"
    lab.tick(make_snapshot(("strong", .90, .70)), path=path, now=NOW)
    text = lab.csv_export(path)
    assert "strategy_id" in text.splitlines()[0]
    assert "all_flat" in text
    assert "NBA" in text
    assert "auto_strategy_trades" not in text


def test_settings_reject_non_booleans(tmp_path):
    with pytest.raises(paper_ev.PaperError):
        lab.set_enabled("yes", path=tmp_path / "test.db")


def test_strategy_settings_not_dependent_on_real_exchange_credentials(monkeypatch, tmp_path):
    monkeypatch.delenv("POLYMARKET_KEY_ID", raising=False)
    monkeypatch.delenv("POLYMARKET_SECRET_KEY", raising=False)
    lab.tick(make_snapshot(("fresh", .9, .7)), path=tmp_path / "s.db", now=NOW)
    assert len(trades(tmp_path / "s.db", "all_kelly")) == 1

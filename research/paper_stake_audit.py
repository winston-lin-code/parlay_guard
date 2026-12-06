"""Replay each auto-paper wallet from its original journal, writing separate JSON."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from research.high_conf_staking_replay import read_source, when
from src import paper_ev, paper_strategies as lab

VERSION = "paper-stake-audit-v1"
SETTLED = {"win": 1., "loss": 0., "half": .5, "void": None}


def quote_limit(row):
    if row.get("stake_breakdown"):
        return json.loads(row["stake_breakdown"])["limits"]["quote cap"], "recorded"
    prefix = row["opportunity_key"].split(":")[0]
    if prefix in ("clob", "us-half"):
        return {"clob": 10., "us-half": 2.}[prefix], "legacy source cap"
    return row["stake"], "legacy conservative bound (original paper stake)"


def replay_wallet(rows, strategy):
    """Replay all tiers so their original wallet interactions are represented."""
    events = []
    for row in rows:
        entry = when(row["opened_utc"])
        result = when(row["settled_utc"])
        if (entry is None or (row["status"] != "open" and
                (row["status"] not in SETTLED or result is None or result < entry))):
            raise ValueError(f"Invalid journal timestamps or outcome for row {row['id']}")
        events.append((entry, 0, row["id"], row))
        if row["status"] in SETTLED:
            events.append((result, 1, row["id"], row))

    realized = open_cost = 0.
    daily = defaultdict(float)
    audited = {}
    for time, settlement, row_id, row in sorted(events):
        if settlement:
            corrected = audited[row_id]["hypothetical"]
            stake = corrected["stake"]
            face = SETTLED[row["status"]]
            payout = stake if face is None else stake * face / row["price"]
            corrected.update(payout=payout, realized_pnl=payout - stake)
            open_cost -= stake
            realized += payout - stake
            continue
        day = time.astimezone(paper_ev.EASTERN).date()
        equity = lab.BASE + realized
        maximum, provenance = quote_limit(row)
        candidate = {**row, "unit_cost": row["price"], "screened_ev": row["ev"],
                     "max_quote_cost": maximum}
        sizing = lab.stake_breakdown(strategy, candidate, equity, equity - open_cost,
                                     daily[day], open_cost)
        stake = sizing["stake"]
        daily[day] += stake
        open_cost += stake
        audited[row_id] = {
            "original_paper": row,
            "hypothetical": {**row, "stake": stake, "tier": sizing["tier"], "payout": None,
                             "realized_pnl": None, "stake_breakdown": sizing},
            "quote_cap_provenance": provenance,
            "stake_delta": round(stake - row["stake"], 2),
        }
    entries = list(audited.values())
    high_tier = [a for a in entries if "high" in
                 (a["original_paper"]["tier"], a["hypothetical"]["tier"])]
    return {
        "original_paper_metrics": lab._metrics(rows),
        "hypothetical_metrics": lab._metrics([a["hypothetical"] for a in entries
                                             if a["hypothetical"]["stake"] > 0]),
        "changed_stakes": sum(a["stake_delta"] != 0 for a in entries),
        "high_tier_comparison": {
            "matched_rows": len(high_tier),
            "original_stake": sum(a["original_paper"]["stake"] for a in high_tier),
            "hypothetical_stake": sum(a["hypothetical"]["stake"] for a in high_tier),
            "original_pnl": sum(a["original_paper"]["realized_pnl"] or 0. for a in high_tier),
            "hypothetical_pnl": sum(a["hypothetical"]["realized_pnl"] or 0. for a in high_tier),
        },
        "entries": entries,
    }


def audit(rows, source):
    groups = defaultdict(list)
    for source_row in rows:
        row = dict(source_row)
        row["id"] = int(row["id"])
        for key in ("probability", "screened_probability", "price", "ev", "stake",
                    "payout", "realized_pnl"):
            row[key] = float(row[key]) if row[key] not in ("", None) else None
        groups[row["strategy_id"]].append(row)
    return {
        "version": VERSION, "source": source, "journal_rows": len(rows), "paper_only": True,
        "journal_rows_sha256": hashlib.sha256(json.dumps(
            sorted(rows, key=lambda row: int(row["id"])), sort_keys=True).encode()).hexdigest(),
        "method": "Recorded entries only, full history per wallet, entry IDs break ties. "
                  "Same-time entries precede settlements. No new signals or exchange fills.",
        "wallets": {key: replay_wallet(group, lab.INDEX[key]) for key, group in groups.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--db", type=Path)
    source.add_argument("--csv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, provenance = read_source(args.db or (None if args.csv else paper_ev.database_path()),
                                   args.csv)
    if not rows:
        parser.error(f"No auto-paper journal rows ({provenance}). Supply the ledger or full CSV.")
    report = audit(rows, provenance)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"Replayed {len(rows)} original paper rows across {len(report['wallets'])} wallets.")


if __name__ == "__main__":
    main()

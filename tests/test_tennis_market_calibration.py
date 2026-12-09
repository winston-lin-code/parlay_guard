"""Synthetic fixtures only: these are not historical Polymarket results."""
import csv
from datetime import datetime, timezone
import pytest
from src import tennis_market_calibration as m

def test_exact_checkpoints():
    for score,period,expected in [
        ("6-6:0-0","TB1","S1:6-6"),
        ("6-4, 4-6, 0-0:0-0","S3","S3:0-0"),
        ("4-6, 6-4, 3-3:0-0","S3","S3:3-3"),
        ("6-4, 4-6, 5-5:0-0","S3","S3:5-5"),
        ("6-4, 4-6, 6-6:0-0","TB3","S3:6-6"),
        ("6-4, 4-6, 6-6:1-0","TB3",None),
        ("6-4, 4-6, 6-6","TB3",None),
        ("6-4, 6-4, 0-0:0-0","S3",None),
        ("6-4, 4-6, 0-0:0-0","TB3",None),
    ]:
        assert m.checkpoint({"score_text":score,"period_text":period}) == expected

def test_short_quote_orientation():
    ts=datetime.now(timezone.utc).isoformat()
    book={"marketSlug":"test", "state":"MARKET_STATE_OPEN","transactTime":ts,
          "bids":[{"px":{"currency":"USD","value":".61"},"qty":"15"}],
          "offers":[{"px":{"currency":"USD","value":".65"},"qty":"10"}]}
    bid,ask,depth=m.quotes(book,{"slug":"test"},False)
    assert bid == pytest.approx(.35)
    assert ask == pytest.approx(.39)
    assert depth == 15

def test_report_excludes_unknown_and_void(tmp_path):
    db=m.connect(tmp_path/"db.sqlite")
    ts=datetime.now(timezone.utc).isoformat()
    for i,payout in enumerate([1,0,None,.5]):
        event=f"fixture{i}"
        db.execute("INSERT INTO prior VALUES (?,?,?,?,?,?,?,?,?)",
                   (event,"ATP","market",1,.25,ts,ts,"Dog",1))
        db.execute("INSERT INTO checkpoint VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (event,"S3:6-6",ts,ts,ts,"6-4,4-6,6-6:0-0","TB3",
                    .38,.40,.39,10,1,.05))
        if payout is not None:
            db.execute("INSERT INTO result VALUES (?,?,?,?)",(event,payout,"synthetic",ts))
    db.commit()
    p=tmp_path/"report.csv"
    m.report(db,p,.05,.01)
    with p.open() as f:
        row=next(r for r in csv.DictReader(f) if r["league"]=="ATP")
    assert int(row["captured"])==4
    assert int(row["settled_binary"])==2
    assert int(row["unresolved"])==1
    assert int(row["void_or_half"])==1
    assert float(row["actual_win_rate"])==pytest.approx(.5)
    assert float(row["actual_minus_market_mid"])==pytest.approx(.11)
    assert float(row["gross_roi"])==pytest.approx(.25)

import numpy as np
import pandas as pd
import pytest

from tennis_recent_lab import History, bankroll, first_break, live_features


def test_first_break_ignores_tiebreak_and_counts_completed_game():
    hold = (0, 0, False, [(0, 0)] * 4, (1, 0))
    mini_break = (0, 1, True, [(0, 1)] * 7, (6, 7))
    regular_break = (1, 0, False, [(1, 0)] * 4, (2, 0))
    assert first_break([[hold], [mini_break], [hold, regular_break]]) == (2, 1, 0, (2, 0), 19)
    assert first_break([[hold], [hold], [hold, mini_break]]) is None


def test_live_stats_ignore_post_entry_points():
    prefix = [(1, 2, 1, 0, False, True)]
    assert live_features(prefix, 0, 1) == live_features(prefix + [(2, 2, 0, 1, True, False)], 0, 1)


def test_history_rejects_same_day_or_future_observations():
    history = History()
    date = pd.Timestamp('2022-01-01')
    players = ('a', 'b')
    before = history.snapshot(players, 'hard', date)
    history.update([(players, 'hard', 0, [np.ones(4, dtype=int), np.ones(4, dtype=int)])], date)
    assert before['historical_serve_n'] == 0
    for cutoff in (date, date-pd.Timedelta(days=1)):
        with pytest.raises(AssertionError):
            history.snapshot(players, 'hard', cutoff)
    assert history.snapshot(players, 'hard', date+pd.Timedelta(days=1))['historical_serve_n'] == 1


def test_date_only_settlement_reserves_cash_and_pays_per_share():
    batch = [('m1', .8, .4, .48, .50, 1), ('m2', .8, .4, .48, .50, 0)]
    summary, positions, ledger = bankroll([batch, []], 200, .6, detail=True)
    assert summary['cash_skips'] == 1
    assert summary['final_bankroll'] == 320
    assert summary['maximum_simultaneous_exposure'] == 120
    assert summary['daily_compounded_roi'] == pytest.approx((320/200)**.5-1)
    assert positions[0]['transaction_cost'] == pytest.approx(.02)
    assert positions[0]['payout'] == 240
    assert ledger[0]['entry_cash'] == 80
    assert ledger[0]['unsettled_cost_basis'] == 120


def test_duplicate_positions_are_rejected():
    position = ('same', .8, .4, .48, .50, 1)
    with pytest.raises(AssertionError):
        bankroll([[position, position]], 200, .1, detail=True)



def test_original_modifier_bands_and_worked_example():
    from tennis_recent_lab import drawdown_multiplier, losing_streak_multiplier, probability_multiplier

    assert [drawdown_multiplier(v, 200) for v in (200, 190.01, 190, 180, 170)] == [1, 1, .75, .5, .25]
    assert [losing_streak_multiplier(n) for n in (0, 2, 3, 4, 5)] == [1, 1, .5, .5, .25]
    assert [probability_multiplier(p) for p in (.6, .7, .8, .82, .9, 1.)] == [.25, .5, .75, .75, 1, 1]
    assert 200 * .05 * drawdown_multiplier(180, 200) * losing_streak_multiplier(3) * probability_multiplier(.82) == 1.875


def test_streak_modifier_sees_same_starting_state_for_all_entries_on_a_day():
    def event(i, won=0):
        return (str(i), .9, .4, .48, .50, won)

    days = [[event(1), event(2)], [event(3), event(4, 1), event(5), event(6)],
            [event(7)], [event(8), event(9)]]
    _, positions, ledger = bankroll(days, 200, .05, detail=True, modifier_mask='010')
    assert [p['losing_streak_multiplier'] for p in positions] == [1] * 7 + [.5, .5]
    assert [p['opening_settled_losing_streak'] for p in positions] == [0, 0, 2, 2, 2, 2, 2, 3, 3]
    assert positions[-1]['cost_basis'] == pytest.approx(ledger[-1]['opening_cash'] * .05 * .5)


def test_grid_runs_each_verified_modifier_combination():
    from types import SimpleNamespace

    from tennis_recent_lab import grid

    rows = grid(SimpleNamespace(surface='all', quick=False))
    assert len(rows) == 4 * 6 * 6 * 4 * 8
    assert {row[-1] for row in rows} == {f'{i:03b}' for i in range(8)}

import pandas as pd
import pytest

from gridguard.data.oedi import Channel
from gridguard.forecast import baselines, completed_power, evaluate

AC = Channel(82607, "InvPAC", "AC power", "kW", 0.5, 0.0)


def minutes(start: str, count: int) -> pd.DataFrame:
    local = pd.date_range(start, periods=count, freq="min")
    return pd.DataFrame(
        {
            "metric_id": AC.metric_id,
            "measured_on": local,
            "utc_measured_on": local + pd.Timedelta(hours=5),
            "value": range(count),
        }
    )


@pytest.mark.parametrize("date", ["2017-01-01", "2017-06-01"])
def test_publication_boundary_and_offset(date):
    raw = minutes(date, 10)
    power = completed_power(raw.iloc[::-1], AC)
    assert power.index[0] == pd.Timestamp(date + " 05:05Z")
    assert power.tolist() == [1.0, 3.5]
    raw.loc[3, "utc_measured_on"] -= pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="UTC-5"):
        completed_power(raw, AC)


def test_no_backfill_or_duplicate_minutes():
    raw = minutes("2017-06-01", 10)
    power = completed_power(raw.drop(index=2), AC)
    assert pd.isna(power.iloc[0])
    assert power.iloc[1] == 3.5
    with pytest.raises(ValueError, match="unique"):
        completed_power(pd.concat([raw, raw.iloc[:1]]), AC)


def test_all_horizons_ignore_unpublished_minutes():
    raw = minutes("2017-06-01", 2 * 1440)
    original = completed_power(raw, AC)
    issues = original.index[287:290]
    raw.loc[raw.utc_measured_on >= issues[-1].tz_localize(None), "value"] = 0
    changed = completed_power(raw, AC)
    assert changed.iloc[-1] != original.iloc[-1]
    for horizon in range(5, 241, 5):
        before = baselines(original, issues, horizon)
        pd.testing.assert_frame_equal(before, baselines(changed, issues, horizon))
        assert before.iloc[0].previous_day_kw == original.iloc[horizon // 5 - 1]
        assert before.iloc[0].persistence_kw == original.iloc[287]


def test_fallbacks_and_invalid_horizon():
    power = completed_power(minutes("2017-06-01", 10).drop(index=6), AC)
    predictions = baselines(power, power.index, 5)
    assert predictions.previous_day_source.tolist() == ["persistence", "zero"]
    assert predictions.previous_day_kw.tolist() == [1.0, 0.0]
    with pytest.raises(ValueError, match="horizon"):
        baselines(power, power.index, 1445)


def test_score_identical_targets_without_treating_unknown_power_as_zero():
    power = completed_power(minutes("2017-06-01", 28 * 60), AC)
    power.iloc[-1] = float("nan")
    scores = evaluate(power)
    assert len(scores) == 48
    assert scores.iloc[0].samples == 1
    assert scores.iloc[0].persistence_mae_kw == 2.5
    assert scores.iloc[0].previous_day_mae_kw == 720
    assert scores.iloc[-1].samples == 0
    assert pd.isna(scores.iloc[-1].previous_day_mae_kw)

"""Causal five-minute solar baselines for raw PVDAQ 4902 telemetry."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gridguard.data.oedi import Channel, resolve_channels
from gridguard.sites.metadata import UTC_OFFSET_HOURS

INTERVAL = pd.Timedelta(minutes=5)
DAY = pd.Timedelta(days=1)


def completed_power(raw: pd.DataFrame, channel: Channel) -> pd.Series:
    """Average five distinct minute samples. Index by earliest assumed publication (UTC)."""
    rows = raw.loc[raw["metric_id"] == channel.metric_id]
    if rows.empty or channel.units != "kW":
        raise ValueError("expected PVDAQ inverter readings in kW")
    local = pd.to_datetime(rows["measured_on"])
    utc = pd.to_datetime(rows["utc_measured_on"], utc=True)
    if not (local - utc.dt.tz_localize(None) == pd.Timedelta(hours=UTC_OFFSET_HOURS)).all():
        raise ValueError("PVDAQ 4902 must use fixed UTC-5 local timestamps")
    if utc.duplicated().any() or not utc.eq(utc.dt.floor("min")).all():
        raise ValueError("expected unique, minute-aligned inverter timestamps")
    kw = channel.apply(rows["value"])
    kw = kw.where(np.isfinite(kw)).clip(lower=0)
    samples = pd.Series(kw.to_numpy(), index=pd.DatetimeIndex(utc), name="solar_kw")
    groups = samples.sort_index().resample(INTERVAL, closed="left", label="right")
    return groups.mean().where(groups.count() == 5).rename_axis("published_at")


def baselines(power: pd.Series, issues: pd.DatetimeIndex, horizon_min: int) -> pd.DataFrame:
    """Predict one lead time for each issue using two explicitly lagged lookups."""
    if issues.tz is None or not issues.equals(issues.floor(INTERVAL)):
        raise ValueError("issue times must be timezone-aware and five-minute aligned")
    if type(horizon_min) is not int or horizon_min not in range(5, 241, 5):
        raise ValueError("horizon must be 5 to 240 minutes in five-minute steps")
    issues = issues.tz_convert("UTC")
    targets = issues + pd.Timedelta(minutes=horizon_min)
    # targets - DAY is always earlier than issuance for these 48 horizons.
    latest = power.reindex(issues)
    yesterday = power.reindex(targets - DAY).to_numpy()
    persistence = latest.fillna(0.0).to_numpy()
    source = np.where(latest.isna(), "zero", "persistence")
    return pd.DataFrame(
        {
            "target_end": targets,
            "persistence_kw": persistence,
            "persistence_source": source,
            "previous_day_kw": np.where(pd.isna(yesterday), persistence, yesterday),
            "previous_day_source": np.where(pd.isna(yesterday), source, "previous_day"),
        },
        index=issues.rename("issued_at"),
    )


def evaluate(power: pd.Series) -> pd.DataFrame:
    """Reserve one history day and use only issue times with a full four-hour horizon."""
    first = power.index.min() - INTERVAL + DAY
    last = power.index.max() - 48 * INTERVAL
    if last < first:
        raise ValueError("provide at least 28 hours of consecutive PVDAQ data")
    issues = pd.date_range(first, last, freq=INTERVAL)
    rows = []
    for horizon in range(5, 241, 5):
        predictions = baselines(power, issues, horizon)
        actual = power.reindex(predictions["target_end"]).to_numpy()
        valid = np.isfinite(actual)
        row = {"horizon_min": horizon, "samples": int(valid.sum())}
        for model in ("persistence", "previous_day"):
            error = predictions[f"{model}_kw"].to_numpy()[valid] - actual[valid]
            row[f"{model}_mae_kw"] = float(np.abs(error).mean()) if valid.any() else None
            row[f"{model}_fallbacks"] = int(
                (predictions.loc[valid, f"{model}_source"] != model).sum()
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path, help="PVDAQ system 4902 metrics parquet")
    parser.add_argument("days", nargs="+", type=Path, help="consecutive raw daily parquet files")
    args = parser.parse_args()
    metrics = pd.read_parquet(args.metrics)
    if not metrics["system_id"].eq(4902).all():
        parser.error("expected system 4902 metrics")
    channel = resolve_channels(metrics).ac_power
    days = []
    for path in args.days:
        raw = pd.read_parquet(path)
        local = pd.to_datetime(raw["measured_on"])
        if local.dt.normalize().nunique() != 1:
            parser.error(f"{path} must contain one local day")
        start = local.min().normalize().tz_localize("UTC") - pd.Timedelta(hours=UTC_OFFSET_HOURS)
        ends = pd.date_range(start + INTERVAL, periods=288, freq=INTERVAL)
        days.append(completed_power(raw, channel).reindex(ends))
    power = pd.concat(days).sort_index()
    expected = pd.date_range(
        power.index.min(),
        periods=288 * len(days),
        freq=INTERVAL,
    )
    if not power.index.equals(expected):
        parser.error("expected consecutive local days from midnight through 23:59")
    if len(days) < 2:
        parser.error("provide at least two consecutive days")
    scores = evaluate(power)
    print(
        json.dumps(
            {
                "source": "NREL/OEDI PVDAQ 4902",
                "channel": channel.describe(),
                "scale": channel.scale,
                "offset": channel.offset,
                "pipeline": "solar-baselines-v1",
                "aggregation": "clip negative kW to zero, mean of five valid minutes, no gap filling",
                "input_sha256": {
                    str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [args.metrics, *args.days]
                },
                "first_interval_start_utc": (power.index.min() - INTERVAL).isoformat(),
                "last_interval_end_utc": power.index.max().isoformat(),
                "missing_intervals": int(power.isna().sum()),
                "publication": "assumed at end of five-minute mean, UTC",
                "scores": scores.astype(object).where(scores.notna(), None).to_dict("records"),
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()

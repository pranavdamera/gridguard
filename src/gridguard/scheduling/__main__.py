"""Offline fixture and replay report."""

import argparse
import hashlib
import json
import random
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .engine import STEP, Frame, Job, Pool, Resources, Sample, State, edf, fifo, replay

START = datetime(2017, 1, 1, 17, tzinfo=UTC)


def fixture(seed: int, loss: bool) -> tuple[Pool, tuple[Job, ...], tuple[Sample, ...]]:
    rng = random.Random(seed)
    pool = Pool(Resources(16, 2, 64), 60, latency_ticks=1, solar_capacity_kw=50)
    jobs = [
        Job("critical", "batch_inference", 2, 0, 1200, 1200, Resources(4, 1, 16), 40, False),
        Job("train", "training", 1, 0, 2100, 900, Resources(8, 1, 32), 50, True, 60),
    ]
    profiles = {
        "training": (Resources(8, 1, 32), 50, 60),
        "batch_inference": (Resources(4, 1, 16), 40, 0),
        "embedding": (Resources(4, 1, 16), 25, 30),
        "preprocessing": (Resources(8, 0, 16), 15, 15),
    }
    kinds = list(profiles) * 2
    rng.shuffle(kinds)
    for i, kind in enumerate(kinds):
        resources, kw, checkpoint = profiles[kind]
        urgent = kind == "batch_inference"
        arrival = rng.randint(5, 9) * STEP
        runtime = rng.choice([150, 300] if urgent else [300, 450, 600, 900])
        slack = STEP if urgent else rng.randint(0, 5) * STEP
        jobs.append(
            Job(
                f"{kind}-{i}",
                kind,
                2 if urgent else 1,
                arrival,
                arrival + runtime + slack,
                runtime,
                resources,
                kw,
                not urgent,
                checkpoint,
            )
        )
    return pool, tuple(jobs), tuple(Sample(10 if loss and i == 1 else 50, 60) for i in range(18))


def metrics(frames: tuple[Frame, ...], states: tuple[State, ...], grid_cap_kw: int) -> dict:
    end = frames[-1].time + timedelta(seconds=STEP)
    return dict(
        completed=sum(s.status == "done" for s in states),
        missed=sum(
            (s.completed_at or end) > frames[0].time + timedelta(seconds=s.job.deadline_s)
            or (
                s.completed_at is None
                and end == frames[0].time + timedelta(seconds=s.job.deadline_s)
            )
            for s in states
        ),
        remaining_s=sum(s.remaining_s for s in states),
        checkpoint_charged_s=sum(
            d.checkpoint_s for f in frames for d in f.decisions if d.action == "pause"
        ),
        checkpoint_paid_s=sum(p.checkpoint_s for f in frames for p in f.progress),
        proposed_overloads=sum(f.proposed_deficit_kw > 0 for f in frames),
        overrides=sum(d.source == "engine" for f in frames for d in f.decisions),
        infeasible_ticks=sum(bool(f.infeasible) for f in frames),
        executed_breaches=sum(f.peak_grid_kw > grid_cap_kw for f in frames),
        peak_grid_kw=max(f.peak_grid_kw for f in frames),
        grid_kwh=sum(f.grid_kwh for f in frames),
        cost_usd=sum(f.cost_usd for f in frames),
    )


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))


def revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _pauses(frame: Frame) -> list[str]:
    return [
        f"{d.id} ({d.reason}, +{d.checkpoint_s}s)" for d in frame.decisions if d.action == "pause"
    ]


def print_comparison(pool: Pool, jobs: tuple[Job, ...], trace: tuple[Sample, ...]) -> None:
    runs = [replay(pool, jobs, trace, policy, start=START) for policy in (fifo, edf)]
    left, right = (frames for frames, _ in runs)
    print(
        f"{len(jobs)} jobs  |  {pool.capacity.gpus} GPUs  |  {pool.grid_cap_kw} kW grid cap  |  UTC"
    )
    first_difference = True
    for a, b in zip(left, right, strict=True):
        if first_difference and a.progress != b.progress:
            first_difference = False
            print(f"\n{a.time:%H:%M}  First difference in executed work")
            for name, frame in (("FIFO", a), ("EDF", b)):
                work = ", ".join(f"{p.id} ({p.work_s}s)" for p in frame.progress)
                print(f"{name:<5} {work or 'idle'}")

        # Show shared pauses once. Compare actual interruptions, not policy labels.
        if a.proposed_deficit_kw == b.proposed_deficit_kw and a.proposed_deficit_kw:
            print(
                f"\n{a.time:%H:%M}  Solar {a.physical.solar_kw} kW, "
                f"proposed load exceeds available power by {a.proposed_deficit_kw} kW."
            )
        if (
            a.proposed_deficit_kw == b.proposed_deficit_kw
            and _pauses(a) == _pauses(b)
            and a.progress == b.progress
        ):
            events = (("Both", a),)
        else:
            events = (("FIFO", a), ("EDF", b))
        for name, frame in events:
            if paused := _pauses(frame):
                print(f"{frame.time:%H:%M}  {name:<5} Paused {', '.join(paused)}")
            if frame.proposed_deficit_kw:
                active = ", ".join(p.id for p in frame.progress) or "none"
                print(f"             Running: {active}. Peak import {frame.peak_grid_kw} kW.")
            for progress in frame.progress:
                if progress.checkpoint_s:
                    print(
                        f"{frame.time:%H:%M}  {name:<5} {progress.id} spent "
                        f"{progress.checkpoint_s}s on checkpoint overhead, {progress.work_s}s on work."
                    )
    if first_difference:
        print("\nBoth policies executed identical work.")

    print("\nPolicy   Done   Missed   Work left   Checkpoint   Overrides   Breaches   Cost USD")
    for name, (frames, states) in zip(("FIFO", "EDF"), runs, strict=True):
        m = metrics(frames, states, pool.grid_cap_kw)
        print(
            f"{name:<6} {m['completed']:>3}/{len(jobs)} {m['missed']:>7} "
            f"{m['remaining_s']:>10}s {m['checkpoint_paid_s']:>11}s "
            f"{m['overrides']:>11} {m['executed_breaches']:>10} {m['cost_usd']:>10.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulated Ashburn batch replay, synthetic inputs, known runtimes"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--solar-loss", action="store_true")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true")
    output.add_argument(
        "--summary", action="store_true", help="Compare key events and final metrics"
    )
    args = parser.parse_args()
    pool, jobs, trace = fixture(args.seed, args.solar_loss)
    if args.summary:
        print(
            f"GridGuard  |  Simulated Ashburn  |  Synthetic inputs, known runtimes  |  Seed {args.seed}"
        )
        print_comparison(pool, jobs, trace)
        return
    inputs = dict(
        pool=asdict(pool),
        jobs=list(map(asdict, jobs)),
        trace=list(map(asdict, trace)),
        start=START,
        tick_s=STEP,
    )
    report = dict(
        scenario="synthetic-ashburn-loss" if args.solar_loss else "synthetic-ashburn",
        seed=args.seed,
        model=None,
        known_runtimes=True,
        revision=revision(),
        inputs=inputs,
        input_sha256=hashlib.sha256(canonical(inputs).encode()).hexdigest(),
        runs={},
    )
    if not args.json:
        print(report["scenario"], "known runtimes, seed", args.seed)
    for policy in (fifo, edf):
        frames, states = replay(pool, jobs, trace, policy, start=START)
        summary = metrics(frames, states, pool.grid_cap_kw)
        if args.json:
            report["runs"][policy.__name__] = dict(
                frames=list(map(asdict, frames)), states=list(map(asdict, states)), metrics=summary
            )
            continue
        print(policy.__name__.upper())
        for f in frames:
            print(
                f"{f.tick:02} {f.time.isoformat()} solar={f.physical.solar_kw}kW deficit={f.proposed_deficit_kw}kW peak_import={f.peak_grid_kw}kW"
            )
            for d in f.decisions:
                print(
                    f"  {d.source} {d.id} {d.action} ({d.reason}) slack={d.slack_s}s pause_penalty={d.checkpoint_s}s"
                )
            print(
                "  allocated (work + checkpoint)",
                ", ".join(f"{p.id} {p.work_s}s + {p.checkpoint_s}s" for p in f.progress) or "idle",
            )
        print(canonical(summary))
    if args.json:
        print(canonical(report))


if __name__ == "__main__":
    main()

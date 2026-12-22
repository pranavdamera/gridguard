import json
import subprocess
import sys
from dataclasses import replace
from datetime import timedelta

import pytest

from gridguard.scheduling.__main__ import START, fixture, metrics
from gridguard.scheduling.engine import Pool, Proposal, Resources, Sample, edf, fifo, replay

POOL, JOBS, TRACE = fixture(42, True)
CRITICAL, TRAIN = JOBS[:2]


@pytest.mark.parametrize("policy", [fifo, edf])
def test_loss_recovery_and_causality(policy):
    seen = []

    def record(view):
        seen.append(view)
        return policy(view)

    frames, states = replay(POOL, JOBS, TRACE[:4], record, start=START)
    assert seen[0].observation is None
    assert seen[1].observation == TRACE[0]
    assert {s.job.id for s in seen[0].jobs} == {"critical", "train"}
    assert frames[1].proposed_deficit_kw == 20
    override = frames[1].decisions[-1]
    assert (override.source, override.id, override.action, override.deficit_kw) == (
        "engine",
        "train",
        "pause",
        20,
    )
    assert [(p.id, p.work_s) for p in frames[1].progress] == [("critical", 300)]
    assert frames[2].decisions[-1].action == "resume"
    assert frames[2].progress[-1].work_s == 240
    assert sum(p.checkpoint_s for f in frames for p in f.progress) == 60
    assert next(s for s in states if s.job.id == "critical").completed_at == START + timedelta(
        seconds=1200
    )
    assert next(s for s in states if s.job.id == "train").remaining_s == 60
    changed = TRACE[:3] + (Sample(0, -10),)
    assert replay(POOL, JOBS, changed, policy, start=START)[0][:3] == frames[:3]
    assert replay(POOL, JOBS, TRACE[:4], policy, start=START, speedup=1e9) == (frames, states)


def test_gpu_and_priority():
    pool = Pool(Resources(32, 1, 128), 500)
    urgent = replace(TRAIN, id="z", deadline_s=600)
    for policy, winner in [(fifo, "train"), (edf, "z")]:
        f = replay(pool, (TRAIN, urgent), TRACE[:1], policy, start=START)[0][0]
        assert [p.id for p in f.progress] == [winner]
        assert f.decisions[-1].compute_balance.gpus == -1
        assert f.proposed_deficit_kw == 0
        f = replay(pool, (CRITICAL, urgent), TRACE[:1], policy, start=START)[0][0]
        assert [p.id for p in f.progress] == ["critical"]


def test_mandatory_outage():
    frames, states = replay(
        replace(POOL, grid_cap_kw=20), (CRITICAL, TRAIN), TRACE[:3], fifo, start=START
    )
    assert frames[1].infeasible == ("critical",)
    assert not frames[1].progress
    assert states[0].remaining_s == 600
    assert frames[2].decisions[0].action == "resume"


def test_segments_and_price():
    pool = replace(POOL, grid_cap_kw=100, base_kw=10, solar_capacity_kw=70)
    frame = replay(pool, (CRITICAL, TRAIN), (Sample(0, 60),), fifo, start=START)[0][0]
    assert frame.cost_usd == pytest.approx(0.50)
    frame = replay(
        pool, (replace(CRITICAL, runtime_s=120), TRAIN), (Sample(70, -60),), fifo, start=START
    )[0][0]
    assert frame.grid_kwh == pytest.approx(30 * 120 / 3600)
    assert frame.load_kwh == pytest.approx((100 * 120 + 60 * 180) / 3600)
    assert frame.cost_usd == pytest.approx(-0.06)


def test_invalid_inputs_and_proposals():
    with pytest.raises(ValueError, match="compute"):
        replay(POOL, (replace(TRAIN, resources=Resources(1, 3, 1)),), TRACE, fifo, start=START)
    run = Proposal("critical", True, "test")
    for plan in [
        (run, run),
        (run,),
        (replace(run, id="x"),),
        (replace(run, run=False), Proposal("train", True, "test")),
    ]:
        with pytest.raises(ValueError):
            replay(POOL, JOBS[:2], TRACE, lambda _: plan, start=START)
    with pytest.raises(ValueError, match="compute"):
        replay(
            replace(POOL, capacity=Resources(16, 1, 64)),
            JOBS[:2],
            TRACE,
            lambda _: (run, Proposal("train", True, "test")),
            start=START,
        )


@pytest.mark.parametrize("policy", [fifo, edf])
def test_seeded_invariants(policy):
    for seed in range(30):
        pool, jobs, trace = fixture(seed, True)
        frames, states = replay(pool, jobs, trace, policy, start=START)
        remaining = {j.id: j.runtime_s for j in jobs}
        for f in frames:
            assert all(remaining[d.id] > 0 for d in f.decisions)
            free = pool.capacity
            assert f.peak_grid_kw <= pool.grid_cap_kw
            assert len({p.id for p in f.progress}) == len(f.progress)
            for p in f.progress:
                assert remaining[p.id] > 0
                remaining[p.id] -= p.work_s
                free = free.minus(next(j.resources for j in jobs if j.id == p.id))
                assert free.valid()
        assert remaining == {s.job.id: s.remaining_s for s in states}
        summary = metrics(frames, states, pool.grid_cap_kw)
        assert summary["checkpoint_charged_s"] == summary["checkpoint_paid_s"] + sum(
            s.debt_s for s in states
        )


def test_offline_cli():
    cmd = [sys.executable, "-S", "-m", "gridguard.scheduling", "--solar-loss", "--json"]
    first = subprocess.check_output(cmd, env={"PYTHONPATH": "src"})
    assert first == subprocess.check_output(cmd, env={"PYTHONPATH": "src"})
    runs = json.loads(first)["runs"]
    assert runs["fifo"]["frames"] != runs["edf"]["frames"]
    assert all(r["metrics"]["executed_breaches"] == 0 for r in runs.values())


def test_edf_shorter_remaining_work_breaks_deadline_ties_only():
    pool = Pool(Resources(16, 1, 64), 500)
    long = replace(TRAIN, id="alpha", runtime_s=900, deadline_s=1800)
    short = replace(long, id="beta", runtime_s=300)

    def first(job, policy=edf):
        frames, _ = replay(pool, (short, job), TRACE[:1], policy, start=START)
        return frames[0].progress[0].id

    assert first(long) == "beta"
    assert first(long, fifo) == "alpha"
    assert first(replace(long, deadline_s=1500)) == "alpha"
    assert first(replace(long, priority=2)) == "alpha"
    assert first(replace(long, runtime_s=300)) == "alpha"

    # At tick 2 alpha has only 300 s left, despite its longer original runtime.
    later = replace(short, arrival_s=600, runtime_s=450)
    frames, _ = replay(pool, (later, long), TRACE[:3], edf, start=START)
    assert frames[2].progress[0].id == "alpha"


@pytest.mark.parametrize("policy", [fifo, edf])
def test_defer_new_start_before_breaking_a_commitment(policy):
    new = replace(CRITICAL, id="new", arrival_s=300, deadline_s=900, runtime_s=300)
    frames, states = replay(POOL, (CRITICAL, new), TRACE[:4], policy, start=START)
    shock = frames[1]
    assert [p.id for p in shock.progress] == ["critical"]
    assert not shock.infeasible
    override = shock.decisions[-1]
    assert (override.source, override.id, override.action, override.reason) == (
        "engine",
        "new",
        "wait",
        "power_limit",
    )
    assert all(s.completed_at == START + timedelta(seconds=s.job.deadline_s) for s in states)


def test_summary_shows_actual_allocation_difference_and_pause_cost():
    cmd = [sys.executable, "-S", "-m", "gridguard.scheduling", "--summary"]
    env = {"PYTHONPATH": "src"}
    report = subprocess.check_output([*cmd, "--solar-loss"], env=env, text=True)
    assert "17:05  Solar 10 kW" in report
    assert "17:10  Both  train spent 60s on checkpoint overhead, 240s on work" in report
    assert "17:30  First difference in executed work" in report
    assert "17:40  EDF" in report and "training-6 (compute_limit, +60s)" in report
    assert "17:05  Solar" not in subprocess.check_output(cmd, env=env, text=True)


def test_fixed_power_limit_is_independent_of_future_sunlight():
    pool = replace(POOL, base_kw=10)
    with pytest.raises(ValueError, match="train.*101.*100 kW"):
        replay(pool, (replace(TRAIN, kw=101),), TRACE, fifo, start=START)

    # A short, dark replay is not evidence that this job can never fit.
    job = replace(TRAIN, kw=100)
    dark = (Sample(0, 60),)
    short, _ = replay(pool, (job,), dark, fifo, start=START)
    longer, _ = replay(pool, (job,), dark + TRACE[:1], fifo, start=START)
    assert short[0] == longer[0]
    assert not short[0].progress
    assert longer[1].progress[0].work_s == 300
    with pytest.raises(ValueError, match="solar capacity"):
        replay(pool, (job,), (Sample(51, 60),), fifo, start=START)

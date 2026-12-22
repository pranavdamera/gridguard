"""Five-minute batch replay. Times on job specs are seconds from UTC start."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from math import isfinite

from gridguard.clock import LogicalClock

STEP = 300


@dataclass(frozen=True)
class Resources:
    cores: int
    gpus: int
    memory_gib: int

    def minus(self, other: "Resources") -> "Resources":
        return Resources(
            self.cores - other.cores, self.gpus - other.gpus, self.memory_gib - other.memory_gib
        )

    def valid(self) -> bool:
        return all(type(n) is int and n >= 0 for n in (self.cores, self.gpus, self.memory_gib))


@dataclass(frozen=True)
class Job:
    id: str
    kind: str
    priority: int
    arrival_s: int
    deadline_s: int
    runtime_s: int
    resources: Resources
    kw: int
    interruptible: bool
    checkpoint_s: int = 0


@dataclass(frozen=True)
class State:
    job: Job
    remaining_s: int
    status: str = "queued"
    debt_s: int = 0
    completed_at: datetime | None = None

    @property
    def mandatory(self) -> bool:
        return self.status in ("running", "blocked") and not self.job.interruptible

    def rank(self) -> tuple[bool, int]:
        return (not self.mandatory, -self.job.priority)


@dataclass(frozen=True)
class Pool:
    capacity: Resources
    grid_cap_kw: int
    base_kw: int = 0
    latency_ticks: int = 0
    solar_capacity_kw: int | None = None


@dataclass(frozen=True)
class Sample:
    solar_kw: int
    price_usd_per_mwh: float


@dataclass(frozen=True)
class SchedulerView:
    tick: int
    time: datetime
    pool: Pool
    jobs: tuple[State, ...]
    observed_tick: int | None
    observation: Sample | None


@dataclass(frozen=True)
class Proposal:
    id: str
    run: bool
    reason: str


Policy = Callable[[SchedulerView], tuple[Proposal, ...]]


def allocate(view: SchedulerView, *, deadline: bool) -> tuple[Proposal, ...]:
    def order(s: State) -> tuple:
        j = s.job
        if deadline:
            return (*s.rank(), j.deadline_s, s.remaining_s, j.arrival_s, j.id)
        return (*s.rank(), j.arrival_s, j.id)

    free = view.pool.capacity
    proposals = []
    for state in sorted(view.jobs, key=order):
        job = state.job
        after = free.minus(job.resources)
        if after.valid():
            free = after
            reason = "protected" if state.mandatory else ("edf" if deadline else "fifo")
            proposals.append(Proposal(job.id, True, reason))
        else:
            proposals.append(Proposal(job.id, False, "compute_limit"))
    return tuple(proposals)


def fifo(view: SchedulerView) -> tuple[Proposal, ...]:
    return allocate(view, deadline=False)


def edf(view: SchedulerView) -> tuple[Proposal, ...]:
    return allocate(view, deadline=True)


def validate(view: SchedulerView, proposals: tuple[Proposal, ...]) -> None:
    pending = {s.job.id: s for s in view.jobs}
    free = view.pool.capacity
    previous = None
    for p in proposals:
        s = pending.pop(p.id, None)
        if s is None or type(p.run) is not bool:
            raise ValueError(f"unknown, duplicate or invalid action for {p.id}")
        if previous is not None and previous > s.rank():
            raise ValueError("proposals must respect priority order")
        previous = s.rank()
        after = free.minus(s.job.resources)
        if p.run:
            if not after.valid():
                raise ValueError(f"compute capacity exceeded by {p.id}")
            free = after
        elif s.mandatory or (
            after.valid()
            and any(
                other.run and pending[other.id].rank() > s.rank()
                for other in proposals
                if other.id in pending
            )
        ):
            raise ValueError(f"cannot displace protected job {p.id}")
    if pending:
        raise ValueError(f"missing proposals for {sorted(pending)}")


@dataclass(frozen=True)
class Decision:
    tick: int
    id: str
    source: str
    action: str
    reason: str
    slack_s: int
    checkpoint_s: int
    deficit_kw: int
    compute_balance: Resources


@dataclass(frozen=True)
class Progress:
    id: str
    work_s: int
    checkpoint_s: int


@dataclass(frozen=True)
class Frame:
    tick: int
    time: datetime
    physical: Sample
    observed_tick: int | None
    decisions: tuple[Decision, ...]
    progress: tuple[Progress, ...]
    infeasible: tuple[str, ...]
    proposed_deficit_kw: int
    peak_grid_kw: int
    grid_kwh: float
    load_kwh: float
    cost_usd: float


def enforce(
    view: SchedulerView, proposals: tuple[Proposal, ...], solar_kw: int
) -> tuple[list[Decision], set[str], int]:
    states = {s.job.id: s for s in view.jobs}
    free = view.pool.capacity
    selected = set()
    records = []
    available = view.pool.grid_cap_kw + solar_kw - view.pool.base_kw
    for p in proposals:
        s = states[p.id]
        j = s.job
        balance = free.minus(j.resources)
        if p.run:
            free = balance
            selected.add(j.id)
            available -= j.kw
            action = {
                "queued": "start",
                "running": "continue",
                "paused": "resume",
                "blocked": "resume",
            }[s.status]
        else:
            action = "pause" if s.status == "running" else "wait"
        records.append(
            Decision(
                view.tick,
                j.id,
                "policy",
                action,
                p.reason,
                j.deadline_s - view.tick * STEP - s.remaining_s - s.debt_s,
                j.checkpoint_s,
                0,
                balance,
            )
        )

    deficit = max(0, -available)

    # Lowest priority first within each class. Break ties independently of policy.
    def victim(d: Decision) -> tuple:
        state = states[d.id]
        j = state.job
        # A queued noninterruptible job becomes a commitment only after starting.
        return (state.mandatory, not j.interruptible, j.priority, -j.deadline_s, j.id)

    for d in sorted(records, key=victim):
        if available >= 0:
            break
        if d.id not in selected:
            continue
        s = states[d.id]
        selected.remove(d.id)
        action = "pause" if s.status == "running" else "wait"
        if s.mandatory:
            action = "block"
        records.append(
            replace(
                d,
                source="engine",
                action=action,
                reason="mandatory_infeasible" if action == "block" else "power_limit",
                deficit_kw=-available,
            )
        )
        available += s.job.kw
    return records, selected, deficit


def advance(s: State, action: str, now: datetime) -> tuple[State, Progress | None]:
    if action == "pause":
        return replace(s, status="paused", debt_s=s.debt_s + s.job.checkpoint_s), None
    if action == "block":
        return replace(s, status="blocked" if s.mandatory else s.status), None
    if action == "wait":
        return s, None
    overhead = min(STEP, s.debt_s)
    work = min(STEP - overhead, s.remaining_s)
    left = s.remaining_s - work
    end = None if left else now + timedelta(seconds=overhead + work)
    return State(s.job, left, "running" if left else "done", s.debt_s - overhead, end), Progress(
        s.job.id, work, overhead
    )


def energy(pool: Pool, sample: Sample, loads: list[tuple[int, int]]) -> tuple[int, float, float]:
    load = pool.base_kw + sum(kw for _, kw in loads)
    peak = max(0, load - sample.solar_kw)
    if peak > pool.grid_cap_kw:
        raise RuntimeError("executed grid cap breach")
    grid = total = last = 0
    for end, kw in sorted([*loads, (STEP, 0)]):
        grid += max(0, load - sample.solar_kw) * (end - last)
        total += load * (end - last)
        load -= kw
        last = end
    return peak, grid / 3600, total / 3600


def check_inputs(pool: Pool, jobs: tuple[Job, ...], trace: tuple[Sample, ...]) -> None:
    if not pool.capacity.valid() or not all(
        type(x) is int and x >= 0 for x in (pool.grid_cap_kw, pool.base_kw, pool.latency_ticks)
    ):
        raise ValueError("invalid pool capacity, base or latency")
    if not trace or any(
        type(t.solar_kw) is not int or t.solar_kw < 0 or not isfinite(t.price_usd_per_mwh)
        for t in trace
    ):
        raise ValueError("expected nonnegative integer solar kW and finite prices")
    solar_limit = pool.solar_capacity_kw
    if solar_limit is not None:
        if type(solar_limit) is not int or solar_limit < 0:
            raise ValueError("solar capacity must be nonnegative integer kW")
        if any(t.solar_kw > solar_limit for t in trace):
            raise ValueError(f"trace exceeds declared solar capacity of {solar_limit} kW")
    if len({j.id for j in jobs}) != len(jobs):
        raise ValueError("duplicate job ID")
    for j in jobs:
        if (
            not j.id
            or not j.kind
            or type(j.interruptible) is not bool
            or not all(
                type(x) is int and x >= 0
                for x in (j.priority, j.arrival_s, j.deadline_s, j.runtime_s, j.checkpoint_s, j.kw)
            )
            or j.arrival_s % STEP
            or j.deadline_s <= j.arrival_s
            or not j.runtime_s
            or not j.kw
        ):
            raise ValueError(f"invalid job {j.id}: check times, tick alignment and power")
        if not j.resources.valid() or not pool.capacity.minus(j.resources).valid():
            raise ValueError(f"{j.id} exceeds compute capacity")
        if solar_limit is not None:
            maximum = max(0, pool.grid_cap_kw + solar_limit - pool.base_kw)
            if j.kw > maximum:
                raise ValueError(
                    f"{j.id} requires {j.kw} kW, facility can supply at most {maximum} kW to jobs"
                )


def replay(
    pool: Pool,
    jobs: tuple[Job, ...],
    trace: tuple[Sample, ...],
    policy: Policy,
    *,
    start: datetime,
    speedup: float | None = None,
) -> tuple[tuple[Frame, ...], tuple[State, ...]]:
    check_inputs(pool, jobs, trace)
    if start.tzinfo is None:
        raise ValueError("timezone-aware start required")
    clock = LogicalClock(start.astimezone(UTC), len(trace), STEP // 60, speedup)
    states = {j.id: State(j, j.runtime_s) for j in sorted(jobs, key=lambda j: j.id)}
    frames = []
    for tick in clock:
        i = tick.index
        sample = trace[i]
        seen = i - pool.latency_ticks
        active = tuple(s for s in states.values() if s.remaining_s and s.job.arrival_s <= i * STEP)
        view = SchedulerView(
            i,
            tick.event_time,
            pool,
            active,
            seen if seen >= 0 else None,
            trace[seen] if seen >= 0 else None,
        )
        proposals = policy(view)
        validate(view, proposals)
        records, selected, deficit = enforce(view, proposals, sample.solar_kw)
        actions = {d.id: d.action for d in records}
        progress = []
        loads = []
        for s in active:
            key = s.job.id
            states[key], p = advance(s, actions[key], view.time)
            if p:
                progress.append(p)
                loads.append((p.work_s + p.checkpoint_s, s.job.kw))
        if {p.id for p in progress} != selected:
            raise RuntimeError("invalid execution set")
        affected = [d.id for d in records if d.action == "block"]
        # Unserved base load is an outage, never an import above the cap.
        served = min(pool.base_kw, pool.grid_cap_kw + sample.solar_kw)
        if served < pool.base_kw:
            affected.append("base_load")
        peak, grid, total = energy(replace(pool, base_kw=served), sample, loads)
        frames.append(
            Frame(
                i,
                view.time,
                sample,
                view.observed_tick,
                tuple(records),
                tuple(progress),
                tuple(affected),
                deficit,
                peak,
                grid,
                total,
                grid * sample.price_usd_per_mwh / 1000,
            )
        )
    return tuple(frames), tuple(states.values())

# Master prompt: GridGuard pivot

Paste everything below the line into a new coding-agent session opened on this
repo. For later sessions, paste it again and add one line naming the phase to
work on, e.g. `Work on Phase 3.`

---

You are working on **GridGuard**, a Python + Next.js repository that is being
pivoted. Read `docs/pivot/PLAN.md` first: it is the source of truth for scope,
design and schedule. If this prompt and the plan disagree, the plan wins. If the
plan seems wrong, say so and propose a change; don't silently deviate.

## What GridGuard is becoming

An **energy-aware scheduler for AI workloads** running in a simulated,
power-constrained compute facility in Ashburn, VA. The facility has:
- a capped grid connection
- on-site solar: **measured** NIST PVDAQ data, system 4902, 2017
- grid energy priced at **historical** PJM Dominion-zone LMPs

GridGuard forecasts solar availability with calibrated uncertainty, and decides
every 5 simulated minutes which jobs run, wait, pause or resume. It is
benchmarked against FIFO, EDF, a price-threshold policy and a perfect-foresight
oracle on identical, deterministic scenarios.

The research question:
> Can uncertainty-aware scheduling cut grid energy cost for flexible AI
> workloads without missing critical deadlines or breaching the power cap?

The demo:
> Two clusters, same jobs, same sky. The visitor injects a disruption and
> watches both respond, with every GridGuard decision explained.

## Non-negotiable rules

1. **No lookahead.**
   - A policy receives a `SchedulerView` built only from information available
     at decision time *t*.
   - Forecast features never include measured weather or power from after *t*.
   - The oracle is the only exception. It is labelled as an upper bound and is
     never presented as deployable.
   - Write a test that fails if any policy or forecast feature can read
     post-*t* data.
2. **Determinism.**
   - Simulated time comes only from `LogicalClock`.
   - Randomness comes only from seeded streams (`stream_for`).
   - Same scenario + seed ⇒ byte-identical results. Test it.
   - Never call `datetime.now()`, `time.time()` or unseeded RNGs inside a run.
3. **Provenance labels.**
   - Every data series and metric is one of: MEASURED, HISTORICAL, FORECAST,
     SIMULATED, ESTIMATED.
   - The API returns the label with the data and the UI shows it.
   - Never present simulated or estimated values as measured.
4. **Every claim is reproducible.** Any number in the README or UI comes from
   `make benchmark` output or the artifact manifest, never typed by hand.
5. **Report losses.** Benchmarks show the days and scenarios where GridGuard
   loses or ties. Don't tune scenarios to make it win.
6. **Zero fluff.**
   - Every module answers one question you can state in one sentence.
   - Add no dependency, service, page or endpoint without a concrete need in
     the current phase.
   - Out of scope: LLM features, agents, RL, satellite imagery, maps,
     Kubernetes, auth, microservices, carbon accounting, Postgres (v0.1).
7. **Hard constraints are hard.**
   - The engine enforces `load − solar ≤ grid_cap` every tick.
   - If a policy leaves the cluster over the cap after an unforecast drop, the
     engine sheds load by a logged emergency rule and records a violation
     against that policy.
8. **Performance budget.** One `/simulate` call (one day, all requested
   policies) finishes in < 2 s on a small server. Measure it and test it.

## Invariant tests to write and keep green

- A job never runs on two workers or slots at once.
- A completed job never re-enters the queue.
- Power cap holds every tick, or the violation is recorded. Never silent.
- Policies can't read post-*t* observations (monkeypatch/guard test).
- Identical inputs + seed ⇒ identical results; results don't depend on playback speed.
- Missing forecast ⇒ the documented fallback (persistence) is used and logged.
- Critical jobs are never preempted for lower-priority work.
- Pausing a job charges its `checkpoint_cost_s` exactly once per pause.
- (v0.2) A worker crash doesn't lose a queued or running job; job state survives an API restart.

## Phases

Work one phase at a time. At the end of each phase:
- run `make lint` and `make test`
- make one focused commit per logical change
- report what was done, what was measured, and what's next

Stop and ask before deleting anything that §3 of the plan doesn't list for deletion.

0. **Cut and restructure** (plan §3).
   - Delete the listed modules, synthetic sites and leftovers.
   - Move kept code into `energy/` and `replay/`.
   - Rebuild curated data for NIST 4902, 2017.
   - Add `energy/prices.py`, which loads a curated PJM DOM LMP parquet. If the
     data isn't present, stop and ask the user to provide it: this environment
     can't reach PJM.
   - Repo builds, remaining tests pass.
1. **Engine.**
   - `Job`, synthetic job generator (documented classes and distributions),
     cluster power model, replay engine, FIFO, EDF, decision log.
   - Invariant tests above.
2. **Forecast.**
   - Clear-sky-index nowcast, 0–4 h.
   - Persistence baseline vs. quantile XGBoost (P10/P50/P90), conformal-calibrated.
   - Chronological split.
   - Report pinball loss and interval coverage on held-out months.
3. **Policies + disruptions.**
   - Price-threshold, energy-aware heuristic (reserve critical capacity against
     P10; place flexible work by P50 and price; pause lowest-value
     interruptible job first, counting checkpoint cost), oracle.
   - Disruptions: solar loss, price spike, urgent burst, forecast outage.
4. **Benchmark.**
   - `gridguard benchmark --scenario … --policies … --seed …`, plus
     `make benchmark` over all curated days × 5 seeds.
   - Write `benchmarks/results.md` with metrics per plan §4, including "gap closed".
5. **API.** `GET /health`, `GET /scenarios`, `POST /simulate`, `GET /benchmark`. Pydantic schemas carry provenance labels.
6. **Frontend.**
   - Rewrite `web/` into the control panel described in plan §5, plus a
     benchmark page.
   - Visual style: dark, restrained, tabular numerals, at most four colors.
     Nothing decorative.
   - Verify it in a real browser with screenshots before calling it done.
7. **Deploy + README.**
   - Vercel frontend, Render backend.
   - README rewritten around the research question, headline result, a GIF,
     how to reproduce, and limitations.
8. **(v0.2) Real execution.**
   - Worker pool and SQLite job store.
   - Checkpointing.
   - A profiler that measures runtime and, where hardware allows, energy
     (RAPL/codecarbon), labelled MEASURED vs ESTIMATED.
   - A runtime/energy estimator trained on those profiles.
   - A live mode that runs real jobs under a scaled power budget.

## How to work

- Read before writing. Reuse `LogicalClock`, `stream_for`, `PhysicsBaseline`,
  the conformal module and the OEDI loader instead of reinventing them.
- Prefer simple, explicit code over frameworks. A small heuristic you can
  explain beats an optimizer you can't. CP-SAT is a stretch upgrade for the
  energy-aware policy only, and only if it fits the performance budget or is
  precomputed.
- Keep the docs in sync with the code; delete docs that describe removed code.
- When unsure about scope, choose the smaller option and note the larger one
  in `docs/pivot/PLAN.md` under a "Later" heading.

Start now: read `docs/pivot/PLAN.md` and the current `src/` tree, then give a
short Phase 0 checklist (files to delete, move, create) and begin executing it.

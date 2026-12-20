# GridGuard pivot: energy-aware AI workload scheduling

Status: planning document, written 2026-12-20. Target: v0.1 live on 2027-01-01.

---

## 1. What changes

| | Before | After |
|---|---|---|
| **The question** | Is this solar array underperforming? | Given uncertain power, prices and deadlines, which AI jobs should run now, wait, pause or resume? |
| **The user** | A solar asset operator | Someone running a power-constrained compute cluster |
| **The output** | An alert | A schedule, plus a logged reason for every decision |
| **Role of ML** | Expected generation, then anomaly | Forecast power with uncertainty, then feed it to a scheduler |
| **Role of the solar work** | The whole product | The supply-side input: forecasting, uncertainty, disruption detection |
| **The demo** | Map + charts | Two clusters, same jobs, same power trace; break the power and compare how they respond |
| **Engineering focus** | Data science pipeline | Scheduling, simulation, execution, reproducible benchmarks |

Energy stays the domain. Software that makes decisions becomes the product.

### The scenario, stated honestly

> A **simulated** AI compute facility in Ashburn, VA. It has a **capped grid
> connection** and on-site solar. The solar output is **measured** data from
> NIST Gaithersburg. Grid energy is priced at **historical** PJM Dominion-zone
> prices for the same dates. The facility runs a **synthetic** job mix (v0.1);
> **real** jobs run on a small local worker pool (v0.2).

Every number in the UI carries one of these labels: MEASURED, HISTORICAL,
FORECAST, SIMULATED, ESTIMATED.

### Why the grid cap matters

If a scheduler only minimises price, solar loss just makes things a bit more
expensive, and that's boring. Northern Virginia data centers face constrained
grid capacity, so model the facility as:

```
available_power(t) = grid_cap + solar(t)
cost(t)            = max(0, load(t) - solar(t)) * price(t)     # grid draw is billed
constraint         : load(t) - solar(t) <= grid_cap            # hard
```

Now a solar drop removes real capacity. Something has to pause, and the
scheduler's choice of *what* to pause is the interesting part.
(The grid-cap figure is a modelling assumption, not a claim about any real facility.)

---

## 2. Corrections to the proposal

The proposal is good. These are the places where it would break or overreach
if built as written.

1. **Forecasts can't use measured weather.** The current models predict power
   from the on-site pyranometer reading *at the same instant*. A scheduler
   doesn't have that. v0.1 forecast = pvlib clear-sky × forecasted clear-sky
   index, with recent power history as features, giving a 0–4 h nowcast with
   quantiles. No archived weather-forecast data is needed. A test enforces that
   no feature comes from after the decision time.
2. **Scale mismatch.** A 270 kW array vs. a laptop drawing 40 W. The *facility*
   is simulated at kW scale; real jobs (v0.2) are profiled on real hardware, and
   their measured runtime and energy profiles are scaled into the simulated
   cluster. Keep the two modes separate and labelled.
3. **Data access is the critical path.**
   - PJM Data Miner needs a free API key.
   - This cloud environment can't reach PJM's hosts.
   - So: download Dominion-zone (DOM) hourly LMPs for 2017 on your own machine.
   - Check PJM's terms of use before committing raw data. If committing isn't
     allowed, commit the download script plus derived artifacts.
   - EIA isn't needed for v0.1.
4. **Interactivity budget.** Clicking "inject solar loss" re-simulates a day for
   every policy. A CP-SAT solve every 15 minutes across 96 slots can take tens
   of seconds. Rule: all policies for one day must simulate in **under 2 s**.
   The energy-aware policy starts as a fast forecast-aware heuristic; CP-SAT
   rolling-horizon is the upgrade, and gets precomputed if it can't hit the budget.
5. **Add an oracle and a strong naive baseline.** Without a perfect-foresight
   upper bound, "GridGuard saved 18%" has no scale. Without a price-threshold
   policy (run flexible jobs when price < X, like most carbon-aware tooling),
   beating FIFO is too easy. Results report *gap closed between best naive and
   oracle*.
6. **No Postgres in v0.1.** Replay mode is stateless and deterministic, so the
   API is `POST /simulate` returning timelines. Durable job state arrives with
   real workers in v0.2, and SQLite is enough for "state survives a restart"
   on one machine.
7. **Workload traces.** Google, Alibaba and Azure traces are large and mostly
   CPU/VM-centric. v0.1 uses a documented synthetic generator with job classes
   (training, batch inference, embeddings, preprocessing, critical inference).
   Fitting its arrival and duration distributions to the Alibaba GPU trace is
   a later improvement.
8. **The simulator.** Keep `simulation/clock.py` (`LogicalClock`) and the seeded
   RNG streams (`stream_for` in `simulation/config.py`); they are exactly what
   deterministic replay needs. The PV fleet layers (environment, equipment,
   sensing, transport, runner) model solar sites, not clusters, so delete them.
9. **Timeline honesty.** Real worker execution + profiling + estimator ML is a
   second sprint. v0.1 on Jan 1 = replay engine + policies + forecast +
   benchmark + interactive demo. v0.2 by mid-January = real workers. Shipping
   v0.1 well beats shipping all of it half-working.

---

## 3. What happens to the current repo

| Current | Action | Reason |
|---|---|---|
| `data/oedi.py`, `schema.py`, `sources.py`, `provenance.py` | **Keep** → `energy/` | Measured solar ingestion; switch curated window to 2017 |
| `models/physics.py` | **Keep, simplify** | Clear-sky reference for the forecast |
| `features/engineer.py`, `models/baseline.py` | **Rewrite** as `energy/forecast.py` | Must be forecast-time-safe; quantile outputs |
| `anomaly/conformal.py` | **Keep** | Calibrate forecast quantiles |
| `anomaly/detect.py`, `events.py` | **Adapt** → `energy/disruption.py` | Detect "actual well below forecast", which triggers a re-plan |
| `data/faults.py` | **Adapt** | Inject solar-loss disruptions into replay |
| `simulation/clock.py`, `config.stream_for` | **Keep** → `replay/` | Deterministic replay |
| `simulation/` (other layers), `data/synthetic.py`, synthetic sites in `config/sites.csv` | **Delete** | Solar-fleet simulation, fake campuses |
| `spatial/`, `fleet/`, `explainability/`, `analysis/`, `sites/` asset tree | **Delete** | Out of scope |
| `api/` | **Rewrite** | `/simulate`, `/scenarios`, `/benchmark`, `/health` |
| `web/` | **Rewrite** | One control-panel page + a short "how it works" page |
| `experiments/`, `docs/research_angle.md`, `scope` | **Delete** | Leftovers |
| Tests, CI, Makefile, manifest | **Keep, extend** | Same quality bar |

### Target layout (create a module only when a working feature needs it)

```
src/gridguard/
  energy/      sources.py  forecast.py  disruption.py  prices.py
  workloads/   job.py  generator.py  (v0.2: profiler.py  estimator.py)
  cluster/     model.py            # capacity, grid cap, power accounting
  scheduler/   base.py  fifo.py  edf.py  price_threshold.py  energy_aware.py  oracle.py
  replay/      clock.py  scenario.py  engine.py
  evaluation/  metrics.py  benchmark.py
  api/         main.py
  (v0.2) execution/  worker.py  store.py  checkpoint.py
```

---

## 4. Core design

### Job

```python
@dataclass(frozen=True)
class Job:
    id: str
    kind: JobKind            # critical_inference | batch_inference | training | embeddings | preprocessing
    priority: int            # 0 = critical
    submitted_at: datetime
    deadline: datetime
    runtime_s: int           # nominal, at full power
    power_kw: float
    interruptible: bool
    checkpoint_cost_s: int   # work lost/redone on pause
```

### Engine (replay)

- 5-minute ticks from `LogicalClock`.
- At each tick the engine:
  1. Hands the policy a `SchedulerView` containing only information available
     at time *t*: queue, running jobs, past power and prices, the forecast made
     at *t*, and the day-ahead price for *t* onward (known in advance in PJM).
  2. Applies the decisions it gets back: start / pause / resume / keep.
  3. Advances job progress.
  4. Enforces the hard power constraint. If load exceeds available power after
     an unforecast drop, the engine sheds load by an explicit, logged emergency
     rule, and that counts as a **power violation** against the policy.
- Every decision is logged with a reason string and the numbers behind it.

### Policies

| Policy | Rule |
|---|---|
| FIFO | Start in arrival order while power allows |
| EDF | Earliest deadline first while power allows |
| Price-threshold | EDF, but defer flexible jobs while price > threshold unless deadline slack runs out |
| **Energy-aware (GridGuard)** | Re-plan every tick over a 4 h horizon. Reserve capacity for critical jobs against the **P10** power forecast; place flexible jobs into forecast surplus and cheap hours by P50; pause the lowest-value interruptible job first when actual output drops below P10 (counting its checkpoint cost) |
| Oracle | Same planner given perfect future knowledge. An upper bound, never deployable |

Stretch: energy-aware v2 = CP-SAT rolling-horizon.

### Metrics

Per policy per scenario:
- grid energy cost ($)
- missed deadlines (critical ones counted separately)
- jobs completed
- power-cap violations
- solar utilisation (%)
- work lost to pauses (CPU-h)
- peak grid draw (kW)

Summary metric: **gap closed** = (naive_best − policy) / (naive_best − oracle) on cost, *conditional on zero critical misses*.

### Scenarios (deterministic, seeded)

- Day library: curated 2017 days (clear, overcast, broken clouds, price spike).
- Disruptions injected at a chosen time:
  - solar loss (−60% for N hours, or until end of day)
  - price spike (×5 for 2 h)
  - urgent critical job burst
  - forecast outage (policy falls back to persistence)

---

## 5. The demo

**One page: "Same jobs. Same sky. Two schedulers."**

```
GRIDGUARD · Ashburn VA (simulated facility)          Day: 2017-06-14 ▾   Seed 42
MEASURED solar · HISTORICAL PJM-DOM price · SIMULATED cluster · SYNTHETIC jobs

[ ⚡ Inject 60% solar loss @ 11:00 ]  [ $ Price spike ]  [ ! Urgent job burst ]  [ Reset ]

POWER ─────────────────────────────────────────────────────────────────────────
  grid cap ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
  solar: forecast fan (P10–P90), actual line, disruption shaded
  price: thin line on its own axis below

┌ BASELINE: Price-threshold ──────────┐ ┌ GRIDGUARD: Energy-aware ─────────────┐
│ job Gantt, colored by kind          │ │ job Gantt, pauses shown as gaps      │
│ load stack under the cap            │ │ load stack under the cap             │
│ ✖ 3 deadlines missed  ⚠ 2 violations│ │ ✔ 0 critical missed  0 violations    │
└─────────────────────────────────────┘ └──────────────────────────────────────┘

DECISION LOG (GridGuard)        ▸ play  ━━━━━━●━━━━━━━━  11:05
11:00  Solar 41 kW below P10 forecast → re-plan
11:00  Paused training-07 (interruptible, slack 5h40m, checkpoint cost 2 min)
11:00  Kept critical-inference-02 (reserved against P10)
11:15  Deferred embeddings-12 to 13:30 (forecast surplus + price $31 → $22)

RESULTS (this day)       FIFO   EDF   Price-thr   GridGuard   Oracle
Grid cost ($)            …      …     …           …           …
Critical missed          …      …     …           …           …
Power violations         …      …     …           …           …
Work lost to pauses (h)  …      …     …           …           …
```

Requirements:
- Changing the day, a disruption or the comparison policy re-runs the simulation in < 2 s.
- A play/scrub control walks through the day. The decision log stays in sync with the timeline.
- At least one curated day where the baseline **wins** or ties, shown on purpose.
- A second page, "Benchmark", shows the full table across all days × seeds and the forecast evaluation (pinball loss and coverage vs. persistence).
- Style:
  - dark background, one sans font plus tabular numerals
  - four colors at most: one per job kind group, plus red for violations
  - no gradients, no stock icons

The 30-second clip: pick a day, click "Inject solar loss", the baseline's
row turns red, GridGuard pauses training and keeps critical inference, the
results table updates.

---

## 6. Schedule

| Date | Deliverable | Done when |
|---|---|---|
| Dec 21 | **Phase 0, cut.** Delete what §3 says. Move the kept code. **You:** get a PJM API key, download 2017 DOM LMPs (day-ahead and real-time, hourly). Switch curated NIST to system 4902, 2017. | Tests pass on the trimmed repo; `data/curated/` has 2017 solar + prices with provenance |
| Dec 22 | **Engine.** `Job`, generator, cluster power model, replay engine, FIFO + EDF | Invariant tests pass (see the master prompt); one day simulates deterministically |
| Dec 23 | **Forecast.** Clear-sky-index nowcast: persistence baseline + quantile XGBoost, conformal-calibrated, 0–4 h | Beats persistence on pinball loss; P10–P90 coverage ≈ 80% on held-out months; no-lookahead test passes |
| Dec 24–25 | **Policies.** Price-threshold, energy-aware heuristic, oracle; disruptions | All 5 policies run; one disruption produces a visibly different response |
| Dec 26 | **Benchmark.** `gridguard benchmark` over all curated days × 5 seeds; `benchmarks/results.md` | One honest headline number, plus where it loses |
| Dec 27 | **API.** `/scenarios`, `/simulate`, `/benchmark`, `/health`; perf budget | < 2 s per `/simulate` |
| Dec 28–29 | **Frontend.** Control panel + benchmark page | The clip above can be recorded |
| Dec 30 | **Deploy.** Vercel + Render (an always-on tier) | Public URL works cold |
| Dec 31 | **Ship polish.** README rewrite, GIF, limitations section | A stranger understands it in 30 s |
| Jan 1 | **Post** | Clip + one number + link |
| Jan 2–15 | **v0.2 real execution.** Worker pool, SQLite job store, checkpointing, profiler (RAPL/codecarbon where available, labelled), runtime/energy estimator trained on your own profiling runs; "live mode" where real jobs run under a scaled power budget | Restart-survival and no-double-run tests pass; estimator error reported |

**Fallback if behind on Dec 27:** drop the benchmark page and ship the control
panel with a static results table generated by the CLI.

---

## 7. Out of scope (v0.1 and v0.2)

LLM chat, agents, reinforcement learning, satellite imagery, maps, grid
simulation, Kubernetes, multi-cloud, auth, microservices, carbon accounting,
simulated campuses, Postgres (until multi-machine).

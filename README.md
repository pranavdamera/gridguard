# GridGuard

GridGuard replays AI batch scheduling at a simulated facility in Ashburn,
Virginia. Compare FIFO and earliest deadline first (EDF) on identical jobs
under a grid import cap. The example uses synthetic power, prices, job sizes
and UTC timestamps. It runs no actual workloads and makes no historical,
tariff, forecast or cost-savings claims.

## Run offline

From a checkout with Python 3.12 or 3.13, run any of these commands.
The replay uses only the standard library. No installation or credentials are needed.

```sh
make demo
PYTHONPATH=src python3 -m gridguard.scheduling --seed 42 --solar-loss
PYTHONPATH=src python3 -m gridguard.scheduling --seed 42 --solar-loss --json > replay.json
```

The demo summarizes seed 42 with solar loss. The second command prints
every tick. Remove `--solar-loss` for steady solar.

**Watch the power limit at 17:05 UTC.** Solar falls from
50 to 10 kW. A 60 kW grid cap leaves 70 kW for 90 kW of proposed load.
Both policies keep the 40 kW inference job running. The engine pauses
50 kW training. At 17:10, solar recovers and training resumes with 60
seconds of overhead and 240 seconds of useful work.

**Watch the second GPU at 17:30 UTC.** FIFO starts `training-6`, which
arrived first. EDF starts `embedding-4`, which has the earlier deadline.
At 17:40 both pause `embedding-4` for compute capacity. EDF also has to
pause `training-6`. That extra interruption accounts for the 60-second
difference in checkpoint time below.

| Seed 42 with loss, 90 minutes | FIFO | EDF |
|---|---:|---:|
| Completed / submitted | 10 / 10 | 10 / 10 |
| Missed deadlines | 2 | 2 |
| Checkpoint seconds | 90 | 150 |
| Proposed overloads / engine overrides / executed breaches | 1 / 1 / 0 | 1 / 1 / 0 |
| Grid kWh | 19.1667 | 19.3750 |
| Grid cost USD | 1.1500 | 1.1625 |

This is one fixture. The JSON includes both decision histories, progress,
UTC completions, final state, seed, input configuration and SHA-256,
Git HEAD when available (excluding uncommitted edits), and a null model.
Pacing and wall-clock timings are excluded. Compare runs with the same
Python version and source tree.

## Scheduling contract

- The pool has 16 cores, 2 GPUs and 64 GiB. Integer kW demand includes a
  configurable base load (default zero). The price is $60/MWh throughout.
  The 18 five-minute intervals start at 2017-01-01 17:00 UTC.
- A policy knows each admitted job's exact runtime, remaining seconds,
  checkpoint debt, resources, power, priority, arrival, deadline and
  interruptibility. Arrival and deadline are seconds from the UTC start.
  Arrivals must align to ticks. The immutable view includes the latest
  published solar and price sample, delayed one tick here, initially absent.
  Neither baseline forecasts or uses price. The engine alone sees current
  physical power before the delayed reading arrives.
- Running noninterruptible jobs retain compute first. Then higher numeric
  priority wins. FIFO sorts by arrival then ID. EDF sorts by deadline, then
  shorter remaining useful work, arrival and ID. Both greedily skip jobs that
  cannot fit and can preempt flexible work. Oversized compute requests are errors.
  With a declared solar capacity (50 kW in this fixture), a single job
  exceeding grid cap plus installed solar minus base load is rejected.
  Without that rating, only instantaneous power enforcement applies.
- The engine checks the proposed allocation against actual power. It sheds
  interruptible jobs first, then defers new noninterruptible starts before
  recording any unavoidable interruption of committed work as infeasible.
  Within each group it sheds lower priority, later deadline and then
  ascending ID first. A base-load outage is explicit.
  Blocked jobs earn no progress. An executed cap breach aborts the replay.
- Each pause adds checkpoint seconds once. They consume full job resources
  and power before useful work on resume. Completion uses exact integer
  seconds. Freed capacity stays idle until the next tick. Each finish
  splits the energy calculation. Import equals positive load minus solar,
  floored at zero. Multiply kW by seconds / 3600 and USD/MWh / 1000 for cost.
  Negative prices are retained. There is no storage or export credit.
  Completion at deadline is on time. Unfinished jobs due by the horizon miss.

The opening pair needs 1,200 and 900 seconds of work respectively, with
deadlines at 1,200 and 2,100 seconds. A seeded shuffle adds two of each
kind below. Arrival ticks are uniform from 5 through 9 inclusive. Inference
batches have priority 2, uniform runtime from {150, 300} seconds and 300
seconds of slack. Other jobs have priority 1, uniform runtime from
{300, 450, 600, 900} seconds and 0–5 uniform ticks of slack. Each deadline
equals arrival plus runtime plus slack.

| Kind | Cores | GPUs | GiB | kW | Checkpoint seconds |
|---|---:|---:|---:|---:|---:|
| Training | 8 | 1 | 32 | 50 | 60 |
| Batch inference | 4 | 1 | 16 | 40 | Noninterruptible |
| Embedding | 4 | 1 | 16 | 25 | 30 |
| Preprocessing | 8 | 0 | 16 | 15 | 15 |

## Solar forecast baselines

Run this experiment separately from the synthetic scheduler. With the Python
dependencies installed, fetch two public NREL/OEDI PVDAQ ground-array days
once into the ignored cache. Run the final command offline as often as needed.

```sh
d=data/raw/pvdaq4902
mkdir -p "$d"
base=https://oedi-data-lake.s3.amazonaws.com/pvdaq/parquet
curl -fsS "$base/metrics/metrics__system_4902__part000.parquet" -o "$d/metrics.parquet"
for i in 1 2; do
  curl -fsS "$base/pvdata/system_id=4902/year=2017/month=6/day=$i/system_4902__date_2017_06_0$i.snappy.000.parquet" -o "$d/2017-06-0$i.parquet"
done
python -m gridguard.forecast "$d/metrics.parquet" "$d/2017-06-01.parquet" "$d/2017-06-02.parquet"
```

The report includes input checksums, fallback counts and mean absolute
error in kW at 48 horizons. The first local day supplies history. Each
subsequent issue time must leave four hours for evaluation. For example,
the five-minute forecast issued at 17:00 UTC predicts the interval ending
at 17:05. Persistence uses the reading ending at 17:00. The seasonal baseline
uses the reading ending at 17:05 the previous day.

We treat each minute stamp as the start of its minute and assume publication
at the end of the five-minute interval. This is a modeling assumption.
The loader checks fixed UTC−5 against both timestamp columns, applies channel
scaling and clips negative readings to zero. All five minutes must be valid.
Missing seasonal values fall back to persistence. Missing current observations
give a zero persistence forecast. Missing targets are excluded for both methods.
The two-day example checks plumbing only. It cannot establish general accuracy.

## Data and migration

The original checkout is recoverable at Git commit `8e0c83b`. Its three
curated NIST Gaithersburg arrays span 2016 at 15-minute cadence with gaps.
System 4902 (ground) has 31,702 rows. The accompanying provenance describes
fixed UTC−5, resampling and gap filling. These files are unsuitable as direct
five-minute causal observations. The scheduler has no historical mode yet.

With the legacy dependencies installed, this optional network command
requests 2017 ground data into the processed cache, bypassing curated 2016
data. It uses the legacy 15-minute processing path. Verify coverage and
timestamps before any use.

```sh
python scripts/download_data.py --site-id nist_ground --start 2017-01-01 --end 2017-12-31
```

Raw 2017 samples from January 1 and June 1–2 confirm the fixed UTC−5 offset. Full 2017 coverage and matching
DOM prices remain unverified. Credit NREL/OEDI for the
[PVDAQ public datasets](https://data.openei.org/submissions/4568)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
For an authorized local comparison, request matching Dominion zone LMPs
from [PJM Data Miner](https://www.pjm.com/markets-and-operations/etools/data-miner-2.aspx).
PJM restricts redistribution of data and derived information. No PJM series
is included. Regional measurements would be proxies for the simulated site.

The existing [solar API and web app](docs/architecture.md), fleet map,
spatial attribution, SHAP, campus simulator and diagnostics remain legacy
consumers until their replacements land. Their build targets and tests remain
available. Site metadata and the time offset now live apart from registry
loading and synthetic generation. The shared logical clock loads pandas
only for legacy timestamp helpers. The replay uses Python's seeded Random
because the legacy stream_for requires NumPy. The physics model uses
contemporaneous irradiance. Its anomaly bands calibrate residuals by
irradiance bucket and cannot establish future multi-horizon coverage.

## Verify

The full legacy and replay suites require the pinned environment, Node 20
and a compatible OpenMP runtime for XGBoost on macOS.

```sh
python3 -m venv .venv
source .venv/bin/activate
make install
make lint
make test
python -m pytest -q tests/test_scheduling.py
```

[MIT license](LICENSE)

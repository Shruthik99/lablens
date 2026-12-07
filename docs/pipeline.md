# Pipeline orchestration: Gantt chart and bottlenecks

How to trigger `lablens_data_pipeline` for a timing analysis, where to find its Gantt chart in
the Airflow 3 UI, and what its known structural optimizations are. See the README's
[Airflow](../README.md#airflow) section for first-time setup (`airflow/.env`, `make
airflow-up`/`airflow-down`) -- not repeated here.

## Triggering a run

From the UI: open `lablens_data_pipeline` and use "Trigger DAG". From the CLI:
```
docker compose -f airflow/docker-compose.yml exec airflow-scheduler airflow dags trigger lablens_data_pipeline
```

## Forcing a full recompute

`dvc repro <stage>` is cache-aware: it skips a stage whose deps/params/outs haven't changed.
That's the right default, but it also means a run where nothing changed produces a Gantt
chart with no real timing signal -- every DVC task is a near-instant cache no-op.

The DAG has an optional `force` param (default `false`) for exactly this case: when `true`,
every DVC task runs `dvc repro --single-item --force <stage>` instead of `dvc repro
--single-item <stage>` -- recomputing *that one stage* regardless of DVC's cache.

Every DVC task always passes `--single-item`, force or not: without it, `dvc repro` also
walks and reproduces a stage's *upstream* dependencies if DVC thinks they're out of date --
harmless on a normal run (the earlier tasks already brought them up to date), but actively
wrong under `force`, since "out of date" then means "unconditionally force it too." A first
forced run without `--single-item` measured this directly: `validate`, `data_quality` and
`data_report` each redid the data-fetch stages (`ade_data`/`prepare_t5`/`glaucoma_data`) and
every stage before them all over again, on top of their own work. `--single-item` makes each
task reproduce only its own named stage, exactly once, for both plain and forced runs --
Airflow's task order above is already what guarantees every stage runs after its
dependencies, so DVC doesn't need to re-check them too.

From the UI: "Trigger DAG w/ config" and set:
```json
{"force": true}
```
From the CLI:
```
docker compose -f airflow/docker-compose.yml exec airflow-scheduler airflow dags trigger lablens_data_pipeline -c '{"force": true}'
```

## Gantt chart

In the Airflow 3 UI: open `lablens_data_pipeline`, pick a run, and open its **Gantt** tab
(next to Grid/Graph) -- it shows each task's bar on a shared timeline, making the fan-in to
`validate` and the fully-sequential tail after it easy to read at a glance.

**Before `--single-item`** (`force=true`, run `manual__2026-12-06T23:31:58...`) -- every
downstream task's bar is stretched by redundant re-work:

![Gantt chart of a forced run before the --single-item fix, showing validate, data_quality and data_report each running far longer than their own stage's real work](images/gantt_before_single_item.png)

**After `--single-item`** (`force=true`, run `manual__2026-12-07T00:03:24...`) -- each task's
bar is just its own stage, and the run's total span equals the critical path:

![Gantt chart of a forced run after the --single-item fix, showing each task taking only as long as its own stage](images/gantt_after_single_item.png)

### Extracting durations

`reports/pipeline/gantt_<run_id>.json` holds the same data as numbers: each task's start, end,
duration, and the *realized* critical path for that specific run (which upstream task actually
gated each step's start, walked back from whichever task finished last). It's built from
`airflow tasks states-for-dag-run <dag_id> <run_id> -o json`, run inside the container -- never
the REST API, so no credential is ever read, constructed, or logged by the script
(`src/lablens/pipeline_gantt.py`).

```
make pipeline-gantt RUN_ID=<run_id>
```
(`<run_id>` is shown in the UI's run list, or via `airflow dags list-runs -d
lablens_data_pipeline -o json` inside the container.)

### Results: before and after `--single-item`

Both runs below are `force=true` benchmark runs (see `reports/pipeline/gantt_<run_id>.json`
for each), so the difference is entirely the `--single-item` fix, not cache hits.

**Before** (run `manual__2026-12-06T23:31:58...`) -- critical path **338.9s**, wall time
**468.9s**:

| task_id | duration | on critical path? |
|---|---|---|
| ade_data | 61.5s | yes |
| prepare_t5 | 49.7s | |
| glaucoma_data | 12.6s | |
| validate | 80.6s | yes |
| data_quality | 94.5s | yes |
| data_report | 94.6s | yes |
| log_data_report | 0.3s | yes |
| dvc_push | 3.5s | yes |

**After** (run `manual__2026-12-07T00:03:24...`) -- critical path **103.9s**, wall time
**103.9s**:

| task_id | duration | on critical path? |
|---|---|---|
| ade_data | 76.3s | yes |
| prepare_t5 | 30.4s | |
| glaucoma_data | 13.7s | |
| validate | 2.8s | yes |
| data_quality | 14.0s | yes |
| data_report | 5.0s | yes |
| log_data_report | 0.2s | yes |
| dvc_push | 2.2s | yes |

The critical path is `ade_data` (the slowest of the three parallel roots in both runs) into
the fully-sequential tail, `validate -> data_quality -> data_report -> log_data_report ->
dvc_push`.

**The gap between wall time and the critical path disappeared.** Before the fix, wall time
(468.9s) was ~130s larger than the critical path (338.9s): without `--single-item`, `--force`
made `validate`, `data_quality` and `data_report` each *also* re-run the upstream stages'
own commands as part of their one `dvc repro --force` call, so a chunk of each of those
downstream tasks' own measured duration was redundant re-work rather than that stage's real
work -- compare `data_quality` (94.5s before vs 14.0s after) and `data_report` (94.6s before
vs 5.0s after). After the fix, every task does exactly one thing -- reproduce only its own
stage -- so wall time and critical-path duration are identical (103.9s = 103.9s): the run's
whole wall-clock span now *is* the critical path, with no extra hidden work sitting outside
it.

**Durations vary run to run** independent of this fix -- notably `prepare_t5` (49.7s in the
first run, 30.4s in the second), most likely from HuggingFace dataset/model download and
cache state differing between runs rather than anything code-level. Don't read small
before/after deltas on non-bottleneck tasks as meaningful without more runs.

## Bottlenecks and optimizations already in place

- **Parallel roots.** `ade_data`, `prepare_t5`, `glaucoma_data` and `synthetic_data` have no
  mutual dependency (mirrors `dvc.yaml`) and run concurrently rather than one after another.
  `mix_t5` is the one non-root data stage: it reads `prepare_t5`'s and `synthetic_data`'s
  outputs, so those two reach `validate` through it while `ade_data` and `glaucoma_data` still
  feed `validate` directly.
- **Each task reproduces only its own stage (`--single-item`).** DVC's own dependency walk
  is redundant here -- Airflow's task order already guarantees a stage's dependencies ran
  first -- and under `force` it's actively harmful: without `--single-item`, a forced
  downstream task would force-reproduce every upstream stage too. See "Forcing a full
  recompute" above for how this was found (a first forced run's Gantt chart showed
  `validate`/`data_quality`/`data_report` each repeating the data-fetch stages).
- **DVC's own change-detection cache.** `dvc repro <stage>` already skips recomputation when a
  stage's deps/params/outs haven't changed, so a routine weekly run where nothing upstream
  moved is cheap by default. `force` (above) exists specifically as an explicit, deliberate
  opt-out of that cache, for a benchmark run whose Gantt should reflect real work.
- **One shared Great Expectations context.** `data_quality.py` creates a single
  `gx.get_context()` in `main()` and passes it into all four suite builders --
  `build_t5_suite`, `build_ade_suite`, `build_glaucoma_suite`, and
  `build_glaucoma_label_suite` (`_resolve_context`) -- instead of each of the four suites
  spinning up its own ephemeral GX context (and ephemeral docs-site directory) -- see PR #29.
- **Shared HuggingFace cache volume.** `airflow/docker-compose.yml` mounts a named volume
  (`hf-cache`, `HF_HOME=/opt/airflow/hf_cache`) across the Airflow containers, so repeated
  `datasets.load_dataset(...)` calls for the same pinned dataset revision (`ade_data`,
  `prepare_t5`) don't re-download from the Hub on every run.

## Current bottleneck: `ade_data`

With the redundant upstream re-work removed, the "after" run above shows `ade_data` as the
clear bottleneck: **76.3s of the 103.9s critical path (~73%)**, more than double the next
root (`prepare_t5`, 30.4s) and far more than the entire sequential tail after `validate`
combined (14.0 + 5.0 + 0.2 + 2.2 = 21.4s).

Why: `ade_data`'s leakage check (`_training_sentences` in `src/lablens/ade_data.py`) rebuilds
the Flan-T5 training sample from scratch, independently of `prepare_t5` -- it calls
`load_dataset(NOTES_DATASET, ...)`, shuffles with the same seed, resolves the held-out ids,
and re-splits the same `--n` notes into sentences, purely to check ADE sentences against
them for leakage. `prepare_t5` already produces that exact same note sample's text, as the
`input` field in `data/t5/train.jsonl`/`val.jsonl` -- `ade_data` is paying to fetch and
shuffle the whole dataset again rather than reading that output.

**Deferred as of the Phase 3 rebuild (2026-12-07), and now load-bearing.** Leaving
`_training_sentences` alone is what keeps `ade_data`'s output byte-identical across that
rebuild: it derives its note sample independently (first `--n` of the shuffled stream), so
the pool deduplication and proportional sampling added to `prepare_t5` do not reach it. Had
it changed, the leaked-sentence set would have shifted, and because `assign_ids` numbers
sentences by sorted text *after* deleting leaks, every ADE sentence id would have moved --
invalidating the dev/test split and every cached evaluation run record, the Qwen ones
included. The cost is a documented inaccuracy: the leakage check now describes a note sample
that is no longer exactly the one `prepare_t5` trains on (same `--n`, same seed, but without
dedup or quota filtering). Overlap between ADE and the actual training files is instead
verified after the fact with `make ade-shingle-check`, which reads `data/t5/train.jsonl`
directly and changes no ids. Fixing the inaccuracy and optimizing the stage are the same
edit, and both wait for a Phase 4 that can afford to re-run every evaluation.

**Possible next step (not implemented, trade-off unmeasured):** have `ade_data` read
`data/t5/train.jsonl`/`val.jsonl`'s `input` text instead of calling `load_dataset`/`shuffle`
itself. The trade-off: `ade_data` is currently one of three *independent* parallel roots
(mirroring `dvc.yaml`); reading `prepare_t5`'s output would make `ade_data` depend on
`prepare_t5` having already run, turning it into a downstream task and reducing the DAG's
parallelism (one fewer stage able to run concurrently at the start of every pipeline run).
Whether the time saved on `ade_data` itself outweighs losing that parallelism hasn't been
measured.

## Other structural notes

- If `data_quality` ever dominates the sequential tail despite the shared GX context above,
  its four suite builders (`build_t5_suite`/`build_ade_suite`/`build_glaucoma_suite`/
  `build_glaucoma_label_suite`) are already independent functions over independent datasets
  -- they could become parallel sibling tasks the same way the three data-fetch stages
  already are, rather than staying inside one task. Not currently the bottleneck (14.0s of
  103.9s above).
- A large `queued_delay_seconds` for any task in the Gantt JSON (the gap between its upstream
  finishing and it actually starting) points at scheduler/executor overhead, not the task's
  own compute time -- neither `force` nor DVC's cache can help with that; it would call for
  looking at `LocalExecutor` parallelism/slot settings instead.

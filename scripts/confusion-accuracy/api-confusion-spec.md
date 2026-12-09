# Spec: `api_confusion.py` — AI vs human confusion matrices from the Cacophony API

## Goal

A **standalone** Python script that logs into the Cacophony API
(<https://api.cacophony.org.nz/>), finds every project (group) the user can
see, pulls the last month of recordings **or** visits per project, and builds
confusion matrices comparing the AI classification against human tags.

Only tracks / visits that have a **human** tag are counted. Human tag is the
ground truth; the AI tag is the prediction.

## Constraints

- Single file, no imports from this repo and **no `cacophonyapi` package**.
  Use `requests` directly. Allowed deps: `requests`, `numpy`, `matplotlib`
  (for PNGs), standard library. Optional `tqdm` for progress if installed.
- Python 3.9+.
- Credentials are passed as arguments, never hard-coded or written to output.

## CLI

```
python api_confusion.py --user EMAIL --password PASS [options]
```

| Arg | Default | Meaning |
|---|---|---|
| `--user` | required | Account email or username |
| `--password` | required | Password |
| `--server` | `https://api.cacophony.org.nz` | API base URL |
| `-t` | https://api-test.cacophony.org.nz when flag is present 
| `--mode` | `recordings` | `recordings` or `visits` |
| `--days` | `30` | Look-back window ("last month") ending now (UTC) |
| `--projects` | all | Optional list of project names/ids to restrict to |
| `--type` | `thermalRaw` | Recording type filter (recordings mode) |
| `--ai-model` | `Master` | Which AI tag/model counts as the prediction |
| `--out` | `./confusion-<date>` | Output directory |
| `--no-cache` | cache on | Disable caching raw API JSON responses to `<out>/cache/` |
| `--label-paths` | fetch from GitHub | Local `label_paths.json` to use instead |

The cache key uses the date range rounded to whole UTC days (not the exact
"now" timestamp), so reruns on the same day reuse it.

## API usage

Verify every endpoint and field name against the live API docs at
<https://api.cacophony.org.nz/> before relying on them — the notes below are
the expected shape, not guaranteed.

1. **Auth**: `POST /api/v1/users/authenticate` with JSON
   `{"email": user, "password": password}` (fall back to `nameOrEmail` if the
   API wants it). Response contains `token`; send it as the `Authorization`
   header on every subsequent request.
2. **Projects**: `GET /api/v1/groups` → list of groups (`id`, `groupName`).
   "Projects" in the UI are "groups" in the API.
3. **Recordings mode**: query recordings per group for
   `recordingDateTime` in `[now - days, now]`, type `thermalRaw`, paginated
   (limit/offset or cursor — whatever the API uses; loop until exhausted).
   Each recording needs its tracks and each track's tags. If the list
   endpoint doesn't include track tags, fetch per recording / per track.
4. **Visits mode**: use the monitoring endpoint
   (`GET /api/v1/monitoring/page` with `groups=<id>`, `from`, `until`,
   `page`, `page-size`), iterating all pages. Each visit has a classification
   and its own human/AI tag info; use the visit-level human label as truth
   and the visit-level AI classification as prediction.

General:
- One `requests.Session`, timeout on every call, retry with backoff on
  5xx / connection errors (3 attempts). On 401 re-authenticate once.
- Skip (and log) a project that errors rather than aborting the whole run.

## Label rules

- **Human tag**: track tag with `automatic == false`. If a track has several
  human tags that disagree, skip it and count it under `conflicting_human`.
  Ignore human tags whose `what` is a meta tag (e.g. `"unknown"`,
  `"part"`, `"poor tracking"`, `"bad track"` — keep this as a configurable
  list at the top of the file).
- **AI tag**: track tag with `automatic == true` whose `data.name`/model
  matches `--ai-model`. If missing, prediction = `"none"` (still counted —
  it means the AI produced nothing).
- Normalise labels to lower case and strip whitespace. A `LABEL_MAP` dict
  at the top of the file (empty by default) is applied first, only as a
  manual override on top of the hierarchy below.

### Label hierarchy

- Hierarchy source: `label_paths.json`, fetched from
  <https://raw.githubusercontent.com/TheCacophonyProject/cacophony-web/main/api/classifications/label_paths.json>.
  `--label-paths FILE` uses a local copy instead (for offline use); when
  fetched, save it into the cache directory.
- Format: `{label: "all.mammal.macropod.wallaby", ...}`. The final path
  segment is **not** always the label name (e.g. `"false-positive":
  "all.other.falsepositive"`), so always look up paths from the dict, never
  rebuild them from label names.
- Model labels (constant at the top of the file):

  ```
  bird, cat, chicken, deer, dog, false-positive, hedgehog, human, kiwi,
  leporidae, mustelid, penguin, possum, rodent, sheep, vehicle, macropod, weka
  ```

- **Mapping a human tag**: look up its path, then map it to the **most
  specific** model label whose path is equal to it or a prefix of it (compare
  whole path segments, not substrings). Examples: `wallaby` → `macropod`,
  `stoat` → `mustelid`, `kiwi` → `kiwi` (not `bird`), `sparrow` → `bird`.
- **Human tags with no model label**: tags above model level (e.g.
  `mammal`), tags under `all.other` that aren't a model label (e.g.
  `insect`, `unidentified`), or tags missing from the file keep their own
  raw label as their row in the confusion matrix. They are **excluded from
  accuracy**.
- **Too general predictions**: if the AI predicts an ancestor of the
  mapped human label (e.g. human `kiwi`, AI `bird`), count it separately as
  `too_general`. It is still shown in the matrix cell (kiwi row, bird
  column), but counts as neither correct nor wrong in accuracy. Report the
  `too_general` count next to the accuracy.

## Output

Build matrices **per project** and **combined across all projects**.

For each scope:
1. **Full confusion matrix** — rows = human label, columns = AI label
   (including `none`). Save as CSV and as a PNG heat map with raw counts in
   each cell (row-normalised colouring is fine, but always print counts).
2. **Per-label one-vs-rest table** — for every label seen in either human or
   AI tags: TP, FP, FN, TN, and the counts it was most often confused with
   (top 3 each way). Report raw counts; precision/recall may be added as a
   column but counts come first.
3. `summary.json` with: date window, mode, number of recordings/visits
   fetched, number with a human tag, skipped counts by reason
   (`no_human_tag`, `conflicting_human`, `meta_tag`), and per-project totals.
4. **Accuracy**, per project and combined across all projects, reported as
   counts and a percentage: `correct`, `wrong`, `too_general`, `excluded`
   (human label not mapped to a model label), and
   `accuracy = correct / (correct + wrong)`.
   - Only tracks/visits whose human tag maps to a model label count.
   - AI `none` (no prediction) counts as **wrong**.
   - `too_general` is left out of the accuracy denominator (see Label hierarchy).

Directory layout:

```
<out>/
  summary.json
  all/confusion.csv  all/confusion.png  all/per_label.csv
  <project-name>/confusion.csv  .../confusion.png  .../per_label.csv
```

Also print a short text table of the combined per-label results to stdout.

## Structure

- `parse_args()`
- `ApiClient` — session, auth, `get(path, params)` with retry, paginator
  helper.
- `get_projects()`, `get_recordings(group, start, end)`,
  `get_visits(group, start, end)`
- `extract_pairs(item, mode) -> list[(human, ai)] | skip reason`
- `build_matrix(pairs) -> (labels, np.ndarray)`, `per_label_stats(...)`
- `write_outputs(scope_name, pairs, out_dir)`
- `main()`

## Done when

- Runs end-to-end against the live API with real credentials for both
  `--mode recordings` and `--mode visits`.
- Projects with no human-tagged data produce no matrix but appear in
  `summary.json` with zero counts.
- Re-running on the same day (cache on) makes no network calls for
  already-fetched data; `--no-cache` always refetches.
- Hierarchy mapping checked on a few examples: `wallaby`→`macropod`,
  `kiwi`→`kiwi`, `false-positive`→`false-positive`, `mammal`→unmapped.

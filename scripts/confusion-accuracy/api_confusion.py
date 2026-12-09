#!/usr/bin/env python3
"""AI vs human confusion matrices from the Cacophony API.

See api-confusion-spec.md. Standalone: requests + numpy + matplotlib only.

    python api_confusion.py --user EMAIL --password PASS [--mode visits] [-t]
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import logging
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import requests

try:
    from tqdm import tqdm
except ImportError:  # optional
    tqdm = None

# ---------------------------------------------------------------- config ---

PROD_SERVER = "https://api.cacophony.org.nz"
TEST_SERVER = "https://api-test.cacophony.org.nz"
LABEL_PATHS_URL = (
    "https://raw.githubusercontent.com/TheCacophonyProject/cacophony-web/"
    "main/api/classifications/label_paths.json"
)

# Human tags with these labels are ignored (meta tags, not species).
META_TAGS = {"unknown", "part", "poor tracking", "bad track"}

# Manual overrides applied to every label before the hierarchy lookup.
LABEL_MAP = {}

MODEL_LABELS = [
    "bird", "cat", "chicken", "deer", "dog", "false-positive", "hedgehog",
    "human", "kiwi", "leporidae", "mustelid", "penguin", "possum", "rodent",
    "sheep", "vehicle", "macropod", "weka",
]

NONE = "none"
AI_UNIDENTIFIED = "unidentified"  # AI label dropped unless --include-ai-unidentified
TIMEOUT = 120
RECORDINGS_PAGE = 1000
VISITS_PAGE = 100

log = logging.getLogger("api_confusion")


# ------------------------------------------------------------------- CLI ---

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--user", required=True, help="Account email or username")
    p.add_argument("--password", required=True)
    p.add_argument("--server", default=PROD_SERVER)
    p.add_argument("-t", "--test", action="store_true",
                   help=f"Use the test server ({TEST_SERVER})")
    p.add_argument("--mode", choices=["recordings", "visits"], default="recordings")
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--projects", nargs="*", help="Project names or ids to restrict to")
    p.add_argument("--type", default="thermalRaw", help="Recording type (recordings mode)")
    p.add_argument("--ai-model", default="Master")
    p.add_argument("--out", type=Path)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--label-paths", type=Path, help="Local label_paths.json")
    p.add_argument("--include-ai-unidentified", action="store_true",
                   help="Keep tracks/visits where the AI said 'unidentified' "
                        "(dropped by default, counted as skipped.ai_unidentified)")
    p.add_argument("--include-ai-none", action="store_true",
                   help="Keep tracks/visits with no AI prediction ('none'), counted as "
                        "wrong (dropped by default, counted as skipped.ai_none)")
    p.add_argument("--ignore-labels", nargs="+", default=[], metavar="LABEL",
                   help="Drop tracks/visits where the human OR the AI label is one of these "
                        "model labels, e.g. --ignore-labels false-positive "
                        "(counted as skipped.ignored_human / skipped.ignored_ai)")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    if args.test:
        args.server = TEST_SERVER
    args.server = args.server.rstrip("/")
    if args.out is None:
        args.out = Path(f"./confusion-{dt.datetime.now(dt.timezone.utc):%Y-%m-%d}")
    return args


# ------------------------------------------------------------ API client ---

class ApiError(RuntimeError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class ApiClient:
    """requests.Session with auth, retries and lazy login."""

    def __init__(self, server, user, password):
        self.server = server
        self.user = user
        self.password = password
        self.session = requests.Session()
        self.token = None
        self.refresh_token = None

    def authenticate(self):
        url = f"{self.server}/api/v1/users/authenticate"
        last = None
        for key in ("email", "nameOrEmail"):
            r = self._request("POST", url, json={key: self.user, "password": self.password},
                              auth=False)
            if r.ok:
                body = r.json()
                self.token = body["token"]
                self.refresh_token = body.get("refreshToken")
                log.info("Authenticated as %s on %s", self.user, self.server)
                return
            last = r
        raise RuntimeError(f"Authentication failed: HTTP {last.status_code} {last.text[:200]}")

    def _reauth(self):
        # Tokens expire after ~5 minutes: try refresh first, then full login.
        if self.refresh_token:
            r = self._request("POST", f"{self.server}/api/v1/users/refresh-session-token",
                              json={"refreshToken": self.refresh_token}, auth=False)
            if r.ok:
                body = r.json()
                self.token = body["token"]
                self.refresh_token = body.get("refreshToken", self.refresh_token)
                log.debug("Refreshed session token")
                return
        self.authenticate()

    def _request(self, method, url, auth=True, **kw):
        headers = kw.pop("headers", {})
        for attempt in range(3):
            if auth:
                headers["Authorization"] = self.token
            try:
                r = self.session.request(method, url, headers=headers, timeout=TIMEOUT, **kw)
            except (requests.ConnectionError, requests.Timeout) as e:
                if attempt == 2:
                    raise
                log.warning("%s %s failed (%s), retrying", method, url, e)
                time.sleep(2 ** attempt * 2)
                continue
            if r.status_code >= 500 and attempt < 2:
                log.warning("%s %s -> HTTP %s, retrying", method, url, r.status_code)
                time.sleep(2 ** attempt * 2)
                continue
            return r
        return r

    def get(self, path, params=None):
        if self.token is None:
            self.authenticate()
        url = f"{self.server}{path}"
        r = self._request("GET", url, params=params)
        if r.status_code == 401:
            self._reauth()
            r = self._request("GET", url, params=params)
        if not r.ok:
            raise ApiError(r.status_code, f"GET {path} -> HTTP {r.status_code}: {r.text[:300]}")
        return r.json()


class Cache:
    """JSON cache of raw API responses under <out>/cache/."""

    def __init__(self, directory, enabled):
        self.dir = directory
        self.enabled = enabled
        if enabled:
            self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, *parts):
        name = "_".join(str(p) for p in parts)
        name = re.sub(r"[^A-Za-z0-9._-]+", "-", name)
        if len(name) > 150:
            name = name[:100] + "-" + hashlib.sha1(name.encode()).hexdigest()[:12]
        return self.dir / f"{name}.json"

    def load(self, *parts):
        if not self.enabled:
            return None
        p = self.path(*parts)
        if p.exists():
            log.debug("cache hit %s", p.name)
            return json.loads(p.read_text())
        return None

    def save(self, data, *parts):
        if self.enabled:
            self.path(*parts).write_text(json.dumps(data))


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def get_projects(api, cache, host):
    # No view-mode=user: super-users see and can query every group.
    groups = cache.load(host, "groups-all", api.user)
    if groups is None:
        groups = api.get("/api/v1/groups")["groups"]
        cache.save(groups, host, "groups-all", api.user)
    return groups


def get_recordings(api, group, start, end, rec_type):
    """All recordings in [start, end] for a group, paging backwards by time."""
    recs, seen = [], set()
    until = end
    while True:
        params = {
            "from": iso(start), "until": iso(until), "types": rec_type,
            "max-results": RECORDINGS_PAGE, "tag-mode": "any",
            "include-false-positives": "true",
        }
        page = api.get(f"/api/v1/recordings/for-project/{group['id']}", params)["recordings"]
        new = [r for r in page if r["id"] not in seen]
        if not new:
            break
        for r in new:
            seen.add(r["id"])
        recs.extend(new)
        log.debug("  %s: %d recordings so far", group["groupName"], len(recs))
        if len(page) < RECORDINGS_PAGE:
            break
        # Most recent first: continue from the oldest seen (inclusive, deduped).
        until = parse_time(new[-1]["recordingDateTime"])
    return recs


def get_visits(api, group, start, end, ai_model):
    """All monitoring visits in [start, end] for a group."""
    visits = []
    until = end
    page_size = VISITS_PAGE
    for _ in range(10000):
        params = {
            "groups": group["id"], "from": iso(start), "until": iso(until),
            "page": 1, "page-size": page_size, "ai": ai_model,
            "types": "thermalRaw",
        }
        try:
            body = api.get("/api/v1/monitoring/page", params)
        except ApiError as e:
            # The server caps recordings per page; busy projects need smaller pages.
            if e.status == 400 and "Too many recordings" in str(e) and page_size > 1:
                page_size = max(1, page_size // 2)
                log.info("  %s: too many recordings in page, retrying with page-size %d",
                         group["groupName"], page_size)
                continue
            raise
        visits.extend(body.get("visits", []))
        p = body.get("params", {})
        log.debug("  %s: %d visits so far (pagesEstimate=%s)",
                  group["groupName"], len(visits), p.get("pagesEstimate"))
        if not p.get("pageFrom") or (p.get("pagesEstimate") or 0) <= 1:
            break
        until = parse_time(p["pageFrom"])
    return visits


def parse_time(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


# ------------------------------------------------------- label hierarchy ---

class Hierarchy:
    def __init__(self, label_paths):
        self.paths = {k.strip().lower(): v.split(".") for k, v in label_paths.items()}
        self.model_paths = {m: self.paths[m] for m in MODEL_LABELS if m in self.paths}
        missing = set(MODEL_LABELS) - set(self.model_paths)
        if missing:
            log.warning("Model labels missing from label_paths.json: %s", sorted(missing))

    @staticmethod
    def _is_prefix(a, b):
        return len(a) <= len(b) and b[:len(a)] == a

    def to_model(self, label):
        """Most specific model label equal to or an ancestor of `label`, or None."""
        path = self.paths.get(label)
        if path is None:
            return label if label in MODEL_LABELS else None
        best, best_len = None, -1
        for m, mp in self.model_paths.items():
            if self._is_prefix(mp, path) and len(mp) > best_len:
                best, best_len = m, len(mp)
        return best

    def is_ancestor(self, ancestor, label):
        a, p = self.paths.get(ancestor), self.paths.get(label)
        return a is not None and p is not None and len(a) < len(p) and self._is_prefix(a, p)


def load_label_paths(args, cache_dir):
    if args.label_paths:
        return json.loads(args.label_paths.read_text())
    cached = cache_dir / "label_paths.json"
    if not args.no_cache and cached.exists():
        return json.loads(cached.read_text())
    r = requests.get(LABEL_PATHS_URL, timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json()
    if not args.no_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps(data, indent=1))
    return data


def norm(label):
    if label is None:
        return None
    label = str(label).strip().lower()
    return LABEL_MAP.get(label, label)


# ------------------------------------------------------- pair extraction ---

def _tag_model(tag):
    data = tag.get("data") or {}
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            data = {}
    return tag.get("model") or data.get("name") or data.get("model_used")


def extract_pairs(item, mode, ai_model):
    """Return (pairs, skips). pairs: [(human_label, ai_label)], skips: Counter."""
    pairs, skips = [], Counter()
    if mode == "visits":
        if item.get("userTagsConflict"):
            skips["conflicting_human"] += 1
        elif not item.get("classFromUserTag") or not item.get("classification"):
            skips["no_human_tag"] += 1
        else:
            human = norm(item["classification"])
            if human in META_TAGS:
                skips["meta_tag"] += 1
            else:
                pairs.append((human, norm(item.get("classificationAi")) or NONE))
        return pairs, skips

    want = ai_model.strip().lower()
    for track in item.get("tracks") or []:
        tags = track.get("tags") or []
        human_tags = [t for t in tags if not t.get("automatic")]
        if not human_tags:
            skips["no_human_tag"] += 1
            continue
        labels = {norm(t.get("what")) for t in human_tags} - {None}
        labels_real = labels - META_TAGS
        if not labels_real:
            skips["meta_tag"] += 1
            continue
        if len(labels_real) > 1:
            skips["conflicting_human"] += 1
            continue
        ai = NONE
        for t in tags:
            if t.get("automatic") and str(_tag_model(t) or "").strip().lower() == want:
                ai = norm(t.get("what")) or NONE
                break
        pairs.append((labels_real.pop(), ai))
    return pairs, skips


# ------------------------------------------------------------- analysis ---

def build_matrix(pairs, hier):
    """Rows = mapped human label, cols = AI label. Returns (rows, cols, matrix)."""
    mapped = [(hier.to_model(h) or h, a) for h, a in pairs]
    rows = sorted({h for h, _ in mapped})
    ai_labels = {a for _, a in mapped}
    cols = sorted(ai_labels - {NONE}) + ([NONE] if NONE in ai_labels else [])
    ri = {l: i for i, l in enumerate(rows)}
    ci = {l: i for i, l in enumerate(cols)}
    m = np.zeros((len(rows), len(cols)), dtype=int)
    for h, a in mapped:
        m[ri[h], ci[a]] += 1
    return rows, cols, m


def accuracy(pairs, hier):
    c = Counter(correct=0, wrong=0, too_general=0, excluded=0)
    for h, a in pairs:
        hm = hier.to_model(h)
        if hm is None:
            c["excluded"] += 1
        elif a == hm:
            c["correct"] += 1
        elif a != NONE and hier.is_ancestor(a, hm):
            c["too_general"] += 1
        else:
            c["wrong"] += 1
    denom = c["correct"] + c["wrong"]
    out = dict(c)
    out["accuracy"] = round(100.0 * c["correct"] / denom, 2) if denom else None
    return out


def per_label_stats(rows, cols, m, hier):
    """One-vs-rest counts for every label in either axis, plus per-label accuracy
    (same rule as overall: correct / (correct + wrong), too-general left out)."""
    labels = sorted(set(rows) | set(cols))
    if NONE in cols and not m[:, cols.index(NONE)].any():
        labels.remove(NONE)
    total = int(m.sum())
    ri = {l: i for i, l in enumerate(rows)}
    ci = {l: i for i, l in enumerate(cols)}
    out = []
    for l in labels:
        row = m[ri[l]] if l in ri else np.zeros(len(cols), dtype=int)
        col = m[:, ci[l]] if l in ci else np.zeros(len(rows), dtype=int)
        tp = int(m[ri[l], ci[l]]) if (l in ri and l in ci) else 0
        fn = int(row.sum()) - tp
        fp = int(col.sum()) - tp
        tn = total - tp - fn - fp
        too_general = sum(int(row[j]) for j in range(len(cols))
                          if cols[j] != NONE and hier.is_ancestor(cols[j], l))
        acc_denom = int(row.sum()) - too_general
        as_pred = sorted(((int(row[j]), cols[j]) for j in range(len(cols))
                          if cols[j] != l and row[j]), reverse=True)[:3]
        as_true = sorted(((int(col[i]), rows[i]) for i in range(len(rows))
                          if rows[i] != l and col[i]), reverse=True)[:3]
        out.append({
            "label": l, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": round(tp / (tp + fp), 3) if tp + fp else "",
            "recall": round(tp / (tp + fn), 3) if tp + fn else "",
            "accuracy": round(tp / acc_denom, 3) if acc_denom else "",
            "too_general": too_general,
            "human_was_predicted_as": "; ".join(f"{k}:{n}" for n, k in as_pred),
            "predicted_but_human_was": "; ".join(f"{k}:{n}" for n, k in as_true),
        })
    return out


def plot_matrix(rows, cols, m, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sums = m.sum(axis=1, keepdims=True)
    norm_m = np.divide(m, sums, out=np.zeros(m.shape, dtype=float), where=sums > 0)
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(cols) + 3), max(5, 0.5 * len(rows) + 2)))
    ax.imshow(norm_m, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right")
    ax.set_yticks(range(len(rows)), [f"{r} (n={int(n)})" for r, n in zip(rows, sums[:, 0])])
    ax.set_xlabel("AI")
    ax.set_ylabel("Human")
    ax.set_title(title)
    # Cells show row percentages (% of that human label); counts are in confusion.csv.
    for i in range(len(rows)):
        for j in range(len(cols)):
            if m[i, j]:
                ax.text(j, i, f"{100 * norm_m[i, j]:.0f}%", ha="center", va="center",
                        fontsize=8, color="white" if norm_m[i, j] > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9._ -]+", "_", str(name)).strip() or "unnamed"


def write_outputs(scope_name, pairs, out_dir, hier):
    """Write confusion.csv/png and per_label.csv. Returns (accuracy, per-label)."""
    acc = accuracy(pairs, hier)
    if not pairs:
        return acc, []
    rows, cols, m = build_matrix(pairs, hier)
    d = out_dir / safe_name(scope_name)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "confusion.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["human \\ ai"] + cols + ["total"])
        for i, r in enumerate(rows):
            w.writerow([r] + list(m[i]) + [int(m[i].sum())])
    stats = per_label_stats(rows, cols, m, hier)
    with open(d / "per_label.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0].keys()))
        w.writeheader()
        w.writerows(stats)
    acc_s = f"{acc['accuracy']}%" if acc["accuracy"] is not None else "n/a"
    plot_matrix(rows, cols, m,
                f"{scope_name} — n={len(pairs)}, acc={acc_s}, too general={acc['too_general']}",
                d / "confusion.png")
    return acc, stats


def write_results_csv(path, title, settings, scopes):
    """One CSV with per-label results and a TOTAL row for each project, then 'all'.
    scopes: [(name, accuracy_dict, per_label_stats)]. Accuracies are percentages."""
    pct = lambda n, d: round(100.0 * n / d, 2) if d else ""
    header = ["scope", "label", "n_human", "correct", "wrong", "too_general",
              "accuracy_pct", "TP", "FP", "FN", "precision", "recall",
              "top_confusions", "predicted_but_human_was"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([title])
        for k, v in settings:
            w.writerow([k, v])
        w.writerow([])
        w.writerow(header)
        for name, acc, stats in scopes:
            for st in stats:
                n = st["TP"] + st["FN"]
                wrong = n - st["TP"] - st["too_general"]
                w.writerow([name, st["label"], n, st["TP"], wrong, st["too_general"],
                            pct(st["TP"], n - st["too_general"]), st["TP"], st["FP"],
                            st["FN"], st["precision"], st["recall"],
                            st["human_was_predicted_as"], st["predicted_but_human_was"]])
            n = acc["correct"] + acc["wrong"] + acc["too_general"]
            w.writerow([name, "TOTAL", n, acc["correct"], acc["wrong"], acc["too_general"],
                        acc["accuracy"] if acc["accuracy"] is not None else "",
                        "", "", "", "", "", "", ""])
            w.writerow([])


def print_table(stats, acc):
    print()
    print(f"{'label':<18}{'TP':>7}{'FP':>7}{'FN':>7}{'prec':>7}{'rec':>7}{'acc':>7}"
          f"{'gen':>5}  top confusions")
    for s in stats:
        print(f"{s['label']:<18}{s['TP']:>7}{s['FP']:>7}{s['FN']:>7}"
              f"{str(s['precision']):>7}{str(s['recall']):>7}{str(s['accuracy']):>7}"
              f"{s['too_general'] or '':>5}  {s['human_was_predicted_as']}")
    print()
    a = acc["accuracy"]
    print(f"Accuracy: {a if a is not None else 'n/a'}%  "
          f"(correct {acc['correct']}, wrong {acc['wrong']}, "
          f"too_general {acc['too_general']}, excluded {acc['excluded']})")


# ------------------------------------------------------------------ main ---

def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cache = Cache(out / "cache", not args.no_cache)
    host = urlparse(args.server).netloc

    end = dt.datetime.now(dt.timezone.utc)
    start = end - dt.timedelta(days=args.days)
    # Cache key on whole UTC days so same-day reruns hit the cache.
    day_key = (f"{start:%Y%m%d}-{end:%Y%m%d}")

    hier = Hierarchy(load_label_paths(args, out / "cache"))
    for lbl in ("wallaby", "kiwi", "false-positive", "mammal"):
        log.debug("hierarchy check: %s -> %s", lbl, hier.to_model(lbl))

    api = ApiClient(args.server, args.user, args.password)
    projects = get_projects(api, cache, host)
    if args.projects:
        wanted = {p.lower() for p in args.projects}
        projects = [g for g in projects
                    if str(g["id"]) in wanted or g["groupName"].lower() in wanted]
    log.info("%d projects to process", len(projects))

    all_pairs = []
    scopes = []  # (project name, accuracy, per-label stats) for results csv
    not_model = Counter()  # human label -> count, for labels dropped as not_model_label
    ignore = {norm(l) for l in args.ignore_labels}
    for l in sorted(ignore - set(MODEL_LABELS)):
        log.warning("--ignore-labels %r is not a model label; it only matches an "
                    "unmapped AI label of that exact name", l)
    summary = {
        "server": args.server, "mode": args.mode, "ai_model": args.ai_model,
        "from": iso(start), "until": iso(end), "days": args.days,
        "fetched": 0, "with_human_tag": 0, "skipped": Counter(),
        "errors": {}, "projects": {},
    }
    unit = "visits" if args.mode == "visits" else "recordings"
    it = tqdm(projects, desc="projects") if tqdm else projects
    for g in it:
        name = g["groupName"]
        key = (host, args.mode, g["id"], day_key,
               args.ai_model if args.mode == "visits" else args.type)
        try:
            items = cache.load(*key)
            if items is None:
                log.info("Fetching %s for %s (%s)", unit, name, g["id"])
                if args.mode == "visits":
                    items = get_visits(api, g, start, end, args.ai_model)
                else:
                    items = get_recordings(api, g, start, end, args.type)
                cache.save(items, *key)
        except Exception as e:  # skip project, keep going
            log.error("Project %s (%s) failed: %s", name, g["id"], e)
            summary["errors"][name] = str(e)
            continue

        pairs, skips = [], Counter()
        with_human = 0
        for item in items:
            p, s = extract_pairs(item, args.mode, args.ai_model)
            # Map AI labels up to their model label too (mouse/rat -> rodent);
            # labels with no model label (none, unidentified) are left as is.
            p = [(h, hier.to_model(a) or a) for h, a in p]
            for drop, label, reason in (
                    (not args.include_ai_unidentified, AI_UNIDENTIFIED, "ai_unidentified"),
                    (not args.include_ai_none, NONE, "ai_none")):
                if drop:
                    kept = [(h, a) for h, a in p if a != label]
                    s[reason] += len(p) - len(kept)
                    p = kept
            # Human labels that don't map to a model label (cow, mammal, insect...)
            # aren't counted anywhere, only tallied in the summary.
            kept = [(h, a) for h, a in p if hier.to_model(h) is not None]
            for h, _ in p:
                if hier.to_model(h) is None:
                    not_model[h] += 1
            s["not_model_label"] += len(p) - len(kept)
            p = kept
            if ignore:
                kept = []
                for h, a in p:
                    if hier.to_model(h) in ignore:
                        s["ignored_human"] += 1
                    elif a in ignore:
                        s["ignored_ai"] += 1
                    else:
                        kept.append((h, a))
                p = kept
            pairs.extend(p)
            skips.update(s)
            if (p or s["conflicting_human"] or s["meta_tag"] or s["ai_unidentified"]
                    or s["ai_none"] or s["not_model_label"] or s["ignored_human"]
                    or s["ignored_ai"]):
                with_human += 1
        acc, stats = write_outputs(name, pairs, out, hier)
        if pairs:
            scopes.append((name, acc, stats))
        all_pairs.extend(pairs)
        summary["fetched"] += len(items)
        summary["with_human_tag"] += with_human
        summary["skipped"].update(skips)
        summary["projects"][name] = {
            "id": g["id"], unit: len(items), "with_human_tag": with_human,
            "pairs": len(pairs), "skipped": dict(skips), "accuracy": acc,
        }

    acc, stats = write_outputs("all", all_pairs, out, hier)
    scopes.append(("all", acc, stats))
    summary["pairs"] = len(all_pairs)
    summary["accuracy"] = acc
    summary["skipped"] = {k: summary["skipped"].get(k, 0)
                          for k in ("no_human_tag", "conflicting_human", "meta_tag",
                                    "ai_unidentified", "ai_none", "not_model_label",
                                    "ignored_human", "ignored_ai")}
    summary["ignore_labels"] = sorted(ignore)
    summary["not_model_labels"] = dict(not_model.most_common())
    summary["include_ai_unidentified"] = args.include_ai_unidentified
    summary["include_ai_none"] = args.include_ai_none
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    flag = lambda b: "included" if b else "excluded"
    title = (f"AI vs human accuracy - {args.mode} - {start:%Y-%m-%d} to {end:%Y-%m-%d} "
             f"({args.days} days) - AI model {args.ai_model} - {urlparse(args.server).netloc}")
    settings = [
        ("mode", args.mode),
        ("from (UTC)", iso(start)),
        ("until (UTC)", iso(end)),
        ("days", args.days),
        ("server", args.server),
        ("ai_model", args.ai_model),
        ("recording_type", args.type if args.mode == "recordings" else "thermalRaw (visits)"),
        ("projects", " ".join(args.projects) if args.projects else "all"),
        ("projects_with_results", len(scopes) - 1),
        ("ignore_labels", " ".join(sorted(ignore)) or "none"),
        ("ai_unidentified", flag(args.include_ai_unidentified)),
        ("ai_none", flag(args.include_ai_none)),
        ("human labels outside model labels", "excluded"),
        ("accuracy", "correct / (correct + wrong); too_general left out"),
        ("generated (UTC)", iso(dt.datetime.now(dt.timezone.utc))),
    ]
    results_csv = out / f"results_{args.mode}_{start:%Y%m%d}-{end:%Y%m%d}.csv"
    write_results_csv(results_csv, title, settings, scopes)

    print(f"\n{args.mode} {iso(start)} .. {iso(end)} on {args.server}: "
          f"{summary['fetched']} {unit}, {len(all_pairs)} human-labelled pairs")
    if stats:
        print_table(stats, acc)
    else:
        print("No human-tagged data found.")
    print(f"\nOutputs in {out.resolve()}\nResults CSV: {results_csv.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

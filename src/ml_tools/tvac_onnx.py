"""Self-contained ONNX Runtime interpreter for TVAC v8.3 thermal classifiers.

Drop-in `Interpreter` subclass for `classifier-pipeline` that runs TVAC's
distilled ConvNeXt 2.5D ONNX students (`convnext-atto`, `convnext-nano`,
`convnext-tiny`) plus the optional 72K Causal 5-minute Visit Transformer
(`visit_cross_track/model.onnx`) with zero PyTorch dependency.

Configure in `classifier.yaml` alongside existing models for A/B testing:

    classify:
      models:
        - id: 99
          name: TVAC-ConvNeXt-Tiny
          model_file: /path/to/student_tiny/model.onnx

Expects a sidecar `model.json` next to `model.onnx` containing `labels`,
`n_frames` (16 for atto, 32 for nano/tiny), `tau` (default 1.0), `pi_train`
(19-class training prior), and optional `visit_model` (path to
`visit_cross_track/model.onnx`, relative to `model.onnx` or absolute).
"""

from __future__ import annotations

from collections import deque
import json
import logging
from pathlib import Path
import time

import cv2
import numpy as np

from ml_tools.interpreter import Interpreter

CENTI_K_PER_K = 100.0
LEPTON3_PER_K = 49.5
RADIOMETRIC_FLOOR = 20000.0
DT_LO_K = -2.0
DT_HI_K = 14.0

V3_VIEW = 48
V3_MIN_WINDOW = 32
V3_BOX_SCALE = 1.4
STRETCH_FLOOR_K = 0.5
BACKGROUND_FRAMES = 100
MIN_CLEAN_FRAMES = 3
MAX_HEAT_FRAMES = 64
MOVING_PX = 0.5

V8_TOKEN_COLUMNS: tuple[str, ...] = (
    "n_points",
    "duration",
    "gap_frac",
    "v_mean",
    "v_med",
    "v_p10",
    "v_p90",
    "v_max",
    "v_std",
    "acc_med",
    "acc_p90",
    "turn_mean",
    "turn_med",
    "straightness",
    "path_len",
    "still_frac",
    "x_range",
    "y_range",
    "y_mean",
    "x_mean",
    "vert_ratio",
    "start_edge",
    "end_edge",
    "start_t",
    "blob_found_frac",
    "area_med",
    "area_p10",
    "area_p90",
    "area_cv",
    "bw_med",
    "bw_p10",
    "bw_p90",
    "bw_cv",
    "bh_med",
    "bh_p10",
    "bh_p90",
    "bh_cv",
    "aspect_med",
    "aspect_p10",
    "aspect_p90",
    "aspect_cv",
    "fill_med",
    "fill_p10",
    "fill_p90",
    "fill_cv",
    "fpeak_med",
    "fpeak_p10",
    "fpeak_p90",
    "fpeak_cv",
    "fmean_med",
    "fmean_p10",
    "fmean_p90",
    "fmean_cv",
    "contrast_med",
    "contrast_p10",
    "contrast_p90",
    "contrast_cv",
    "rstd_med",
    "rstd_p10",
    "rstd_p90",
    "rstd_cv",
    "gait_hz",
    "gait_power",
    "hdf_radiometric",
    "hdf_model_35",
    "hdf_hour_sin",
    "hdf_hour_cos",
    "hdf_dt_max_med",
    "hdf_dt_max_p90",
    "hdf_dt_mean_med",
    "hdf_ffc_frac",
    "hdf_dt_pre_track",
    "hdf_dt_trend",
    "hdf_area_hf_power",
    "vy_sign_flips",
    "v_body_len",
)

GEO_COLUMNS: tuple[str, ...] = (
    "start_t",
    "duration",
    "x_mean",
    "y_mean",
    "x_range",
    "y_range",
    "n_points",
)

DEFAULT_V8_CLASSES: tuple[str, ...] = (
    "bird",
    "cat",
    "chicken",
    "deer",
    "dog",
    "false-positive",
    "hedgehog",
    "human",
    "insect",
    "kiwi",
    "leporidae",
    "mustelid",
    "penguin",
    "possum",
    "rodent",
    "sheep",
    "vehicle",
    "wallaby",
    "weka",
)

DEFAULT_PI_TRAIN: tuple[float, ...] = (
    0.22721058,
    0.02141069,
    0.01943151,
    0.00101153,
    0.00493293,
    0.27559768,
    0.01999501,
    0.05466874,
    0.00963031,
    0.01135314,
    0.05357638,
    0.02561846,
    0.00216855,
    0.05247247,
    0.18880021,
    0.00234869,
    0.02005044,
    0.00769732,
    0.00202537,
)


def _kelvin_scale(frame: np.ndarray) -> float:
    return CENTI_K_PER_K if float(np.median(frame)) > RADIOMETRIC_FLOOR else LEPTON3_PER_K


def _usable_regions(
    regions: np.ndarray, n_frames: int, skip_frames: np.ndarray
) -> np.ndarray:
    if len(regions) == 0:
        return regions
    regions = regions[(regions[:, 4] >= 0) & (regions[:, 4] < n_frames)]
    clean = regions[~np.isin(regions[:, 4], skip_frames)]
    return clean if len(clean) >= MIN_CLEAN_FRAMES else regions


def _clip_background(thermals: np.ndarray, skip_frames: np.ndarray) -> np.ndarray:
    keep = np.setdiff1d(np.arange(len(thermals)), skip_frames)
    if not len(keep):
        keep = np.arange(len(thermals))
    n = min(BACKGROUND_FRAMES, len(keep))
    pick = keep[np.linspace(0, len(keep) - 1, n).round().astype(int)]
    return np.median(thermals[pick].astype(np.float32), axis=0)


def _box_pixels(
    frame: np.ndarray, x1: int, y1: int, x2: int, y2: int
) -> np.ndarray:
    height, width = frame.shape[-2:]
    ys = min(max(int(y1), 0), height)
    ye = min(max(int(y1) + 1, int(y2), 0), height)
    xs = min(max(int(x1), 0), width)
    xe = min(max(int(x1) + 1, int(x2), 0), width)
    return frame[..., ys:ye, xs:xe]


def _cut(image: np.ndarray, cx: float, cy: float, span: int) -> np.ndarray:
    height, width = image.shape
    x0 = int(round(cx - span / 2))
    y0 = int(round(cy - span / 2))
    out = np.zeros((span, span), np.float32)
    xs, ys = max(x0, 0), max(y0, 0)
    xe, ye = min(x0 + span, width), min(y0 + span, height)
    if xe > xs and ye > ys:
        out[ys - y0 : ye - y0, xs - x0 : xe - x0] = image[ys:ye, xs:xe]
    return out


def _track_tube_v3(
    thermals: np.ndarray,
    regions: np.ndarray,
    scale: float,
    background: np.ndarray,
    n_out: int,
    side: int = 48,
    min_window: int = V3_MIN_WINDOW,
) -> np.ndarray:
    sides = np.maximum(regions[:, 2] - regions[:, 0], regions[:, 3] - regions[:, 1])
    win = max(float(min_window), V3_BOX_SCALE * float(np.median(sides)))
    span = max(1, int(round(win * side / V3_VIEW)))
    interp = cv2.INTER_AREA if span > side else cv2.INTER_LINEAR
    bg = background - np.median(background)
    pick = np.linspace(0, len(regions) - 1, n_out).round().astype(int)
    dt = np.empty((n_out, side, side), np.float32)
    warm = np.empty((n_out, side, side), np.float32)
    medians: dict[int, float] = {}
    for i, (x1, y1, x2, y2, frame) in enumerate(regions[pick, :5]):
        f_idx = int(frame)
        f = thermals[f_idx].astype(np.float32)
        if f_idx not in medians:
            medians[f_idx] = float(np.median(f))
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        centred = f - medians[f_idx]
        d = centred / scale
        m = (centred - bg) / scale
        dt[i] = cv2.resize(_cut(d, cx, cy, span), (side, side), interpolation=interp)
        warm[i] = cv2.resize(_cut(m, cx, cy, span), (side, side), interpolation=interp)
    fixed = (dt - DT_LO_K) / (DT_HI_K - DT_LO_K)
    lo = float(np.median(dt))
    stretched = (dt - lo) / max(float(np.percentile(dt, 99.5)) - lo, STRETCH_FLOOR_K)
    motion = warm / max(float(np.percentile(warm, 99.5)), STRETCH_FLOOR_K)
    out = np.stack([fixed, stretched, motion], axis=1)
    return np.round(np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)


def _extract_physics(
    thermals: np.ndarray,
    regions: np.ndarray,
    ffc_frames: np.ndarray,
    scale: float,
    start_time,
    camera_model: str,
    fps: float,
) -> tuple[np.ndarray, dict[str, float]]:
    feats: dict[str, float] = {}
    if start_time is not None:
        hour = (start_time.hour + start_time.minute / 60.0) % 24.0
        feats["hdf_hour_sin"] = float(np.sin(2.0 * np.pi * hour / 24.0))
        feats["hdf_hour_cos"] = float(np.cos(2.0 * np.pi * hour / 24.0))
    feats["hdf_radiometric"] = float(scale == CENTI_K_PER_K)
    feats["hdf_model_35"] = float("3.5" in (camera_model or ""))

    n = min(MAX_HEAT_FRAMES, len(regions))
    sub = regions[np.linspace(0, len(regions) - 1, n).round().astype(int)]
    dt_max, dt_mean, dt_frames = [], [], []
    for x1, y1, x2, y2, frame in sub[:, :5]:
        f = thermals[int(frame)].astype(np.float32)
        med = float(np.median(f))
        box = _box_pixels(f, x1, y1, x2, y2)
        if box.size == 0:
            continue
        hot = box[box >= np.percentile(box, 50)]
        dt_max.append((float(box.max()) - med) / scale)
        dt_mean.append((float(hot.mean()) - med) / scale)
        dt_frames.append(float(frame))

    w = sub[:, 2] - sub[:, 0]
    h = sub[:, 3] - sub[:, 1]
    bw_med = float(np.median(w))
    bh_med = float(np.median(h))

    start_frame = int(regions[0, 4])
    dt_pre_track = np.nan
    if start_frame >= 3:
        pre_f = max(0, start_frame - 5)
        f_pre = thermals[pre_f].astype(np.float32)
        med_pre = float(np.median(f_pre))
        pre_box = _box_pixels(f_pre, *regions[0, :4])
        if pre_box.size > 0:
            dt_pre_track = float((float(pre_box.max()) - med_pre) / scale)

    dt_trend = np.nan
    if len(dt_max) >= 3:
        t_sec = (np.asarray(dt_frames) - dt_frames[0]) / max(fps, 1e-3)
        if np.ptp(t_sec) > 0:
            dt_trend = float(np.polyfit(t_sec, np.asarray(dt_max), 1)[0])

    area_hf_power = np.nan
    areas = (regions[:, 2] - regions[:, 0]) * (regions[:, 3] - regions[:, 1])
    if len(areas) >= 12:
        a_sig = areas.astype(np.float64) - float(areas.mean())
        span_s = max(float(regions[-1, 4] - regions[0, 4] + 1) / max(fps, 1e-3), 1e-3)
        eff_fps = len(areas) / span_s
        power = np.abs(np.fft.rfft(a_sig * np.hanning(len(a_sig)))) ** 2
        freqs = np.fft.rfftfreq(len(a_sig), 1.0 / eff_fps)
        total_p = float(power[1:].sum())
        if total_p > 1e-9:
            area_hf_power = float(power[freqs >= 2.0].sum() / total_p)

    feats["hdf_dt_max_med"] = float(np.median(dt_max)) if dt_max else np.nan
    feats["hdf_dt_max_p90"] = float(np.percentile(dt_max, 90)) if dt_max else np.nan
    feats["hdf_dt_mean_med"] = float(np.median(dt_mean)) if dt_mean else np.nan
    feats["hdf_ffc_frac"] = float(np.isin(regions[:, 4], ffc_frames).mean())
    feats["hdf_dt_pre_track"] = dt_pre_track
    feats["hdf_dt_trend"] = dt_trend
    feats["hdf_area_hf_power"] = area_hf_power

    height, width = thermals.shape[1], thermals.shape[2]
    pts = np.column_stack(
        [
            (regions[:, 0] + regions[:, 2]) / 2.0,
            (regions[:, 1] + regions[:, 3]) / 2.0,
            regions[:, 4],
        ]
    ).astype(np.float64)
    if len(pts) >= 2:
        xy, frames = pts[:, :2], pts[:, 2]
        dt_s = np.maximum(np.diff(frames), 1.0) / max(fps, 1e-3)
        d = np.diff(xy, axis=0)
        step = np.hypot(d[:, 0], d[:, 1])
        v = step / dt_s
        dv = np.abs(np.diff(v)) / dt_s[1:] if len(v) > 1 else np.zeros(1)
        heading = np.arctan2(d[:, 1], d[:, 0])
        moving = step > MOVING_PX
        if moving.sum() > 2:
            turn = np.abs(np.angle(np.exp(1j * np.diff(heading[moving]))))
        else:
            turn = np.zeros(1)
        path = float(step.sum())

        def _edge(q: np.ndarray) -> float:
            return float(min(q[0], width - 1 - q[0], q[1], height - 1 - q[1]))

        dy = d[:, 1]
        nz_dy = dy[np.abs(dy) >= 0.25]
        vy_flips = (
            float(np.mean(np.sign(nz_dy[1:]) != np.sign(nz_dy[:-1])))
            if len(nz_dy) >= 2
            else 0.0
        )
        v_med = float(np.median(v))
        feats.update(
            n_points=float(len(pts)),
            duration=float((frames[-1] - frames[0]) / max(fps, 1e-3)),
            gap_frac=float(1.0 - len(pts) / max(frames[-1] - frames[0] + 1.0, 1.0)),
            v_mean=float(v.mean()),
            v_med=v_med,
            v_p10=float(np.percentile(v, 10)),
            v_p90=float(np.percentile(v, 90)),
            v_max=float(v.max()),
            v_std=float(v.std()),
            acc_med=float(np.median(dv)),
            acc_p90=float(np.percentile(dv, 90)),
            turn_mean=float(turn.mean()),
            turn_med=float(np.median(turn)),
            straightness=float(np.hypot(*(xy[-1] - xy[0])) / max(path, 1e-3)),
            path_len=path,
            still_frac=float(1.0 - moving.mean()),
            x_range=float(np.ptp(xy[:, 0])),
            y_range=float(np.ptp(xy[:, 1])),
            y_mean=float(xy[:, 1].mean() / height),
            x_mean=float(xy[:, 0].mean() / width),
            vert_ratio=float(np.abs(d[:, 1]).sum() / max(np.abs(d[:, 0]).sum(), 1e-3)),
            start_edge=_edge(xy[0]),
            end_edge=_edge(xy[-1]),
            start_t=float(frames[0] / max(fps, 1e-3)),
            vy_sign_flips=vy_flips,
            v_body_len=float(v_med / np.sqrt(max(bw_med * bh_med, 1.0))),
        )
    else:
        feats["start_t"] = float(regions[0, 4] / max(fps, 1e-3))

    vec = np.array([feats.get(c, np.nan) for c in V8_TOKEN_COLUMNS], dtype=np.float32)
    return vec, feats


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-12)


def _geo_features(feats_list: list[dict[str, float]], probs: np.ndarray) -> np.ndarray:
    n = len(probs)
    g = np.zeros((n, 8), dtype=np.float32)
    for i, f in enumerate(feats_list):
        for j, col in enumerate(GEO_COLUMNS):
            val = f.get(col, 0.0)
            g[i, j] = 0.0 if (val is None or not np.isfinite(val)) else float(val)
    g[:, 0] = np.clip(g[:, 0] / 30.0, 0.0, 3.0)
    g[:, 1] = np.clip(g[:, 1] / 15.0, 0.0, 3.0)
    g[:, 4] = np.clip(g[:, 4] / 160.0, 0.0, 1.5)
    g[:, 5] = np.clip(g[:, 5] / 120.0, 0.0, 1.5)
    g[:, 6] = np.clip(np.log1p(np.maximum(g[:, 6], 0.0)) / 5.0, 0.0, 2.0)
    n_cls = max(probs.shape[-1], 2)
    ent = -(probs * np.log(np.clip(probs, 1e-6, 1.0))).sum(axis=-1) / np.log(float(n_cls))
    g[:, 7] = ent.astype(np.float32)
    return g


class TVACOnnxInterpreter(Interpreter):
    """ONNX Runtime interpreter for TVAC v8.3 students + Causal 5-min Visit."""

    TYPE = "TVACOnnx"

    def __init__(self, model_file, run_over_network=False, load_model=True):
        self.model_file = Path(model_file)
        self.run_over_network = run_over_network
        self.port = 8123
        self.id = None
        self._seed = None

        self._load_tvac_meta()
        self.session = None
        self.visit_session = None
        self._clip_cache_id = None
        self._clip_cache_preds: dict = {}
        self._visit_history: dict[str, deque] = {}

        if load_model:
            self._init_sessions()

    def _load_tvac_meta(self) -> None:
        meta_path = self.model_file.with_suffix(".json")
        meta = {}
        if meta_path.exists():
            logging.info("Loading TVAC metadata from %s", meta_path)
            with open(meta_path, "r") as f:
                meta = json.load(f)

        self.version = meta.get("version", "v8.3")
        self.raw_classes = list(meta.get("raw_classes", DEFAULT_V8_CLASSES))
        self.fold_insect = bool(meta.get("fold_insect", False))
        if "labels" in meta:
            self.labels = list(meta["labels"])
        elif self.fold_insect:
            self.labels = [c for c in self.raw_classes if c != "insect"]
        else:
            self.labels = list(self.raw_classes)

        from ml_tools.hyperparams import HyperParams
        from ml_tools.preprocess import THERMAL_FORMAT_CENTIKELVIN
        from classify.trackprediction import DISP_POWER, MASS_POWER

        self.params = HyperParams()
        self.params["multi_label"] = False
        self.data_type = "thermal"
        self.thermal_format = THERMAL_FORMAT_CENTIKELVIN
        self.mapped_labels = meta.get("mapped_labels")
        self.label_probabilities = meta.get("label_probabilities")
        self.thresholds_per_label = meta.get("thresholds")
        self.short_thresholds_per_label = meta.get("short_thresholds")
        self.prediction_weighting = False
        self.weight_powers = (DISP_POWER, MASS_POWER)
        self.preprocess_v2 = False
        self.multi_input = False
        self.scale_thresholds = False
        self.enlarge = False
        self.parent_mappings = {}

        self.n_frames = int(meta.get("n_frames", 32))
        self.tau = float(meta.get("tau", 1.0))
        self.pi_train = np.asarray(meta.get("pi_train", DEFAULT_PI_TRAIN), dtype=np.float64)
        self.blend_alpha = float(meta.get("blend_alpha", 0.60))
        self.visit_window_sec = int(meta.get("visit_window_sec", 300))
        self.max_visit_tracks = int(meta.get("max_visit_tracks", 32))
        self.intra_op_threads = int(meta.get("intra_op_threads", 4))

        visit_path = meta.get("visit_model")
        if visit_path:
            vp = Path(visit_path)
            self.visit_model_file = vp if vp.is_absolute() else (self.model_file.parent / vp)
        else:
            self.visit_model_file = None

    def _init_sessions(self) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.intra_op_threads
        self.session = ort.InferenceSession(
            str(self.model_file), opts, providers=["CPUExecutionProvider"]
        )
        # Infer expected T directly from ONNX input shape if fixed
        shape = self.session.get_inputs()[0].shape
        if len(shape) >= 2 and isinstance(shape[1], int):
            self.n_frames = int(shape[1])

        if self.visit_model_file is not None and self.visit_model_file.exists():
            v_opts = ort.SessionOptions()
            v_opts.intra_op_num_threads = 1
            self.visit_session = ort.InferenceSession(
                str(self.visit_model_file), v_opts, providers=["CPUExecutionProvider"]
            )
            logging.info("Loaded TVAC Causal Visit ONNX: %s", self.visit_model_file)

    def _apply_visit_context(
        self,
        probs: np.ndarray,
        feats_list: list[dict[str, float]],
        device_key: str,
        clip_id: int,
        clip_ts: int,
    ) -> np.ndarray:
        if self.visit_session is None or len(probs) == 0:
            return probs

        n_cur = len(probs)
        geo_base = _geo_features(feats_list, probs)
        logp_cur = np.log(np.clip(probs, 1e-6, 1.0)).astype(np.float32)
        logp_cur -= logp_cur.mean(axis=-1, keepdims=True)

        hist = self._visit_history.setdefault(device_key, deque(maxlen=self.max_visit_tracks))
        if clip_ts > 0 and self.visit_window_sec > 0:
            while hist and (clip_ts - hist[0]["ts"]) > self.visit_window_sec:
                hist.popleft()
            past = [h for h in hist if h["ts"] <= clip_ts]
        else:
            past = []

        # Keep at most (max_visit_tracks - n_cur) most recent past tracks
        max_past = max(0, self.max_visit_tracks - n_cur)
        if len(past) > max_past:
            past = past[-max_past:]

        all_logp = [h["logp"] for h in past] + [logp_cur[i] for i in range(n_cur)]
        all_geo8 = [h["geo8"] for h in past] + [geo_base[i] for i in range(n_cur)]
        all_ts = [h["ts"] for h in past] + [clip_ts] * n_cur
        all_cids = [h["cid"] for h in past] + [clip_id] * n_cur
        all_cnt = [h["cnt"] for h in past] + [n_cur] * n_cur

        L = len(all_logp)
        visit_start = min(all_ts) if all(t > 0 for t in all_ts) else 0
        geo10 = np.zeros((1, L, 10), dtype=np.float32)
        for i in range(L):
            geo10[0, i, :8] = all_geo8[i]
            rel_min = float(max(0, all_ts[i] - visit_start)) / 60.0 if visit_start > 0 else 0.0
            geo10[0, i, 8] = float(np.clip(rel_min / 10.0, 0.0, 3.0))
            geo10[0, i, 9] = float(np.log1p(all_cnt[i]) / 3.0)

        logp_in = np.stack(all_logp, axis=0)[None, :, :].astype(np.float32)
        ts_arr = np.asarray(all_ts, dtype=np.int64)[None, :]
        cid_arr = np.asarray(all_cids, dtype=np.int64)[None, :]
        allowed = (ts_arr[:, None, :] <= ts_arr[:, :, None]) | (
            cid_arr[:, None, :] == cid_arr[:, :, None]
        )
        allowed |= np.eye(L, dtype=bool)[None, :, :]
        attn_mask = np.where(allowed, 0.0, -1e9).astype(np.float32)

        logits_v = self.visit_session.run(
            None, {"logp": logp_in, "geo": geo10, "attn_mask": attn_mask}
        )[0][0, -n_cur:]
        p_visit = _softmax(logits_v.astype(np.float64))

        # Blend visit log-probs with single-clip log-probs (alpha = 0.60 default)
        if self.blend_alpha < 1.0:
            # Single-clip pass when past history is non-empty
            if len(past) > 0:
                geo_c = np.zeros((1, n_cur, 10), dtype=np.float32)
                geo_c[0, :, :8] = geo_base
                geo_c[0, :, 9] = float(np.log1p(n_cur) / 3.0)
                mask_c = np.zeros((1, n_cur, n_cur), dtype=np.float32)
                logits_c = self.visit_session.run(
                    None,
                    {"logp": logp_cur[None, :, :], "geo": geo_c, "attn_mask": mask_c},
                )[0][0]
                p_clip = _softmax(logits_c.astype(np.float64))
            else:
                p_clip = p_visit
            blended_logp = self.blend_alpha * np.log(np.clip(p_visit, 1e-6, 1.0)) + (
                1.0 - self.blend_alpha
            ) * np.log(np.clip(p_clip, 1e-6, 1.0))
            out_probs = _softmax(blended_logp)
        else:
            out_probs = p_visit

        if clip_ts > 0 and self.visit_window_sec > 0:
            for i in range(n_cur):
                hist.append(
                    {
                        "logp": logp_cur[i],
                        "geo8": geo_base[i],
                        "ts": clip_ts,
                        "cid": clip_id,
                        "cnt": n_cur,
                    }
                )
        return out_probs

    def _postprocess_probs(self, probs_19: np.ndarray) -> np.ndarray:
        if self.tau != 0.0:
            scaled = probs_19 * (self.pi_train[None, :] ** self.tau)
            probs_19 = scaled / np.maximum(scaled.sum(axis=-1, keepdims=True), 1e-12)
        if not self.fold_insect or "insect" not in self.raw_classes:
            return probs_19.astype(np.float32)
        ins_idx = self.raw_classes.index("insect")
        fp_idx = self.raw_classes.index("false-positive")
        folded = probs_19.copy()
        folded[:, fp_idx] += folded[:, ins_idx]
        keep = [i for i in range(len(self.raw_classes)) if i != ins_idx]
        return folded[:, keep].astype(np.float32)

    def _score_clip(self, clip) -> dict:
        fb = clip.frame_buffer
        frames = list(fb.frames) if (fb is not None and fb.frames) else []
        if not frames and fb is not None and getattr(fb, "cache", None) is not None:
            n_cached = max(
                int(getattr(clip, "current_frame", -1)) + 1,
                int(getattr(fb, "current_frame_i", 0)),
            )
            frames = [f for i in range(n_cached) if (f := fb.get_frame(i)) is not None]
        if not frames or not clip.tracks:
            return {}
        thermals = np.stack([np.asarray(f.thermal) for f in frames], axis=0)
        ffc_set = set(getattr(clip, "ffc_frames", []) or [])
        for idx, f in enumerate(frames):
            if getattr(f, "ffc_affected", False):
                ffc_set.add(idx)
        ffc_arr = np.asarray(sorted(ffc_set), dtype=np.int64)
        scale = _kelvin_scale(thermals[0])
        bg = _clip_background(thermals, ffc_arr)
        fps = float(getattr(clip, "frames_per_second", 9.0) or 9.0)
        cam_model = str(getattr(clip, "camera_model", "") or "")
        start_time = getattr(clip, "video_start_time", None)

        track_ids, tubes, phys_vecs, feats_list, frame_lists, masses_list = (
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for tr in clip.tracks:
            rows = []
            for r in tr.bounds_history:
                if getattr(r, "blank", False):
                    continue
                rows.append(
                    [r.left, r.top, r.right, r.bottom, r.frame_number, getattr(r, "mass", 0.0)]
                )
            if not rows:
                continue
            reg = _usable_regions(np.asarray(rows, dtype=np.float64), len(thermals), ffc_arr)
            if len(reg) == 0:
                continue
            tube = _track_tube_v3(thermals, reg, scale, bg, n_out=self.n_frames, side=48)
            ph, fdict = _extract_physics(
                thermals, reg, ffc_arr, scale, start_time, cam_model, fps
            )
            track_ids.append(tr.id)
            tubes.append(tube)
            phys_vecs.append(ph)
            feats_list.append(fdict)
            frame_lists.append(reg[:, 4].astype(np.int64))
            masses_list.append(float(np.mean(reg[:, 5])) if len(reg) else 1.0)

        if not track_ids:
            return {}

        x_in = np.stack(tubes, axis=0)
        p_in = np.stack(phys_vecs, axis=0)
        logits = self.session.run(None, {"crops": x_in, "physics": p_in})[0]
        probs = _softmax(logits.astype(np.float64))

        dev_key = str(getattr(clip, "device", None) or getattr(clip, "station_id", "default"))
        clip_id = int(getattr(clip, "_id", id(clip)))
        clip_ts = int(start_time.timestamp()) if start_time is not None else 0
        probs = self._apply_visit_context(probs, feats_list, dev_key, clip_id, clip_ts)
        final_probs = self._postprocess_probs(probs)

        results = {}
        for i, tid in enumerate(track_ids):
            results[tid] = (
                [frame_lists[i]],
                np.asarray([final_probs[i]], dtype=np.float32),
                np.asarray([masses_list[i]], dtype=np.float32),
            )
        return results

    def classify_track(self, clip, track, segment_frames=None, min_segments=None):
        start = time.time()
        cache_key = id(clip)
        if self._clip_cache_id != cache_key:
            self._clip_cache_preds = self._score_clip(clip)
            self._clip_cache_id = cache_key

        entry = self._clip_cache_preds.get(track.id)
        if entry is None:
            logging.info("TVAC skipping track %s (no usable regions)", track.id)
            return None
        prediction_frames, output, masses = entry
        track_pred = self.track_prediction_from_raw(
            track.id, prediction_frames, output, masses, regions=track.bounds_history
        )
        track_pred.classify_time = time.time() - start
        return track_pred

    def predict(self, x):
        raise NotImplementedError("TVACOnnxInterpreter classifies full tracks via classify_track().")

    def shape(self):
        return (self.n_frames, 3, 48, 48)

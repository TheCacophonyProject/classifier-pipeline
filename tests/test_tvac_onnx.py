"""Unit tests for TVACOnnxInterpreter dispatch and tube/physics preprocessing."""

import json
import datetime
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from ml_tools.frame import Frame
from ml_tools.interpreter import guess_type
from ml_tools.tvac_onnx import (
    DEFAULT_V8_CLASSES,
    TVACOnnxInterpreter,
    V8_TOKEN_COLUMNS,
    _extract_physics,
    _track_tube_v3,
)
from track.region import Region


def test_guess_type_recognises_onnx():
    assert guess_type(Path("student_tiny/model.onnx")) == TVACOnnxInterpreter.TYPE


def test_tvac_tube_and_physics_shapes():
    rng = np.random.default_rng(0)
    thermals = (29000 + rng.integers(-20, 20, size=(20, 120, 160))).astype(np.uint16)
    thermals[:, 50:62, 70:84] += 400
    regions = np.array(
        [[70, 50, 84, 62, f, 120.0] for f in range(20)], dtype=np.float64
    )
    bg = np.median(thermals.astype(np.float32), axis=0)
    tube = _track_tube_v3(thermals, regions, 100.0, bg, n_out=32, side=48)
    assert tube.shape == (32, 3, 48, 48)
    assert tube.dtype == np.uint8

    ph, fdict = _extract_physics(
        thermals,
        regions,
        np.array([], dtype=np.int64),
        100.0,
        datetime.datetime(2025, 7, 1, 22, 0, tzinfo=datetime.timezone.utc),
        "lepton3.5",
        9.0,
    )
    assert ph.shape == (len(V8_TOKEN_COLUMNS),)
    assert ph.dtype == np.float32
    assert fdict["hdf_radiometric"] == 1.0
    assert fdict["hdf_model_35"] == 1.0


def test_tvac_interpreter_classify_track_with_mock_session(tmp_path):
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"")
    meta = {
        "version": "v8.3",
        "labels": list(DEFAULT_V8_CLASSES),
        "n_frames": 16,
        "tau": 1.0,
        "fold_insect": False,
    }
    model_path.with_suffix(".json").write_text(json.dumps(meta))

    interp = TVACOnnxInterpreter(model_path, load_model=False)
    logits = np.zeros((1, len(DEFAULT_V8_CLASSES)), dtype=np.float32)
    logits[0, DEFAULT_V8_CLASSES.index("mustelid")] = 8.0
    interp.session = MagicMock()
    interp.session.run.return_value = [logits]

    thermals = np.full((10, 120, 160), 29000, dtype=np.uint16)
    thermals[:, 40:50, 60:72] = 29400
    frames = [Frame(thermal=thermals[i], filtered=None, frame_number=i) for i in range(10)]
    regs = [
        Region.region_from_array([60, 40, 72, 50, i, 100.0, 0]) for i in range(10)
    ]

    class _Buf:
        def __init__(self, f):
            self.frames = f

    class _Track:
        id = 1
        bounds_history = regs

    class _Clip:
        _id = 42
        frame_buffer = _Buf(frames)
        tracks = [_Track()]
        ffc_frames = []
        video_start_time = datetime.datetime(2025, 7, 1, 22, 0, tzinfo=datetime.timezone.utc)
        camera_model = "lepton3.5"
        frames_per_second = 9.0
        device = "cam1"

    pred = interp.classify_track(_Clip(), _Clip.tracks[0])
    assert pred is not None
    assert pred.description().startswith("mustelid")

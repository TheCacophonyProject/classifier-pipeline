import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from piclassifier.cptvrecorder import motion_config_header
from piclassifier.piclassify import snapshot_status
from piclassifier.signals import (
    SNAPSHOT_SIGNAL,
    snapshot_signal,
    snapshot_signal_status,
)
from config.timewindow import WindowStatus


class FakeMotion:
    temp_thresh = None

    def as_dict(self):
        return {"temp_thresh": self.temp_thresh, "delta_thresh": 20}


def test_status_is_first_line_of_header():
    assert motion_config_header(None, 2900, "startup") == b"status: startup\n"
    with_motion = motion_config_header(FakeMotion(), 2900, "test")
    assert with_motion.startswith(b"status: test\n")
    assert b"delta_thresh: 20" in with_motion


def test_no_status_leaves_header_as_before():
    assert motion_config_header(None, 2900) is None
    header = motion_config_header(FakeMotion(), 2900)
    assert header == b"delta_thresh: 20\ntemp_thresh: 2900\n"


def test_status_survives_truncation():
    class Big(FakeMotion):
        def as_dict(self):
            return {f"key{i}": i for i in range(200)}

    header = motion_config_header(Big(), 1, "shutdown")
    assert len(header) == 255
    assert header.startswith(b"status: shutdown\n")


def test_snapshot_signal_round_trip():
    assert snapshot_signal() == SNAPSHOT_SIGNAL
    assert snapshot_signal_status(SNAPSHOT_SIGNAL) is None
    assert snapshot_signal_status(snapshot_signal("startup")) == "startup"
    assert snapshot_signal(None).startswith(SNAPSHOT_SIGNAL)


def test_window_snapshot_status():
    assert snapshot_status(None) is None
    assert snapshot_status((None, WindowStatus.before)) == "startup"
    assert snapshot_status((None, WindowStatus.inside)) == "shutdown"
    assert snapshot_status((None, WindowStatus.non_stop)) is None

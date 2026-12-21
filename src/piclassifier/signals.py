STOP_SIGNAL = "stop"
SKIP_SIGNAL = "skip"
SNAPSHOT_SIGNAL = "snap"
# A snapshot signal can carry the status of the recording, e.g. "snap:startup".
SNAPSHOT_STATUS_SEP = ":"


def snapshot_signal(status=None):
    if status is None:
        return SNAPSHOT_SIGNAL
    return f"{SNAPSHOT_SIGNAL}{SNAPSHOT_STATUS_SEP}{status}"


def snapshot_signal_status(signal):
    """The status carried by a snapshot signal, or None."""
    _, _, status = signal.partition(SNAPSHOT_STATUS_SEP)
    return status or None


PARSING_FILE = "file"
PARSED = "parsed"

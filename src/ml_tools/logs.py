import ctypes
import logging
import os
import sys

_fork_fix_installed = False


def _fresh_std_streams_after_fork():
    """A process forked while another thread was writing to stderr (such as a log line) gets
    that stream's buffer lock held with nobody left to release it, so its first write to the
    stream blocks forever. Replace the streams, and logging handlers using them, in the child.
    """
    for name, fd in (("stdout", 1), ("stderr", 2)):
        old = getattr(sys, name, None)
        if old is None:
            continue
        try:
            new = open(
                fd,
                "w",
                buffering=1,
                encoding=getattr(old, "encoding", None),
                errors=getattr(old, "errors", None),
                closefd=False,
            )
        except Exception:
            continue
        # Leak a reference so the old stream is never freed, even at interpreter shutdown:
        # freeing it flushes it, which needs its lock, and that lock may still be held from the
        # fork, so the child would hang (or abort) on exit. Anything it had buffered was the
        # parent's, which the parent writes itself.
        ctypes.pythonapi.Py_IncRef(ctypes.py_object(old))
        setattr(sys, name, new)
        for ref in list(logging._handlerList):
            handler = ref()
            if handler is not None and getattr(handler, "stream", None) is old:
                handler.stream = new


def fix_std_streams_after_fork():
    """Opt in to replacing stdout/stderr in children forked from this process, for the long
    running pi services that fork while other threads may be logging."""
    global _fork_fix_installed
    if _fork_fix_installed:
        return
    _fork_fix_installed = True
    os.register_at_fork(after_in_child=_fresh_std_streams_after_fork)


def init_logging(name=None, timestamps=False):
    """Set up logging for use by various classifier pipeline scripts.

    Logs will go to stderr.
    """
    # root_logger = logging.getLogger()
    # for handler in root_logger.handlers:
    #     if isinstance(handler, logging.StreamHandler) and handler.stream == sys.stderr:
    #         root_logger.removeHandler(handler)
    logging.getLogger().handlers.clear()
    fmt = ""
    if name:
        fmt = f" {name} "
    fmt = f"{fmt}%(process)d %(thread)s:%(levelname)7s %(message)s"
    if timestamps:
        fmt = "%(asctime)s " + fmt
    logging.basicConfig(
        stream=sys.stderr, level=logging.INFO, format=fmt, datefmt="%Y-%m-%d %H:%M:%S"
    )

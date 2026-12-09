import logging
import multiprocessing
import time

from piclassifier import utils

# Forked, not spawned: a spawned child re-imports everything in a fresh interpreter, which uses
# a lot more memory on the pi. Forking while other threads run (the watchdog restarts services)
# is made safe by at fork handlers for the locks a child could inherit held: stderr's (see
# fix_std_streams_after_fork) and libdbus's (see eventreporter). Explicit, as from python 3.14
# the default on linux is forkserver.
fork_context = multiprocessing.get_context("fork")


# saves import in main process
def _postprocess_main(parse_incomplete, only_new_files, exit_event):
    from piclassifier.postprocess import main

    main(
        parse_incomplete=parse_incomplete,
        only_new_files=only_new_files,
        exit_event=exit_event,
    )


def run_postprocess(parse_incomplete=True, only_new_files=False, exit_event=None):
    p_processor = fork_context.Process(
        target=_postprocess_main,
        args=(
            parse_incomplete,
            only_new_files,
            exit_event,
        ),
    )
    p_processor.start()
    return p_processor


def _classifier_main():
    from .servemodel import main

    main()


def run_classifier():
    p_processor = fork_context.Process(
        target=_classifier_main,
        args=(),
    )
    p_processor.start()
    return p_processor


def start_service(start_fn):
    return {
        "process": start_fn(),
        "start_fn": start_fn,
        "started_at": time.monotonic(),
        "quick_failures": 0,
        "restart_at": None,
    }


# Checking is just is_alive() on each service, so check often: until a dead service is
# restarted nothing is classified.
WATCH_INTERVAL_SECONDS = 10
# A service that exits cleanly did so on purpose (e.g. no model is configured), so restarting it
# straight away would only make it exit again. It's still retried this often, as it was before,
# in case what it was missing (e.g. a model) turns up.
CLEAN_EXIT_RESTART_SECONDS = 5 * 60
# A service that crashes within this long of starting backs off, doubling up to the maximum,
# so one that can never start doesn't keep a core busy importing modules.
QUICK_FAILURE_SECONDS = 60
MAX_BACKOFF_SECONDS = 5 * 60


def restart_delay(service, exitcode, now):
    if exitcode == 0:
        return CLEAN_EXIT_RESTART_SECONDS
    if now - service["started_at"] < QUICK_FAILURE_SECONDS:
        service["quick_failures"] += 1
    else:
        service["quick_failures"] = 0
    if service["quick_failures"] == 0:
        return 0
    return min(
        WATCH_INTERVAL_SECONDS * 2 ** (service["quick_failures"] - 1),
        MAX_BACKOFF_SECONDS,
    )


def watch_services(services, stop_event):
    while not stop_event.wait(WATCH_INTERVAL_SECONDS):
        now = time.monotonic()
        for service in services:
            process = service["process"]
            if process.is_alive():
                continue
            name = service["start_fn"].__name__
            if service["restart_at"] is None:
                delay = restart_delay(service, process.exitcode, now)
                service["restart_at"] = now + delay
                log = logging.info if process.exitcode == 0 else logging.warning
                log(
                    "Service %s exited (exit code %s), restarting in %ss",
                    name,
                    process.exitcode,
                    delay,
                )
            if now < service["restart_at"]:
                continue
            try:
                utils.kill_process_with_timeout(process, timeout=2)
            except:
                pass
            service["process"] = service["start_fn"]()
            service["started_at"] = time.monotonic()
            service["restart_at"] = None

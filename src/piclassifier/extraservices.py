import logging
import multiprocessing

from piclassifier import utils

# Spawned, not forked: the watchdog thread restarts services while other threads run, and a
# forked child gets any lock one of them holds (e.g. stderr's, while it logs) still held, with
# no thread to release it, so it hangs on its first log line. A spawned child holds no locks.
_ctx = multiprocessing.get_context("spawn")


# saves import in main process
def _postprocess_main(parse_incomplete, only_new_files, exit_event):
    from piclassifier.postprocess import main

    main(
        parse_incomplete=parse_incomplete,
        only_new_files=only_new_files,
        exit_event=exit_event,
    )


def run_postprocess(parse_incomplete=True, only_new_files=False, exit_event=None):
    p_processor = _ctx.Process(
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
    p_processor = _ctx.Process(
        target=_classifier_main,
        args=(),
    )
    p_processor.start()
    return p_processor


def start_service(start_fn):
    return {"process": start_fn(), "start_fn": start_fn}


# Checking is just is_alive() on each service, so check often: until a dead service is
# restarted nothing is classified.
WATCH_INTERVAL_SECONDS = 10


def watch_services(services, stop_event):
    while not stop_event.wait(WATCH_INTERVAL_SECONDS):
        for service in services:
            process = service["process"]
            if not process.is_alive():
                logging.warning(
                    "Service %s died (exit code %s), restarting",
                    service["start_fn"].__name__,
                    process.exitcode,
                )
                try:
                    utils.kill_process_with_timeout(process, timeout=2)
                except:
                    pass
                service["process"] = service["start_fn"]()

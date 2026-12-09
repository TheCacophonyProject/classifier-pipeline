import time
import dbus
import logging
import json
import os
import threading
from dbus.mainloop.glib import DBusGMainLoop

DBUS_NAME = "org.cacophony.Events"
DBUS_PATH = "/org/cacophony/Events"


# Held for each dbus call, and taken around every fork from this process: a child forked while
# another thread is inside libdbus inherits libdbus's internal locks still held, with no thread
# to release them, so it hangs on its own first dbus call. The watchdog in extraservices forks
# services while the main thread may be logging events.
_dbus_lock = threading.Lock()


def _reset_dbus_lock_in_child():
    # the forking thread held it, and that thread doesn't exist in the child
    global _dbus_lock
    _dbus_lock = threading.Lock()


os.register_at_fork(
    before=lambda: _dbus_lock.acquire(),
    after_in_parent=lambda: _dbus_lock.release(),
    after_in_child=_reset_dbus_lock_in_child,
)


def _add_event(json_d, event_type):
    with _dbus_lock:
        bus = None
        try:
            # private, and closed after: a shared SystemBus() is inherited by forked children,
            # which would then share one socket with this process and get each others replies
            bus = dbus.SystemBus(mainloop=DBusGMainLoop(), private=True)
            proxy = bus.get_object(DBUS_NAME, DBUS_PATH)
            proxy.Add(json_d, event_type, dbus.Int64(time.time_ns()))
        finally:
            if bus is not None:
                bus.close()


def throttled_event():
    try:
        _add_event("{}", "throttle")
    except:
        logging.error("throttle dbus error ", exc_info=True)


def log_event(event_type, details=None):
    data = None
    if details is not None:
        data = {"description": {"details": details}}

    try:
        if data is None:
            json_d = "{}"
        else:
            json_d = json.dumps(data, cls=CustomJSONEncoder)
        _add_event(json_d, event_type)
    except:
        logging.error("log event dbus error ", exc_info=True)


class CustomJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        import numpy as np

        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        return json.JSONEncoder.default(self, obj)

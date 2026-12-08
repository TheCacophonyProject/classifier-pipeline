import dbus
import logging
import time
import binascii
from dbus.mainloop.glib import DBusGMainLoop

DBUS_NAME = "org.cacophony.i2c"
DBUS_PATH = "/org/cacophony/i2c"


def set_recording_state(is_recording, attempts=1, retry_delay=1.0):
    """Sets or clears the recording flag in the ATtiny's tc2-agent state register, which the
    RP2040 and tc2-agent read to know if it's safe to restart the RP2040.

    Tries up to `attempts` times, `retry_delay` seconds apart. The I2C service refuses with
    BusyTimeout while the bus is held, which it is for a few seconds around tc2-agent
    resetting the RP2040 at start up. Callers in the middle of processing frames keep to
    one attempt, as waiting would stall them.
    """
    for attempt in range(1, attempts + 1):
        if _set_recording_state(is_recording):
            return True
        if attempt < attempts:
            time.sleep(retry_delay)
    return False


def _set_recording_state(is_recording):
    try:
        # In the try: on a boot where the recorder starts before the system bus is up, this
        # raised out of PiClassifier's constructor and the classifier process was restarted.
        bus = dbus.SystemBus(mainloop=DBusGMainLoop())
        proxy = bus.get_object(DBUS_NAME, DBUS_PATH)
        state = agent_state(proxy)
        if state is None:
            return False
        state = int(state[0])
        if is_recording:
            state = state | 4
        else:
            state = state & ~4

        res = agent_state(proxy, state)
        if res is None:
            return False

    except:
        logging.warning("set recording dbus error %s %s", DBUS_NAME, DBUS_PATH)
        return False
    return True


def agent_state(proxy, value=None):
    if value is None:
        payload = bytearray([7])
    else:
        payload = bytearray([7, value])

    crc = binascii.crc_hqx(payload, 0x1D0F)
    crc = crc.to_bytes(2, "big")
    payload.extend(crc)

    try:
        return proxy.Tx(0x25, dbus.ByteArray(payload), 3 if value is None else 0, 1000)
    except Exception as e:
        # Usually BusyTimeout: the bus is held while tc2-agent resets the RP2040.
        logging.warning("agent state dbus error: %s", e)
        logging.debug("agent state dbus error", exc_info=True)
    return None

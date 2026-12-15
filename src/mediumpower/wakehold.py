import logging
from pathlib import Path

# On a device set to medium power, the network is held back while it boots (a helper that runs
# before NetworkManager, installed by saltops), so the classifier gets the CPU. That hold ends when
# this file exists. Create it once medium power has nothing more to gain from the hold: after its
# first prediction, when a recording ends without one, or when it isn't classifying or running.
# /run is cleared at every boot, so the file only ever releases the boot it was created in.
WAKE_HOLD_RELEASE = Path("/run/tc2/wake-hold-release")


def release_wake_hold(reason):
    if WAKE_HOLD_RELEASE.exists():
        return
    try:
        WAKE_HOLD_RELEASE.parent.mkdir(parents=True, exist_ok=True)
        WAKE_HOLD_RELEASE.touch()
        logging.info("Released the wake hold: %s", reason)
    except OSError:
        # Only a speed-up for boot, never worth failing over.
        logging.debug("Could not create %s", WAKE_HOLD_RELEASE, exc_info=True)

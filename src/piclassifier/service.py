from threading import Thread
import logging
import time
import numpy as np
import dbus
import dbus.service
from dbus.exceptions import DBusException

DBUS_NAME = "org.cacophony.thermalrecorder"
DBUS_PATH = "/org/cacophony/thermalrecorder"


class ParseFileError(dbus.exceptions.DBusException):
    _dbus_error_name = DBUS_NAME + ".ParseFileError"


def dbus_prediction(track_prediction):
    # tag and confidence can be None if nothing has been confidently classified,
    # dbus can't send None so fall back to empty values
    tag, confidence, threshold = track_prediction.prediction_with_confidence()
    if tag is None or confidence is None:
        return "", 0, False
    return tag, round(confidence * 100), confidence >= threshold


class Service(dbus.service.Object):
    def __init__(
        self,
        headers,
        take_snapshot_fn,
        labels,
        get_thumbnail,
        thumbnail_dir,
        parse_file,
        is_parsing_file,
        is_ready,
        classifier_loaded=True,
    ):
        self.is_ready = is_ready
        self.get_thumbnail = get_thumbnail
        self.headers = headers
        self.take_snapshot = take_snapshot_fn
        self.labels = labels
        self.thumbnail_dir = thumbnail_dir
        self.parse_file = parse_file
        self.is_parsing_file = is_parsing_file
        self.classifier_loaded = classifier_loaded

    def start_service(self, dbus):
        super().__init__(dbus, DBUS_PATH)
        self.ServiceStarted()

    def update_labels(self, labels):
        self.labels = labels
        self.classifier_loaded = True
        try:
            self.LabelsUpdated()
        except:
            logging.error("Could not update service labels", exc_info=True)

    @dbus.service.method(
        DBUS_NAME,
        in_signature="",
        out_signature="a{si}",
    )
    def CameraInfo(self):
        logging.debug("Serving headers %s", self.headers)
        headers = self.headers.as_dict()
        ir = headers.get("model") == "IR"
        for k, v in headers.items():
            try:
                headers[k] = int(v)
            except:
                headers[k] = 0
                pass
        headers["FPS"] = headers.get("fps", 9)
        headers["ResX"] = headers.get("res_x", 160)
        headers["ResY"] = headers.get("res_y", 120)
        if ir:
            headers["Model"] = 2
        else:
            headers["Model"] = 1
        logging.debug("Sending headers %s", headers)
        return headers

    @dbus.service.method(
        DBUS_NAME,
        out_signature="b",
    )
    def IsReady(self):
        return self.is_ready()

    @dbus.service.method(
        DBUS_NAME,
        out_signature="s",
    )
    def ParsingFile(self):
        if self.is_parsing_file is None:
            return ""
        parsing_file = self.is_parsing_file()
        return parsing_file if parsing_file is not None else ""

    @dbus.service.method(
        DBUS_NAME,
        in_signature="sii",
    )
    def ParseFile(self, file, fps, seed):
        parsing_file = self.is_parsing_file()
        if parsing_file is not None:
            raise ParseFileError(f"Already parsing {parsing_file}")
        Thread(target=self.parse_file, args=(file, fps, seed), daemon=True).start()
        return "Parsing file"

    @dbus.service.method(
        DBUS_NAME,
        out_signature="b",
    )
    def IsReady(self):
        return self.is_ready()

    @dbus.service.method(
        DBUS_NAME,
        in_signature="sii",
    )
    def ParseFile(self, file, fps, seed):
        parsing_file = self.is_parsing_file()
        if parsing_file is not None:
            raise ParseFileError(f"Already parsing {parsing_file}")
        Thread(target=self.parse_file, args=(file, fps, seed), daemon=True).start()
        return "Parsing file"

    @dbus.service.method(
        DBUS_NAME,
        out_signature="aaqiai",
    )
    def GetThumbnail(self, clip_id, track_id):
        if track_id == 0:
            track_id = None
        if clip_id == 0:
            clip_id = None
        result = self.get_thumbnail(clip_id, track_id)
        if result is None:
            # check thumbnail dir
            thumb_file = self.thumbnail_dir / f"{clip_id}-{track_id}.npy"
            if thumb_file.exists():
                thumb = np.load(thumb_file)
                # dont think any need for region here
                region = []
            else:
                raise Exception("No thumbnail")
        else:
            thumb = result.thumb
            track_id = result.track_id
            region = result.region
            region = region.to_ltrb()

        return thumb, track_id, region

    @dbus.service.method(
        DBUS_NAME,
    )
    def TakeTestRecording(self):
        logging.info("Take test recording")
        result = False
        try:
            result = self.take_snapshot(status="test")
        except:
            logging.error("Error taking test recording", exc_info=True)

        return result

    @dbus.service.method(DBUS_NAME, out_signature="y")
    def Version(self):
        return 1

    @dbus.service.method(DBUS_NAME, out_signature="a{ias}")
    def ClassificationLabels(self):
        if not self.classifier_loaded:
            raise DBusException("Labels have not been initialized")
        # logging.info("Getting labels %s", self.labels)
        if not self.labels:
            return {}
        return self.labels

    @dbus.service.signal(DBUS_NAME, signature="iiaisiaiiibbisxb")
    def Tracking(
        self,
        clip_id,
        track_id,
        prediction,
        what,
        confidence,
        region,
        frame,
        mass,
        blank,
        tracking,
        last_prediction_frame,
        model_id,
        track_start_time,
        confident,
    ):
        pass

    @dbus.service.signal(DBUS_NAME, signature="ii")
    def TrackFiltered(self, clip_id, track_id):
        pass

    @dbus.service.signal(DBUS_NAME, signature="xb")
    def Recording(self, timestamp, is_recording):
        pass

    # this is used to receive information from post process and then pass it on as a signal to any other
    # services listening
    @dbus.service.method(DBUS_NAME, in_signature="iiaisiaiiibbisxb")
    def TrackReprocessed(
        self,
        clip_id,
        track_id,
        prediction,
        what,
        confidence,
        region,
        frame,
        mass,
        blank,
        tracking,
        last_prediction_frame,
        model_id,
        clip_end_time,
        confident,
    ):
        # just passing on the tracking info
        return self.TrackingReprocessed(
            clip_id,
            track_id,
            prediction,
            what,
            confidence,
            region,
            frame,
            mass,
            blank,
            tracking,
            last_prediction_frame,
            str(model_id),
            dbus.Int64(clip_end_time),
            confident,
        )
        # pass

    @dbus.service.signal(DBUS_NAME, signature="iiaisiaiiibbisxb")
    def TrackingReprocessed(
        self,
        clip_id,
        track_id,
        prediction,
        what,
        confidence,
        region,
        frame,
        mass,
        blank,
        tracking,
        last_prediction_frame,
        model_id,
        clip_end_time,
        confident,
    ):
        pass

    @dbus.service.signal(DBUS_NAME)
    def LabelsUpdated(self):
        pass

    @dbus.service.signal(DBUS_NAME)
    def ServiceStarted(self):
        pass


# The recorder only waits for the root filesystem to start, so on a boot where it gets going
# early (its imports are quick, or the boot is) the system bus may not be up when it first
# wants it. Without the retry its D-Bus service is lost for the rest of the run, and test
# recordings, tracking signals and the like with it.
BUS_RETRY_SECONDS = 120


def connect_to_system_bus(main_loop_class, should_stop=None):
    """Returns None if should_stop() becomes true while waiting for the bus."""
    give_up = time.time() + BUS_RETRY_SECONDS
    logged = False
    while True:
        if should_stop is not None and should_stop():
            return None
        try:
            # private=True: otherwise, if this process already has a shared system bus
            # connection (made earlier, or inherited over a fork), it's returned as is and
            # mainloop is silently ignored, so our main loop wouldn't handle its messages.
            return dbus.SystemBus(mainloop=main_loop_class(), private=True)
        except dbus.exceptions.DBusException as e:
            if time.time() > give_up:
                raise
            if not logged:
                logging.info("System bus isn't up yet, retrying: %s", e)
                logged = True
            time.sleep(0.5)


class DbusService:
    def __init__(
        self,
        headers,
        take_snapshot_fn,
        labels,
        get_thumbnail,
        thumbnail_dir,
        parse_file,
        is_parsing_file,
        is_ready,
        classifier_loaded=True,
    ):
        import dbus.mainloop.glib
        from dbus.mainloop.glib import DBusGMainLoop
        from gi.repository import GLib

        DBusGMainLoop(set_as_default=True)
        dbus.mainloop.glib.threads_init()
        self.loop = GLib.MainLoop()

        self.service = Service(
            headers,
            take_snapshot_fn,
            labels,
            get_thumbnail,
            thumbnail_dir,
            parse_file,
            is_parsing_file,
            is_ready,
            classifier_loaded,
        )
        self.t = Thread(
            target=self.run_server,
        )
        self.started = False
        # set once the Service is exported on the bus, emitting signals before
        # this raises AttributeError as dbus.service.Object isn't initialised
        self.registered = False
        self.t.daemon = True
        self.t.start()

    def update_service(
        self,
        headers,
        take_snapshot_fn,
        labels,
        get_thumbnail,
        thumbnail_dir,
        parse_file,
    ):
        if self.service is None:
            return
        self.service.headers = headers
        self.service.take_snapshot = take_snapshot_fn
        self.service.labels = labels
        self.service.get_thumbnail = get_thumbnail
        self.service.thumbnail_dir = thumbnail_dir
        self.service.parse_file = parse_file

    def quit(self):
        self.loop.quit()
        self.registered = False
        self.service = None

    @property
    def ready(self):
        return self.registered and self.service is not None

    def run_server(
        self,
    ):
        from dbus.mainloop.glib import DBusGMainLoop

        session_bus = None
        try:
            # quit() can be called while waiting for the bus, which sets service to None
            session_bus = connect_to_system_bus(
                DBusGMainLoop, should_stop=lambda: self.service is None
            )
            service = self.service
            if session_bus is None or service is None:
                logging.info("Dbus service quit before it started")
                self.started = True
                if session_bus is not None:
                    session_bus.close()
                return
            name = dbus.service.BusName(DBUS_NAME, session_bus)
            service.start_service(session_bus)
            self.registered = True
            self.started = True
            self.loop.run()
        except:
            logging.error("Couldn't run loop", exc_info=True)
            self.started = True
            self.quit()

    def tracking(
        self,
        clip_id,
        track,
        track_prediction,
        tracking,
        model_id,
        track_start_time,
    ):
        region = track.bounds_history[-1]
        logging.debug(
            "Tracking?  %s region %s prediction %s track %s",
            tracking,
            region,
            None if track_prediction is None else track_prediction.description(),
            track.id,
        )
        if not self.ready:
            return
        if (
            track_prediction is not None
            and track_prediction.last_frame_classified is not None
        ):
            predictions = track_prediction.get_normalized_score().copy()
            tag, confidence, confident = dbus_prediction(track_prediction)
            predictions = np.uint8(np.round(predictions * 100))
            self.service.Tracking(
                clip_id,
                track.id,
                predictions,
                tag,
                confidence,
                region.to_ltrb(),
                region.frame_number,
                region.mass,
                region.blank,
                tracking,
                track_prediction.last_frame_classified,
                str(model_id),
                int(track_start_time * 1000),  # convert to ms
                confident,
            )
        else:
            self.service.Tracking(
                clip_id,
                track.id,
                [],
                "",
                0,
                region.to_ltrb(),
                region.frame_number,
                region.mass,
                region.blank,
                tracking,
                0,
                str(model_id),
                int(track_start_time * 1000),  # convert to ms
                False,
            )

    def track_filtered(self, clip_id, track_id):
        if not self.ready:
            return
        self.service.TrackFiltered(clip_id, track_id)

    def recording(self, epoch_time, is_recording):
        if not self.ready:
            return False
        # convert to ms
        self.service.Recording(dbus.Int64(int(epoch_time * 1000)), is_recording)
        return True

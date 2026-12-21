from datetime import datetime
import logging
import yaml

from datetime import timedelta
from piclassifier.recorder import Recorder
from ml_tools.logs import init_logging
from multiprocessing import Process
from .eventreporter import log_event

CPTV_EXT = ".cptv"


class CPTVRecorder(Recorder):
    def __init__(
        self,
        thermal_config,
        headers,
        name="CPTVRecorder",
        **args,
    ):
        super().__init__(
            thermal_config,
            headers,
            name,
            CPTV_EXT,
            **args,
        )

    def new_recording(
        self, background_frame, preview_frames, temp_thresh, frame_time, motion_config
    ):
        self.frames = 0
        can_rec = self.can_record(frame_time)
        if not can_rec:
            return False
        self.rec_p = Process(
            target=record,
            args=(
                self.frame_q,
                self.filename,
                temp_thresh,
                self.preview_secs,
                motion_config,
                self.headers,
                self.location_config,
                self.device_config,
                datetime.fromtimestamp(frame_time),
                background_frame,
                preview_frames,
                self.status,
            ),
        )
        self.rec_p.start()
        return True

    def final_name(self):
        return self.output_dir / self.filename.with_suffix(self.file_extention).name


def motion_config_header(motion_config, temp_thresh, status=None):
    """The motion config field of the CPTV header, as bytes (or None for no field).

    Startup, shutdown and test recordings have `status: <status>` first, as tc2-firmware
    writes it, so the API can mark the recording with it. It comes first so that the
    truncation can't cut it off.
    """
    text = ""
    if status:
        text += f"status: {status}\n"
    if motion_config is not None:
        motion_config.temp_thresh = temp_thresh
        text += yaml.dump(motion_config.as_dict())
    return text.encode()[:255] if text else None


def record(
    queue,
    filename,
    temp_thresh,
    preview_secs,
    motion_config,
    headers,
    location_config,
    device_config,
    rec_dt,
    background_frame=None,
    init_frames=None,
    status=None,
    name="CPTVRecorder",
):
    init_logging()
    frames = 0
    try:
        from cptv import CPTVWriter, Frame

        logging.info("%s Recorder %s started", name, filename.resolve())
        f = open(filename, "wb")
        writer = CPTVWriter(f)
        if rec_dt is None:
            writer.timestamp = datetime.now()
        else:
            writer.timestamp = rec_dt

        writer.latitude = location_config.latitude
        writer.longitude = location_config.longitude
        writer.preview_secs = preview_secs
        motion_config_bytes = motion_config_header(motion_config, temp_thresh, status)
        if motion_config_bytes is not None:
            writer.motion_config = motion_config_bytes
        if headers.model:
            writer.model = headers.model.encode()
        if headers.brand:
            writer.brand = headers.brand.encode()
        if headers.firmware:
            writer.firmware = headers.firmware.encode()
        writer.camera_serial = headers.serial
        if background_frame is not None:
            frame = Frame(background_frame, timedelta(), timedelta(), 0, 0)
            frame.background_frame = True
            writer.background_frame = frame
        # add brand model fps etc to cptv when python-cptv supports
        if device_config.name:
            writer.device_name = device_config.name.encode()
        if device_config.device_id:
            writer.device_id = device_config.device_id

        writer.write_header()
        if init_frames is not None:
            for frame in init_frames:
                writer.write_frame(frame)
                frames += 1
        while True:
            frame = queue.get()
            if isinstance(frame, int) and frame == 0:
                writer.close()
                break
            writer.write_frame(frame)
            frames += 1

    except Exception as ex:
        logging.error("%s Error Recording %s", name, filename.resolve(), exc_info=True)
        log_event("error-recording", ex)
        try:
            writer.close()
        except:
            pass
    finally:
        if not f.closed:
            f.close()
    logging.info("%s Recorder %s Written %s", name, filename.resolve(), frames)

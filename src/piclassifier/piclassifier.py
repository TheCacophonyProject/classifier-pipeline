from datetime import datetime, timedelta
import json
import logging
import os
import time
import psutil
import numpy as np
import logging
from queue import Queue, Full, Empty

from .motiondetector import SlidingWindow
from .processor import Processor

from ml_tools.logs import init_logging
from . import beacon

from piclassifier.attiny import clear_stale_recording_state, set_recording_state
from pathlib import Path
from functools import partial
from piclassifier import utils
from .signals import (
    PARSING_FILE,
    PARSED,
    SNAPSHOT_SIGNAL,
    STOP_SIGNAL,
    SKIP_SIGNAL,
    snapshot_signal_status,
)
import time

track_extractor = None
clip = None
fp_model = None
classifier = None

CAMERA_SOURCE = "camera"
FILE_SOURCE = "file"


def put_asoldest(queue, item):
    try:
        queue.put_nowait(item)
    except Full:
        try:
            queue.get_nowait()
        except Empty:
            pass
        try:
            queue.put_nowait(item)
        except Full:
            pass


def run_classifier(
    frame_queue, response_queue, config, thermal_config, headers, classify=True
):
    from .headerinfo import HeaderInfo

    init_logging(name="piclassifier")
    pi_classifier = None
    try:
        pi_classifier = PiClassifier(config, thermal_config, headers, classify)
        while True:
            item = frame_queue.get()
            if isinstance(item, str):
                if item == STOP_SIGNAL:
                    logging.info("PiClassifier received stop signal")
                    pi_classifier.disconnected()
                    return
                if item == SKIP_SIGNAL:
                    pi_classifier.skip_frame()
                elif item.startswith(SNAPSHOT_SIGNAL):
                    pi_classifier.take_snapshot(status=snapshot_signal_status(item))
            elif isinstance(item, HeaderInfo):
                pi_classifier.update_headers(item)
            else:
                pi_classifier.process_frame(item[0], item[1], CAMERA_SOURCE)
            if pi_classifier.parsing_file:

                response_queue.put(PARSING_FILE)
                while pi_classifier.parsing_file:
                    logging.info("Waiting for parse file to finish")
                    time.sleep(10)
                response_queue.put(PARSED)

    except:
        logging.error("Error running classifier restarting ..", exc_info=True)
        if pi_classifier is not None:
            pi_classifier.disconnected()
        return


predictions = None
# the PiClassifier in this process, for on_recording_stopping
pi_classifier_instance = None


class PiClassifier(Processor):
    """Classifies frames from leptond"""

    NUM_CONCURRENT_TRACKS = 1
    DEBUG_EVERY = 20
    MAX_CONSEC = 1
    # after every MAX_CONSEC frames skip this many frames
    # this gives the cpu a break

    # if we dont classify only skip 9 frames
    SHORT_SKIP_FRAMES = 9

    # try classify a non fp track every X frames
    SKIP_FRAMES = 25
    # only do another full classification on the same track after this many frames
    PREDICT_EVERY = 40

    # run fp model predictions every X frames
    FP_MODEL_SKIP_FRAMES = 10
    # only do another fp classification on the same track after this many frames
    FP_PREDICT_EVERY = 30

    def __init__(
        self,
        config,
        thermal_config,
        headers,
        classify,
        preview_type=None,
        seed=None,
        parsing_file_only=False,
    ):
        self.parsing_file = False
        self.initialised = False
        self.seed = seed
        self.constant_recorder = None
        self.headers = headers
        global output_dir
        output_dir = thermal_config.recorder.output_dir
        # ensure thumb dir is made
        thumbnail_dir = Path(output_dir) / "thumbnails"
        thumbnail_dir.mkdir(exist_ok=True)
        self.classifier = None
        self.fp_model = None
        self.classify = classify

        super().__init__(thumbnail_dir, False or not self.classify)
        self.recorder = None
        self.snapshot_recorder = None
        self.snapshot_pending = False
        # The status ("startup", "shutdown", "test") of the pending snapshot, if any.
        self.snapshot_pending_status = None
        self.processing_frame = False
        self._output_dir = thermal_config.recorder.output_dir
        self.classifier_initialised = False
        self.frame_num = 0
        self.clip = None
        self.prev_clip = None
        self.enable_per_track_information = False
        self.next_classify_frame = 0
        self.next_fp_classification_frame = 0
        self.classified_consec = 0
        self.config = config
        self.predictions = {}
        self.process_time = 0
        self.tracking_time = 0
        self.identify_time = 0
        self.fp_identify_time = 0
        self.total_time = 0
        self.rec_time = 0
        self.fp_time = 0
        self.monitored_tracks = {}
        self.recording = False
        self.tracking_events = self.classify
        self.bluetooth_beacons = thermal_config.base_motion.bluetooth_beacons
        self.preview_frames = thermal_config.recorder.preview_secs * headers.fps
        self.fps_timer = SlidingWindow((headers.fps * 3), np.float32)
        self.preview_type = preview_type
        self.max_keep_frames = None if preview_type else 0
        self.track_extractor = None
        self.use_low_power_mode = thermal_config.recorder.use_low_power_mode
        # The ATtiny's recording flag stops tc2-agent/the RP2040 firmware being restarted while a
        # recording is in progress, so only a classifier making live recordings may touch it. In
        # low power, and in medium power (which is only used in low power mode), the RP2040
        # makes the recordings and owns the flag. Parsing a file (e.g. one handed over from medium
        # power) isn't a live recording either, whatever the config says by then.
        self.manages_recording_flag = (
            not self.use_low_power_mode and not parsing_file_only
        )
        global pi_classifier_instance
        pi_classifier_instance = self
        if self.manages_recording_flag:
            clear_stale_recording_state()

        self.max_keep_frames = 25
        self.max_pred_frames = None

        if self.classify:
            self.init_classifiers(config.classify.models, preview_type)
            self.update_service_labels()

        if self.fp_model is not None:
            self.fp_model.load_model()
        if self.classifier is not None and not self.classifier.run_over_network:
            self.classifier.load_model()

        self.thermal_config = thermal_config
        self.init_thermal()

        global track_extractor
        track_extractor = self.track_extractor

        self.meta_dir = os.path.join(thermal_config.recorder.output_dir)
        if not os.path.exists(self.meta_dir):
            os.makedirs(self.meta_dir)
        self.parsing_file = False
        self.initialised = True

    def update_headers(self, headers):
        from .cptvmotiondetector import CPTVMotionDetector

        self.headers = headers
        self.reset()
        self.init_recorders()
        # motion config needs to be dependent on model
        motion_config = self.thermal_config.base_motion.use_defaults_for(headers.model)

        self.motion_detector = CPTVMotionDetector(
            self.thermal_config,
            motion_config,
            self.tracking_config.motion.dynamic_thresh,
            self.headers,
        )

    def is_ready(self):
        if self.classify and self.initialised:
            return self.classifier_ready(0)
        return self.initialised

    def set_recording_flag(self, is_recording):
        if not self.manages_recording_flag:
            return
        # A file parsed through the dbus ParseFile call isn't a live recording either. Always
        # clear though: parse_file stops a live recording after setting parsing_file.
        if is_recording and self.parsing_file:
            return
        set_recording_state(is_recording)

    def is_parsing_file(self):
        return self.headers.source if self.parsing_file else None

    def parse_file(self, file, fps, seed):
        max_sleep = 30
        slept = 0
        while not self.initialised:
            logging.info("Trying to parse file but not initialized waiting 1 second")
            time.sleep(1)
            slept += 1
            if slept >= max_sleep:
                logging.info(
                    "Processor failed to become ready initialized %s", self.initialised
                )
        if self.parsing_file:
            logging.info("Already parsing file so not parsing %s", file)
            return
        pre_headers = self.headers
        try:
            slept = 0
            self.parsing_file = True
            self.classifier_ready()
            while self.processing_frame:
                logging.info("Trying to parse file but processesor is busy")
                time.sleep(1)
                slept += 1
                if slept >= max_sleep:
                    logging.info(
                        "Processor failed to become ready process frame is %s",
                        self.processing_frame,
                    )
                    return
            self.reset()

            logging.info("Parsing %s", file)
            from cptv_rs_python_bindings import CptvReader
            from cptv import Frame
            from .headerinfo import HeaderInfo

            frame_queue = Queue(maxsize=5)
            telemetry_size = 160 * 4
            reader = CptvReader(str(file))
            header = reader.get_header()
            headers = HeaderInfo(
                res_x=header.x_resolution,
                res_y=header.y_resolution,
                fps=9,
                brand=header.brand if header.brand else None,
                model=header.model if header.model else None,
                frame_size=header.x_resolution * header.y_resolution * 2
                + telemetry_size,
                pixel_bits=16,
                serial="",
                firmware="",
                source=str(file),
            )

            self.update_headers(headers)
            if not self.recorder.postprocess:
                from .dummyrecorder import DummyRecorder

                self.recorder = DummyRecorder(
                    self.thermal_config,
                    self.headers,
                    on_recording_stopping=self.recorder.on_recording_stopping,
                )

            self.motion_detector.force_record = True
            from threading import Thread

            preview_thread = Thread(
                target=utils.preview_socket,
                args=(
                    headers,
                    frame_queue,
                ),
                daemon=True,
            )
            preview_thread.start()
            if self.classify and self.classifier:
                if seed is not None and seed >= 0:
                    self.classifier.seed = seed
                else:
                    self.classifier.seed = header.timestamp
            if self.fp_model is not None:
                self.fp_model.seed = self.classifier.seed
            read = 0
            while True:
                frame = reader.next_frame()

                if frame is None:
                    break
                # to get extra properties and allow pickling convert to cptv.Frame
                frame = Frame(
                    frame.pix,
                    timedelta(milliseconds=frame.time_on),
                    timedelta(milliseconds=frame.last_ffc_time),
                    frame.temp_c,
                    frame.last_ffc_temp_c,
                    frame.background_frame,
                )

                put_asoldest(frame_queue, frame)

                frame.ffc_imminent = False
                frame.ffc_status = 0

                if frame.background_frame:
                    self.motion_detector._background._background = frame.pix

                    continue
                try:
                    self.process_frame(frame, time.time(), FILE_SOURCE)
                except:
                    logging.error("Could not process frame from file ", exc_info=True)
                if fps is not None and fps > 0:
                    time.sleep(1.0 / fps)
                read += 1
                # if read % 90==0:
                #     utils.print_memory_usage()
            put_asoldest(frame_queue, STOP_SIGNAL)
            self.reset()

            while self.recorder is not None and self.recorder.recording:
                logging.info(
                    "Trying to end parse file but still recording so waiting 5 seconds"
                )
                time.sleep(5)
            preview_thread.join(7)
            if preview_thread.is_alive():
                logging.info(
                    "Preview thread did not stop in time, it will be abandoned"
                )
        except:
            logging.error("Could not parse file %s", exc_info=True)
        self.motion_detector.force_record = False

        self.reset()
        self.update_headers(pre_headers)

        self.parsing_file = False

    def init_thermal(self):
        from .cptvmotiondetector import CPTVMotionDetector

        logging.info("Running on Thermal")
        self.tracking_config = self.config.tracking

        if self.classify:
            self.init_tracking()
        self.init_recorders()
        self.type = "thermal"
        motion_config = self.thermal_config.base_motion.use_defaults_for(
            self.headers.model
        )
        self.motion_detector = CPTVMotionDetector(
            self.thermal_config,
            motion_config,
            self.tracking_config.motion.dynamic_thresh,
            self.headers,
        )

    def init_recorders(self):
        recording_stopping_callback = partial(
            on_recording_stopping,
            output_dir=self._output_dir,
            service=self.service,
            tracking_events=self.tracking_events,
        )

        if self.thermal_config.recorder.disable_recordings:
            from .dummyrecorder import DummyRecorder

            self.recorder = DummyRecorder(
                self.thermal_config,
                self.headers,
                on_recording_stopping=recording_stopping_callback,
            )
        else:
            from .cptvrecorder import CPTVRecorder

            self.recorder = CPTVRecorder(
                self.thermal_config,
                self.headers,
                on_recording_stopping=recording_stopping_callback,
            )

        if self.thermal_config.throttler.activate:
            from .throttledrecorder import ThrottledRecorder

            self.recorder = ThrottledRecorder(
                self.recorder,
                self.thermal_config,
                self.headers,
                on_recording_stopping=recording_stopping_callback,
            )

        # dont want snaps getting reprocessed
        postprocess = self.thermal_config.base_motion.postprocess
        self.thermal_config.base_motion.postprocess = False
        self.snapshot_recorder = CPTVRecorder(
            self.thermal_config,
            self.headers,
            on_recording_stopping=recording_stopping_callback,
            constant_recorder=False,
            name="CPTV Snapshot",
            file_suffix="-snap",
        )
        self.thermal_config.base_motion.postprocess = postprocess

        if self.thermal_config.recorder.constant_recorder:
            self.constant_recorder = CPTVRecorder(
                self.thermal_config,
                self.headers,
                on_recording_stopping=recording_stopping_callback,
                name="CPTV Constant",
                constant_recorder=True,
            )

    def init_tracking(self):
        from track.cliptrackextractor import ClipTrackExtractor

        self.track_extractor = ClipTrackExtractor(
            self.config.tracking,
            self.config.classify.cache_to_disk,
            keep_frames=False,
            calc_stats=False,
            update_background=False,
            from_pi=True,
        )

    def init_classifiers(self, models_config, preview_type, load_model=False):

        from ml_tools.interpreter import get_interpreter
        from classify.trackprediction import Predictions

        model = None
        fp_config = None
        for model_config in models_config:
            if model_config.type != "RandomForest":
                model = model_config
            else:
                fp_config = model_config

        if model is not None:
            self.classifier = get_interpreter(
                model,
                run_over_network=model.run_over_network,
                load_model=load_model,
                seed=self.seed,
            )
            global classifier
            classifier = self.classifier
            self.frames_per_classify = (
                self.classifier.params.square_width
                * self.classifier.params.square_width
            )
            if self.frames_per_classify > 1:
                self.predict_from_last = 100

            self.max_keep_frames = (
                self.frames_per_classify * 2 if not preview_type else None
            )
            self.max_keep_frames = 12 * 9
            self.predictions[model.id] = Predictions(
                self.classifier.labels,
                model,
                self.classifier.thresholds_per_label,
                scale_thresholds=classifier.scale_thresholds,
                short_thresholds_per_label=self.classifier.short_thresholds_per_label,
                prediction_weighting=self.classifier.prediction_weighting,
                weight_powers=self.classifier.weight_powers,
            )
            self.num_labels = len(self.classifier.labels)
            # if                 self.classifier.params.segment_types[0] != "ALL_RANDOM_SECTIONS":
            # logging.info(
            #     "Ignoring segment types %s and using ALL_RANDOM",
            #     self.classifier.params.segment_types,
            # )

            # self.classifier.params["segment_types"] = ["ALL_RANDOM"]
            logging.info("Labels are %s ", self.classifier.labels)
            global predictions
            predictions = self.predictions
            try:
                self.fp_index = self.classifier.labels.index("false-positive")
            except ValueError:
                self.fp_index = None
        if fp_config is not None:
            self.fp_model = get_interpreter(
                fp_config, load_model=load_model, seed=self.seed
            )
            global fp_model
            fp_model = self.fp_model
            self.predictions[self.fp_model.id] = Predictions(
                self.fp_model.labels,
                fp_config,
                self.fp_model.thresholds_per_label,
                scale_thresholds=self.fp_model.scale_thresholds,
                short_thresholds_per_label=self.fp_model.short_thresholds_per_label,
                prediction_weighting=self.fp_model.prediction_weighting,
                weight_powers=self.fp_model.weight_powers,
            )

    def new_clip(self, preview_frames, received_at):
        from track.clip import Clip

        self.clip = Clip(
            self.tracking_config,
            "stream",
            model=self.headers.model,
            type=self.type,
            calc_stats=False,
            fps=self.headers.fps,
        )
        global clip
        clip = self.clip
        self.clip.video_start_time = datetime.now() - timedelta(
            seconds=len(preview_frames) / self.headers.fps
        )

        self.clip.num_preview_frames = len(preview_frames)
        self.next_classify_frame = 0
        self.next_fp_classification_frame = 0
        self.clip.set_res(self.res_x, self.res_y)
        self.clip.set_frame_buffer(
            self.config.classify.cache_to_disk,
            keep_frames=(
                self.max_keep_frames > 0 if self.max_keep_frames is not None else True
            ),
            max_frames=self.max_keep_frames,
        )

        self.clip.update_background(self.motion_detector.background.copy())
        self.clip._background_calculated()
        if not self.classify:
            return
        # no need to retrack all of preview
        background_frames = None
        track_frames = 1
        new_tracks = self.track_extractor.start_tracking(
            self.clip,
            preview_frames,
            track_frames=track_frames,
            background_alg=self.motion_detector._background,
        )
        for t in new_tracks:
            t.received_at = received_at

    def classifier_ready(self, timeout=45):
        if not self.classify or not self.classifier.run_over_network:
            return True
        from classify.clipclassifier import classify_ready

        logging.info(
            "Checking if classifier is ready at %s",
            f"http://127.0.0.1:{self.classifier.port}/ready",
        )
        classifier_is_ready = classify_ready(
            f"http://127.0.0.1:{self.classifier.port}/ready", timeout
        )
        return classifier_is_ready

    def startup_classifier(self):
        self.classifier_initialised = True
        if self.classifier.run_over_network:
            return
        # classifies an empty frame to force loading of the model into memory
        num_inputs, in_shape = self.classifier.shape()
        if num_inputs > 1:
            zero_input = []
            for shape in in_shape:
                zero_input.append(np.zeros((1, *shape[1:]), np.float32))
        else:
            zero_input = np.zeros((1, *in_shape[1:]), np.float32)
        self.classifier.predict(zero_input)

    def get_active_tracks(self):
        """
        Gets current clips active_tracks and returns the top NUM_CONCURRENT_TRACKS order by priority
        """
        active_tracks = self.clip.active_tracks
        active_tracks = [track for track in active_tracks if len(track) >= 8]
        return active_tracks

    def identify_last_frame(self):
        """
        Runs through track identifying segments, and then returns it's prediction of what kind of animal this is.
        One prediction will be made for every active_track of the last frame.
        :return: TrackPrediction object
        """
        if (
            self.next_fp_classification_frame >= self.clip.current_frame
            and self.next_classify_frame >= self.clip.current_frame
        ):
            return

        self.next_fp_classification_frame += PiClassifier.FP_MODEL_SKIP_FRAMES
        active_tracks = self.get_active_tracks()
        new_prediction = False
        if len(active_tracks) == 0:
            return False

        if self.fp_model is not None:
            fp_time = time.time()
            for track in active_tracks:
                start = time.time()
                if self.classifier is not None:
                    full_model = self.predictions[self.classifier.id].prediction_for(
                        track.id
                    )
                    if full_model is not None and full_model.num_frames_classified > 0:
                        logging.debug(
                            "Skipping fp model for %s as has full model prediction",
                            track,
                        )
                        continue
                track_prediction = self.predictions[
                    self.fp_model.id
                ].get_or_create_prediction(
                    track,
                    keep_all=True,
                )
                if (
                    track_prediction.last_frame_classified is not None
                    and self.clip.current_frame - track_prediction.last_frame_classified
                    < PiClassifier.FP_PREDICT_EVERY
                ):
                    logging.debug(
                        "Skipping %s #%s last %s",
                        track,
                        self.clip.current_frame,
                        track_prediction.last_frame_classified,
                    )
                    continue
                result = self.fp_model.predict_track(
                    clip,
                    track,
                    predict_from_last=45,
                    max_frames=PiClassifier.FP_PREDICT_EVERY // 5,
                    num_predictions=1,
                    last_frame_predicted=track_prediction.last_frame_classified,
                )
                if result is None:
                    track_prediction.last_frame_classified = self.clip.current_frame
                    continue
                frames, prediction, mass = result
                if prediction is None:
                    track_prediction.last_frame_classified = self.clip.current_frame
                    continue
                track_prediction.classified_frames(
                    frames, prediction, mass, regions=track.bounds_history
                )

                logging.debug(
                    "Track %s is predicted as %s took %s track frames %s",
                    track,
                    track_prediction.description(),
                    time.time() - start,
                    len(track),
                )
                new_prediction = True
            self.fp_identify_time += time.time() - fp_time
        if (
            self.classifier is not None
            and self.next_classify_frame <= self.clip.current_frame
        ):
            id_start = time.time()
            # only do a short skip if we dont do any predictions
            # this will be because we dont have enough frames
            skip = PiClassifier.SHORT_SKIP_FRAMES
            animal_tracks = self.get_active_animal_tracks_for_predicting()
            # filter based of fp model
            for i, track in enumerate(animal_tracks):
                logging.debug("Running full classifier on %s", track)
                track_prediction = self.predictions[
                    self.classifier.id
                ].get_or_create_prediction(track, keep_all=True)
                start = time.time()
                pred_result = self.classifier.predict_recent_frames(
                    clip,
                    track,
                    predict_from_last=self.predict_from_last,
                    num_predictions=1,
                )
                if pred_result is None:
                    logging.info("Cant predict %s at %s", track, clip.current_frame)
                    track_prediction.last_frame_classified = self.clip.current_frame
                    continue
                prediction, frames, mass = pred_result
                skip = PiClassifier.SKIP_FRAMES

                if prediction is None:
                    track_prediction.last_frame_classified = self.clip.current_frame
                    continue

                # if previous prediction frames were less than 25 then this prediction makes up 100% of the final prediction
                if track_prediction.previous_prediction_was_short():
                    logging.info("Resetting as was short")
                    track_prediction.reset()
                    # track_prediction.scale_by_overlap(frames[0])
                logging.info("Predicting with %s frames", len(frames[0]))
                track_prediction.classified_frames(
                    frames, prediction, mass, regions=track.bounds_history
                )

                logging.info(
                    "Track %s is predicted as %s took %s track frames %s",
                    track,
                    track_prediction.description(),
                    time.time() - start,
                    len(track),
                )
                new_prediction = True

            self.identify_time += time.time() - id_start
            self.next_classify_frame += skip

        for i, track in enumerate(active_tracks):
            if self.tracking_events:
                track_prediction, model_id = self.get_best_prediction(track.id)
                if track_prediction is None:
                    continue
                predicted_tags = track_prediction.predicted_tags(group_by_parents=False)
                if "false-positive" not in predicted_tags:
                    track_prediction.tracking = True
                    self.monitored_tracks[track.id] = track
                elif track_prediction.tracking:
                    # tracking ended as is false-positive
                    track_prediction.tracking = False
                    logging.info("Track received at %s", track.received_at)

                    self.service.tracking(
                        self.clip._id,
                        track,
                        track_prediction,
                        False,
                        model_id,
                        track.received_at,
                    )
                    if track.id in self.monitored_tracks:
                        del self.monitored_tracks[track.id]

        if self.bluetooth_beacons:
            if new_prediction:
                active_predictions = []
                for track in self.clip.active_tracks:
                    track_prediction, model_id = self.get_best_prediction(track.id)
                    if track_prediction:
                        active_predictions.append(track_prediction)
                beacon.classification(active_predictions)
        return new_prediction

    def get_active_animal_tracks_for_predicting(self):
        active_tracks = self.get_active_tracks()
        filtered = []
        least_fp_track = None
        for track in active_tracks:
            if self.fp_model is not None:
                pred, model_id = self.get_best_prediction(track.id)
                predicted_tags = pred.predicted_tags(group_by_parents=False)

                logging.debug(
                    "track %s -%s - %s",
                    track.id,
                    predicted_tags,
                    pred.normalized_best_score(),
                )
                if pred is not None:
                    if "false-positive" in predicted_tags:
                        confidence = pred.normalized_best_score()

                        if confidence >= 0.7:
                            if least_fp_track is None or least_fp_track[0] > confidence:
                                least_fp_track = (confidence, track)
                            logging.debug(
                                "Skipping track %s as is FP confidence %s",
                                track,
                                confidence,
                            )
                            continue

            pred = None
            if self.predictions is not None:
                pred = self.predictions[self.classifier.id].prediction_for(track.id)
            if pred is not None:
                if len(pred.predictions) < 2:
                    classify_every = PiClassifier.PREDICT_EVERY // 2
                else:
                    classify_every = PiClassifier.PREDICT_EVERY
                if (
                    pred.last_frame_classified is not None
                    and self.clip.current_frame - pred.last_frame_classified
                    < classify_every
                ):
                    logging.debug(
                        "Skipping %s as predicted %s and now at %s",
                        track,
                        pred.last_frame_classified,
                        self.clip.current_frame,
                    )
                    continue

            filtered.append(track)

        active_tracks = filtered
        if len(active_tracks) == 0:
            if least_fp_track is None:
                return []
            logging.debug("Using least fp track %s", least_fp_track[1])
            return [least_fp_track[1]]

        # choose most likely animals first
        active_tracks = sorted(
            active_tracks,
            key=lambda track: self.animal_ranking(track),
            reverse=True,
        )
        if len(active_tracks) > PiClassifier.NUM_CONCURRENT_TRACKS:
            active_tracks = active_tracks[: PiClassifier.NUM_CONCURRENT_TRACKS]
        return active_tracks

    def animal_ranking(self, track):
        track_pred, model_id = self.get_best_prediction(track.id)

        if track_pred is None or track_pred.class_best_score is None:
            return 0
        fp_confidence = track_pred.class_best_score[track_pred.fp_index] / np.sum(
            track_pred.class_best_score
        )
        return 1 - fp_confidence

    def update_thumbnail(self, clip, tracks):
        best_contour = None
        from ml_tools.imageprocessing import resize_and_pad, normalize
        import cv2
        from track.track import ThumbInfo

        for track in tracks:
            confidence = None
            tags = None
            if predictions is not None:
                pred, model_id = self.get_best_prediction(track.id)
                if pred is not None and pred.max_score is not None:
                    confidence = round(100 * pred.max_score)
                    tags = pred.predicted_tags(group_by_parents=False)
            regions = track.bounds_history
            if track.thumb_info is None:
                track.thumb_info = ThumbInfo(track.id)
            track.thumb_info.predicted_confidence = confidence
            track.thumb_info.predicted_tags = tags
            track.thumb_info.is_fp = tags is not None and "false-positive" in tags
            i = len(regions) - 1
            first_loop = True
            # go reverse and break when reach already checked frame
            while i >= 0:
                region = regions[i]
                if region.area == 0 or region.blank:
                    i -= 1
                    continue
                if (
                    track.thumb_info.last_frame_check is not None
                    and track.thumb_info.last_frame_check >= region.frame_number
                ):
                    break
                frame = clip.frame_buffer.get_frame(region.frame_number)

                if frame is None:
                    break

                if first_loop:
                    track.thumb_info.last_frame_check = region.frame_number
                first_loop = False
                assert frame.frame_number == region.frame_number
                if frame.mask is None:
                    # shouldn't happen if we really wanted can run on filtered but would require some thresholding
                    continue
                contour_image = frame.mask
                if region.mask_id is not None:
                    contour_image = (
                        np.uint8(region.subimage(frame.mask) == region.mask_id) * 255
                    )

                # only reason we are keeping mask
                frame.mask = None
                contours, _ = cv2.findContours(
                    contour_image,
                    cv2.RETR_EXTERNAL,
                    # cv2.CHAIN_APPROX_SIMPLE,
                    cv2.CHAIN_APPROX_TC89_L1,
                )

                contour_points = 0
                if len(contours) > 0:
                    contour_points = len(contours[0])
                if track.thumb_info.points < contour_points:
                    track.thumb_info.points = contour_points
                    track.thumb_info.region = region
                    track.thumb_info.thumb = None
                i -= 1
            if (
                best_contour is None
                or track.thumb_info.score() > best_contour.score()
                or (not track.thumb_info.is_fp and best_contour.is_fp)
            ):
                best_contour = track.thumb_info

        for track in tracks:
            if track.thumb_info.region is None:
                continue
            thumb_frame = track.thumb_info.region.frame_number
            if (
                track.thumb_info.thumb is None
                or thumb_frame > track.thumb_info.thumb_frame
            ):
                frame = clip.frame_buffer.get_frame(thumb_frame)
                thumb_thermal = track.thumb_info.region.subimage(frame.thermal)
                if thumb_thermal.shape[0] > 32 or thumb_thermal.shape[1] > 32:
                    thumb_thermal = resize_and_pad(thumb_thermal, (32, 32), None, None)
                track.thumb_info.thumb = np.uint16(thumb_thermal)
                track.thumb_info.thumb_frame = thumb_frame
        return best_contour

    def get_and_update_thumbnail(self, clip_id=None, track_id=None):
        # gets best thumbnail for prevodied clip and track id
        # if no track id is provided it will choose the best over all thumbnail
        # if the thumbnail info for tracks is old it will calculate thumbnail data for missing frames
        # and update the tracks thumb info to be the up to date best thumbnail frame
        if clip_id is not None:
            if self.prev_clip is not None and self.prev_clip._id == clip_id:
                logging.info("Finding thumbnail in previous clip %s", clip_id)
                if track_id is not None:
                    best_track = next(
                        iter(
                            track
                            for track in self.prev_clip.tracks
                            if track.id == track_id
                        ),
                        None,
                    )
                    if best_track is None:
                        logging.info("Couldn't find track %s", track_id)
                        return None
                else:
                    return self.prev_clip.thumb_info
                return best_track.thumb_info
            elif self.clip is None or self.clip._id != clip_id:
                logging.info("Cant find requested clip id %s", clip_id)
                return None
        elif self.clip is None:
            logging.info("Have no clip")
            return None
        if (
            self.clip.frame_buffer is None
            or self.clip.frame_buffer.frames is None
            or len(self.clip.frame_buffer.frames) == 0
        ):
            logging.info("Have no frames")
            return None

        # calculate on current clip
        with self.clip.frame_buffer.frame_lock:
            if track_id is not None:
                tracks = clip.tracks
                tracks = [track for track in tracks if track.id == track_id]
                if len(tracks) == 0:
                    logging.info("Couldn't find track %s", track_id)
                    return None
            else:
                tracks = self.clip.active_tracks
            best_contour = self.update_thumbnail(self.clip, tracks)
            if best_contour is None:
                return None
            return best_contour

    def reset(self):
        self.classified_consec = 0
        self.motion_detector.disconnected()
        if self.recorder and self.recorder.recording and self.tracking_events:
            self.recording = False
            self.service.recording(time.time(), False)
        self.recorder.force_stop()
        if self.snapshot_recorder:
            if self.snapshot_recorder.recording:
                self.snapshot_pending = True
                self.snapshot_pending_status = self.snapshot_recorder.status
            self.snapshot_recorder.force_stop()
        if self.constant_recorder is not None:
            self.constant_recorder.force_stop()

        self.end_clip()

    def disconnected(self):
        self.reset()
        self.service.quit()

    def skip_frame(self):
        # May want to update tracks so they know they have missed a frame and  the kalman filter can work
        pass

    def take_snapshot(self, status=None):
        """Take a short snapshot recording.

        status is written to the CPTV header's motion config: "startup" or
        "shutdown" for the window snapshots, "test" for a requested test recording.
        """
        if self.snapshot_recorder is None:
            logging.info("Snapshot recorder not ready, snapshot pending")
            self.snapshot_pending = True
            self.snapshot_pending_status = status
            return False
        self.snapshot_pending = False
        self.snapshot_pending_status = None
        started = self.snapshot_recorder.start_recording(
            None,
            [],
            self.motion_detector.temp_thresh,
            time.time(),
            None,
            test=self.parsing_file,
            status=status,
        )
        if not started:
            logging.info("Already taking snapshot recording")
            return False
        logging.info("Taking new snapshot recorder")
        self.snapshot_recorder.write_until = 2 * self.headers.fps
        return True

    def process_frame(self, lepton_frame, received_at, source):
        if self.parsing_file and source == CAMERA_SOURCE:
            return
        delay = time.time() - received_at
        if delay > 1:
            logging.info("Delay in process frame is %s", delay)
        self.processing_frame = True

        start = time.time()
        if (
            self.motion_detector.can_record()
            and not self.classifier_initialised
            and self.classify
        ):
            self.startup_classifier()
        self.motion_detector.process_frame(lepton_frame)
        self.process_time += time.time() - start
        if (
            self.snapshot_pending
            and self.snapshot_recorder is not None
            and not self.snapshot_recorder.recording
        ):
            self.take_snapshot(status=self.snapshot_pending_status)
        if self.snapshot_recorder.recording:
            self.snapshot_recorder.process_frame(False, lepton_frame, received_at)
        if self.constant_recorder is not None and self.motion_detector.can_record():
            if self.constant_recorder.recording:
                self.constant_recorder.process_frame(True, lepton_frame, received_at)
            else:
                logging.info("Starting new constant recorder")
                self.recording = self.constant_recorder.start_recording(
                    self.motion_detector.background,
                    [],
                    self.motion_detector.temp_thresh,
                    time.time(),
                    motion_config=self.motion_detector.config,
                )
                if self.recording:
                    self.set_recording_flag(True)
        if (
            not self.recorder.recording
            and self.motion_detector.movement_detected
            and not lepton_frame.ffc_imminent
            and not lepton_frame.ffc_status in [1, 2]
        ):
            s_r = time.time()
            preview_frames = self.motion_detector.preview_frames()
            self.recording = self.recorder.start_recording(
                self.motion_detector.background,
                preview_frames,
                self.motion_detector.temp_thresh,
                received_at,
                motion_config=self.motion_detector.config,
                test=self.parsing_file,
            )
            self.rec_time += time.time() - s_r
            if self.recording:
                if self.classify and self.classifier and not self.parsing_file:
                    # set the seed to be recording start time so that the predictions can be reproduced
                    self.classifier.seed = int(received_at * 1000000)
                    if self.fp_model is not None:
                        self.fp_model.seed = int(received_at * 1000000)
                if self.tracking_events:
                    self.service.recording(
                        received_at,
                        True,
                    )
                self.set_recording_flag(True)

                if self.bluetooth_beacons:
                    beacon.recording()
                t_start = time.time()
                self.new_clip(preview_frames, received_at)
                self.tracking_time += time.time() - t_start

        if self.recorder.recording:
            t_start = time.time()
            if self.classify:
                new_tracks, _ = self.track_extractor.process_frame(
                    self.clip, lepton_frame
                )
                for t in new_tracks:
                    t.received_at = received_at
                active_best = self.get_and_update_thumbnail()
                if self.clip.thumb_info is None or (
                    active_best is not None
                    and active_best.score() > self.clip.thumb_info.score()
                ):
                    self.clip.thumb_info = active_best
            self.tracking_time += time.time() - t_start
            s_r = time.time()

            self.recorder.process_frame(
                self.motion_detector.movement_detected, lepton_frame, received_at
            )
            self.rec_time += time.time() - s_r
            # recording stopped on this frame, tracks have been filtered and
            # the clip is finished so there is nothing more to report
            # we may want to change this to run a final classification
            if self.recorder.recording:
                if self.classify:
                    if self.motion_detector.calibrating:
                        # dont think we will get ffcs if we are recording
                        self.classified_consec = 0
                    else:
                        identified = self.identify_last_frame()
                        if not identified:
                            self.classified_consec = 0
                elif len(self.monitored_tracks) == 0 and self.tracking_events:
                    active_tracks = self.get_active_tracks()

                    active_tracks = [
                        track
                        for track in active_tracks
                        if len(track) > 10 and track.last_bound.mass > 16
                    ]
                    logging.debug(
                        "got active tracks bigger than 16 and longer than 10 frames %s",
                        active_tracks,
                    )

                    active_tracks = sorted(
                        active_tracks,
                        key=lambda track: track.last_mass,
                        reverse=True,
                    )

                    if len(active_tracks) > 0:
                        logging.debug(
                            "tracking by biggest mass %s",
                            active_tracks[0],
                        )
                        self.monitored_tracks[active_tracks[0].id] = active_tracks[0]

                if len(self.monitored_tracks) > 0:
                    monitored_tracks = list(self.monitored_tracks.values())
                    for monitored_track in monitored_tracks:
                        tracking = monitored_track in self.clip.active_tracks
                        model_id = None
                        track_prediction = None
                        if self.classify:
                            track_prediction, model_id = self.get_best_prediction(
                                monitored_track.id
                            )
                        self.service.tracking(
                            self.clip._id,
                            monitored_track,
                            track_prediction,
                            tracking,
                            model_id,
                            monitored_track.received_at,
                        )

                        if not tracking:
                            del self.monitored_tracks[monitored_track.id]
                            if self.classify:
                                track_prediction.tracking = False
        elif self.clip is not None:
            self.end_clip()

        if not self.recorder.recording and self.recording and self.tracking_events:
            self.recording = False
            self.service.recording(received_at, False)

        self.frame_num += 1
        self.total_time += time.time() - start
        if (
            self.motion_detector.can_record()
            and self.frame_num % PiClassifier.DEBUG_EVERY == 0
        ):
            if self.clip is not None:
                average = np.mean(self.fps_timer.get_frames())
                mem = process_mem()
                logging.debug(
                    "tracking %s %% process %s %%  identify %s %% FP Id %s %%  rec %s %% fps %s/sec process  system cpu %s process memory %s%% system memory %s behind by %s seconds",
                    round(100 * self.tracking_time / self.total_time, 3),
                    round(100 * self.process_time / self.total_time, 3),
                    round(100 * self.identify_time / self.total_time, 3),
                    round(100 * self.fp_identify_time / self.total_time, 3),
                    round(100 * self.rec_time / self.total_time, 3),
                    round(1 / average),
                    psutil.cpu_percent(),
                    mem,
                    psutil.virtual_memory()[2],
                    time.time() - received_at,
                )
            self.tracking_time = 0
            self.process_time = 0
            self.identify_time = 0
            self.fp_identify_time = 0
            self.total_time = 0
            self.rec_time = 0
        self.fps_timer.add(time.time() - start)
        self.processing_frame = False

    def create_mp4(self):
        from ml_tools.previewer import Previewer

        previewer = Previewer(self.config, self.preview_type)
        previewer.export_clip_preview(
            os.path.join(self.output_dir, str(self.clip.id) + ".mp4"),
            self.clip,
            self.predictions if self.classify else None,
        )

    def get_best_prediction(self, track_id):
        if self.classifier is not None:
            main_classifier = self.predictions[self.classifier.id].prediction_for(
                track_id
            )
            if (
                main_classifier is not None
                and main_classifier.num_frames_classified > 0
            ):
                return main_classifier, self.classifier.id
        if self.fp_model is not None:
            return (
                self.predictions[self.fp_model.id].prediction_for(track_id),
                self.fp_model.id,
            )
        return None, None

    def end_clip(self):
        if self.clip:
            global clip
            if self.preview_type:
                self.create_mp4()
            logging.debug(
                "Ending clip with %s tracks post filtering", len(self.clip.tracks)
            )
            if self.classify:
                for pred in self.predictions.values():
                    logging.info("Pred for model %s", pred.model.name)
                    for t_id, prediction in pred.prediction_per_track.items():
                        if prediction.max_score:
                            logging.info(
                                "Clip {} {} {} ".format(
                                    self.clip.id,
                                    t_id,
                                    prediction.description(),
                                )
                            )
                    pred.clear_predictions()
            # set so we can get thumbnail info
            self.prev_clip = clip
            self.prev_clip.frame_buffer = None
            self.clip = None
            self.monitored_tracks = {}
            clip = None

    @property
    def res_x(self):
        return self.headers.res_x

    @property
    def res_y(self):
        return self.headers.res_y

    @property
    def output_dir(self):
        return self._output_dir


def on_track_trapped(track):
    from piclassifier.trapcontroller import trigger_trap

    track.trap_reported = True
    # GP could make a prediction here

    global predictions

    tag = None
    if predictions is not None:
        pred = predictions.prediction_for(track.id)
        if pred is not None:
            tag = pred.predicted_tag()
            track.trap_tag = tag
    logging.warn("Trapped track %s with tag %s", track, tag)
    trigger_trap(tag)


def on_recording_stopping(
    filename, output_dir=None, service=None, tracking_events=False
):
    from ml_tools.tools import CustomJSONEncoder

    if pi_classifier_instance is not None:
        pi_classifier_instance.set_recording_flag(False)
    if "-snap" in filename.stem:
        return

    global clip, track_extractor, predictions
    if clip and track_extractor:
        # save thumbs
        filtered_tracks = track_extractor.apply_track_filtering(clip)
        if tracking_events:
            for track in filtered_tracks:
                service.track_filtered(clip._id, track.id)
        for track in clip.tracks:
            if track.thumb_info is not None:
                try:
                    np.save(
                        f"{str(output_dir)}/thumbnails/{clip.id}-{track.id}.npy",
                        track.thumb_info.thumb,
                    )
                except:
                    logging.error("Couldn't save thumbnail file ", exc_info=True)

        # filter criteria has been scaled so resize after
        # if track_extractor.scale is not None:
        #     for track in clip.tracks:
        #         for r in track.bounds_history:
        #             # bring back to orignal size
        #             r.rescale(1 / track_extractor.scale)

        meta_name = filename.with_suffix(".txt")
        logging.debug("saving meta to %s", meta_name)
        predictions_per_model = None

        if predictions is not None:
            predictions_per_model = predictions
        meta_data = clip.get_metadata(predictions_per_model)
        meta_data["algorithm"] = {}
        meta_data["algorithm"]["tracker_version"] = f"PI-{track_extractor.VERSION}"
        meta_data["metadata_source"] = "PI"
        if "-test" in filename.stem:
            # this is a test recording always use the same seed
            meta_data["seed"] = 0

        if clip.thumb_info is not None:
            meta_data["thumbnail"] = clip.thumb_info.to_metadata()
        if predictions is not None:
            models = []
            model_name = ""
            joiner = ""
            for model_preds in predictions.values():
                models.append(model_preds.model.as_dict())
                model_name = f"{model_name}{joiner}{model_preds.model.name}"
                joiner = " and "
            meta_data["algorithm"]["model_name"] = model_name
            meta_data["models"] = models

        with open(meta_name, "w") as f:
            json.dump(meta_data, f, indent=4, cls=CustomJSONEncoder)


def process_mem():
    # return the memory usage in percentage like top
    process = psutil.Process(os.getppid())
    return process.memory_percent()

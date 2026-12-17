import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from opensourceleg.actuators.brushed import MaxonActuator
from opensourceleg.logging import LOGGER
from opensourceleg.logging.logger import Logger
from opensourceleg.robots.vso import VSO
from opensourceleg.sensors.base import SensorBase
from opensourceleg.sensors.encoder import AS5048B
from opensourceleg.sensors.imu import LordMicrostrainIMU
from opensourceleg.utilities.softrealtimeloop import SoftRealtimeLoop

FREQUENCY = 200
DT = 1 / FREQUENCY
IMU_FREQUENCY = 500
IMU_UPDATE_TIMEOUT = 20  # ms; only reached when the packet buffer is dry
IMU_MAX_PACKETS = 0  # 0 = return every buffered packet; update() keeps the last (newest)
OFFLINE = False
PREDICT_EVERY = 50  # loops between predictions; samples are still collected every loop
CALIBRATION_CYCLES = 1000  # 5 s at 200 Hz
ML_TESTING = False  # True  # If True, ML model is loaded and run on the Pi; if False, ML model is not called.
SIDE = -1  # 1: left-leg lateral encoder (-1 if medial); -1: right-leg lateral (1 if medial)
ENCODER_ALPHA = 1  # EMA smoothing factor (~5 Hz cutoff at 200 Hz)
# All three models share the same ONNX signature: window (batch, 5, 1200) -> logits (batch, 5)
MODEL = "conv2d"  # "tcn" | "linear" | "conv2d"
MODEL_DIR = Path(__file__).resolve().parent / "trained_Models"
MODEL_PATHS = {
    "tcn": MODEL_DIR / "VSO_tcn.onnx",
    "linear": MODEL_DIR / "VSO_linear.onnx",
    "conv2d": MODEL_DIR / "VSO_conv2d.onnx",
}

WINDOW_SIZE = 1200  # 6 s at 200 Hz
STIFFNESS_PERCENT = 0  # overwritten by prompt_trial_config() at startup
ACTIVITY_LIST = ["FLAT", "INCLINE", "DECLINE", "STAIR ASCENT", "STAIR DESCENT"]
ACTIVITY = ACTIVITY_LIST[0]  # overwritten by prompt_trial_config() at startup

LOG_PATH = "./logs"
TRIAL_DURATION_S = 0  # 1:00 per condition. Set to 0 to run until Ctrl-C.
PROMPT_BEFORE_CALIBRATION = True  # wait for Enter so the subject can stand still

# Collection protocol. Key -> (condition slug, model class label, speed m/s, grade deg).
# The class label must be one of ACTIVITY_LIST, because that is the ONNX output order.
# Speed 0.0 means self-selected.
CONDITIONS: dict[str, tuple[str, str, float, int]] = {
    "1": ("LEVEL_10ms", "FLAT", 1.0, 0),
    "2": ("LEVEL_08ms", "FLAT", 0.8, 0),
    "3": ("INCLINE5_10ms", "INCLINE", 1.0, 5),
    "4": ("INCLINE5_08ms", "INCLINE", 0.8, 5),
    "5": ("INCLINE10_10ms", "INCLINE", 1.0, 10),
    "6": ("INCLINE10_08ms", "INCLINE", 0.8, 10),
    "7": ("DECLINE5_10ms", "DECLINE", 1.0, -5),
    "8": ("DECLINE5_08ms", "DECLINE", 0.8, -5),
    "9": ("DECLINE10_10ms", "DECLINE", 1.0, -10),
    "10": ("DECLINE10_08ms", "DECLINE", 0.8, -10),
    "11": ("STAIRUP", "STAIR ASCENT", 0.0, 0),
    "12": ("STAIRDOWN", "STAIR DESCENT", 0.0, 0),
}

# Stiffness is logged as a percentage of the orthosis's range. Converting to Nm/rad
# is left to post-processing, where the measured values live.
STIFFNESS_PERCENTS: list[int] = [0, 50, 100]

# Training feature order: ankle (deg), foot sagittal (deg), shank sagittal (deg), stiffness (Nm/rad), foot accel Y.
# NOTE: during collection features[3] holds the stiffness PERCENT, not Nm/rad.
FEATURE_MIN = np.array([
    -30.0,
    -45.0,
    -60.0,
    44.839,
    -4.0,
])  # The last element is the ankle encoder angle, which is not used for ML prediction.
FEATURE_MAX = np.array([
    30.0,
    45.0,
    60.0,
    246.531,
    4.0,
])  # The last element is the ankle encoder angle, which is not used for ML prediction.


def _prompt_choice(prompt: str, valid: dict) -> str:
    """Ask until the answer is one of `valid`'s keys."""
    while True:
        raw = input(prompt).strip()
        if raw in valid:
            return raw
        print(f"  Not a valid choice. Enter one of: {', '.join(str(k) for k in valid)}")


def prompt_trial_config() -> dict:
    """Ask which condition and stiffness this trial is, and build the CSV file name."""
    print("\n" + "=" * 62)
    print("VSO data collection - trial setup")
    print("=" * 62)
    print("Condition:")
    for key, (_slug, label, speed, grade) in CONDITIONS.items():
        speed_txt = "self-selected" if speed == 0.0 else f"{speed:.1f} m/s"
        grade_txt = f"{abs(grade)} deg" if grade else "-"
        print(f"  {key:>2}. {label:<14} {speed_txt:<14} {grade_txt}")
    slug, class_label, speed, grade = CONDITIONS[_prompt_choice("Condition [1-12]: ", CONDITIONS)]

    pct_keys = {str(p): p for p in STIFFNESS_PERCENTS}
    pct = pct_keys[_prompt_choice("\nStiffness [0/50/100]: ", pct_keys)]

    # The timestamp keeps a repeated condition from overwriting an earlier trial.
    # No ".csv" here: Logger.set_file_name() truncates at the first dot and appends it.
    # For the same reason, keep dots out of the condition slugs in CONDITIONS.
    file_name = f"ML_logger_{pct}_stiffness_{slug}_{time.strftime('%Y%m%d-%H%M%S')}"

    duration_txt = f"{TRIAL_DURATION_S:.0f} s" if TRIAL_DURATION_S else "until Ctrl-C"
    print("\n" + "-" * 62)
    print(f"  Condition : {slug}")
    print(f"  Label     : {class_label}")
    print(f"  Speed     : {'self-selected' if speed == 0.0 else f'{speed:.1f} m/s'}")
    print(f"  Grade     : {grade} deg")
    print(f"  Stiffness : {pct}%")
    print(f"  Duration  : {duration_txt}")
    print(f"  File      : {LOG_PATH}/{file_name}.csv")
    print("-" * 62)
    if input("Correct? [Enter to continue, anything else to abort]: ").strip():
        raise SystemExit("Aborted at trial setup.")

    return {
        "slug": slug,
        "class_label": class_label,
        "speed": speed,
        "grade": grade,
        "stiffness_percent": pct,
        "file_name": file_name,
    }


def register_trial_columns(datalog: Logger) -> None:
    """Register every CSV column for the current trial.

    Logger is a singleton, and set_file_name() does not clear its _header_written
    flag, so a second CSV in the same process would be written with no header.
    reset() does clear it, but it also clears the tracked variables, which is why
    they have to be registered again here for every trial.

    The lambdas read module-level names (loop_time, features, angle, trial) at call
    time, so they pick up whatever the current trial rebound them to.
    """
    datalog.track_function(lambda: loop_time, "Time (s)")
    datalog.track_function(lambda: features[3], "Stiffness (%)")
    datalog.track_function(lambda: features[0], "Ankle Angle IMU (deg)")
    datalog.track_function(lambda: features[1], "Foot Sagittal Angle (deg)")
    datalog.track_function(lambda: features[2], "Shank Sagittal Angle (deg)")
    datalog.track_function(lambda: features[4], "Accel Y Foot (m/s^2)")
    datalog.track_function(lambda: ACTIVITY, "Activity Label")
    datalog.track_function(lambda: trial["slug"], "Condition")
    datalog.track_function(lambda: trial["speed"], "Speed (m/s)")
    datalog.track_function(lambda: trial["grade"], "Grade (deg)")
    datalog.track_function(lambda: angle, "Ankle Angle Encoder (rad)")
    # These must advance at the same rate as "Time (s)". If they advance slower,
    # packets are queueing faster than the loop drains them and the data is stale.
    datalog.track_function(lambda: vso.sensors["foot_imu"].timestamp, "Foot IMU Time (s)")
    datalog.track_function(lambda: vso.sensors["shank_imu"].timestamp, "Shank IMU Time (s)")


def calibrate_imu(vso: VSO) -> tuple[float, float, float, float]:
    """Calibrate the IMUs by averaging pitch and roll over a number of cycles."""
    foot_imu = vso.sensors["foot_imu"]
    shank_imu = vso.sensors["shank_imu"]

    foot_pitch_offset_acc = []
    shank_pitch_offset_acc = []
    foot_roll_offset_acc = []
    shank_roll_offset_acc = []

    LOGGER.info(f"Calibrating IMUs over {CALIBRATION_CYCLES} cycles. Hold still...")
    # Paced at DT so the loop does not out-run the IMU stream. Unpaced, draining the
    # buffer every call leaves it empty and update() raises IndexError on the next one.
    while len(foot_pitch_offset_acc) < CALIBRATION_CYCLES:
        try:
            vso.update()
        except IndexError:
            time.sleep(DT)
            continue
        foot_pitch_offset_acc.append(foot_imu.pitch)
        shank_pitch_offset_acc.append(shank_imu.pitch)
        foot_roll_offset_acc.append(foot_imu.roll)
        shank_roll_offset_acc.append(shank_imu.roll)
        time.sleep(DT)

    foot_pitch_offset = np.mean(foot_pitch_offset_acc)
    shank_pitch_offset = np.mean(shank_pitch_offset_acc)
    foot_roll_offset = np.mean(foot_roll_offset_acc)
    shank_roll_offset = np.mean(shank_roll_offset_acc)

    LOGGER.info(
        f"Calibration done. foot_pitch={foot_pitch_offset:.4f} shank_pitch={shank_pitch_offset:.4f} "
        f"foot_roll={foot_roll_offset:.4f} shank_roll={shank_roll_offset:.4f} rad"
    )
    return foot_pitch_offset, shank_pitch_offset, foot_roll_offset, shank_roll_offset


def read_features(
    vso: VSO,
    foot_pitch_offset: float,
    shank_pitch_offset: float,
    foot_roll_offset: float,
    shank_roll_offset: float,
) -> np.ndarray:
    """Return the current sample in training feature order."""
    foot_imu = vso.sensors["foot_imu"]
    shank_imu = vso.sensors["shank_imu"]

    return np.array([
        np.rad2deg((shank_imu.roll - shank_roll_offset) - (foot_imu.roll - foot_roll_offset)),
        np.rad2deg(foot_imu.pitch - foot_pitch_offset),
        np.rad2deg(shank_imu.pitch - shank_pitch_offset),
        STIFFNESS_PERCENT,
        foot_imu.acc_y,  # Not divided by 9.81: the training data's "g" column holds the IMU's raw value.
    ])


def normalize_window(window: np.ndarray) -> np.ndarray:
    """Crop a (5, WINDOW_SIZE) window to the feature ranges, then scale each feature to [-1, 1]."""
    feature_min = FEATURE_MIN[:, np.newaxis]
    feature_max = FEATURE_MAX[:, np.newaxis]
    cropped = np.clip(window, feature_min, feature_max)
    return (2 * (cropped - feature_min) / (feature_max - feature_min) - 1).astype(np.float32)


def load_model(model_path: Path) -> ort.InferenceSession:
    """Load the ONNX model once, before the control loop starts."""
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1  # Leave the other CPU cores free for the 200 Hz loop.
    session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
    LOGGER.info(f"Loaded {MODEL} model from {model_path}")
    return session


def predict_activity(session: ort.InferenceSession, window: np.ndarray, prediction: dict) -> None:
    """Run one prediction and store it in `prediction`. Prints on a change of activity, and at least once a second."""
    model_input = normalize_window(window)[np.newaxis]  # (1, 5, WINDOW_SIZE)
    logits = session.run(None, {session.get_inputs()[0].name: model_input})[0][0]
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()

    best = int(np.argmax(probabilities))
    activity = best + 1  # 1-5, because 0 means no prediction yet
    changed = activity != prediction["activity"]
    prediction["activity"] = activity
    prediction["confidence"] = float(probabilities[best])

    now = time.perf_counter()
    if changed or now - prediction["last_print"] >= 1.0:
        prediction["last_print"] = now
        others = ", ".join(f"{ACTIVITY_LIST[i]}:{probabilities[i]:.3f}" for i in range(len(ACTIVITY_LIST)) if i != best)
        LOGGER.info(f"Predicted:{ACTIVITY_LIST[best]}, probability:{probabilities[best]:.3f}, others: {others}")
        print(f"Predicted:{ACTIVITY_LIST[best]}, probability:{probabilities[best]:.3f}, others: {others}")


def setup_logger(datalog: Logger, features: np.ndarray, prediction: dict, angle: float) -> None:
    """Register all CSV columns with the data logger. Call once, before the first datalog.update()."""
    start_time = time.time()
    ACTIVITY = "LEVEL"
    axes = [
        (lambda: time.time() - start_time, "Time (s)"),
        (lambda: features[3], "Stiffness (%)"),
        (lambda: features[0], "Ankle Angle IMU (deg)"),
        (lambda: features[1], "Foot Sagittal Angle (deg)"),
        (lambda: features[2], "Shank Sagittal Angle (deg)"),
        (lambda: features[4], "Accel Y Foot (m/s^2)"),
        # (lambda: prediction["activity"], "Activity Label"),
        (lambda: ACTIVITY, "Activity Label"),
    ]

    funcs, labels = zip(*axes)
    datalog.track_function(list(funcs), list(labels))


if __name__ == "__main__":
    datalog = Logger(log_path=LOG_PATH, file_name="session")

    LOGGER.info("Finished initializing data logger...")

    vso = VSO[MaxonActuator, SensorBase](
        tag="variableStiffessOrthosis",
        actuators={},
        sensors={
            "foot_imu": LordMicrostrainIMU(
                tag="foot_imu",
                port=r"/dev/ttyAMA0",
                baud_rate=921600,
                frequency=IMU_FREQUENCY,
                update_timeout=IMU_UPDATE_TIMEOUT,
                max_packets=IMU_MAX_PACKETS,
                return_packets=False,
                offline=False,
            ),
            "shank_imu": LordMicrostrainIMU(
                tag="shank_imu",
                port=r"/dev/ttyAMA2",
                baud_rate=921600,
                frequency=IMU_FREQUENCY,
                update_timeout=IMU_UPDATE_TIMEOUT,
                max_packets=IMU_MAX_PACKETS,
                return_packets=False,
                offline=False,
            ),
            "ankle_encoder": AS5048B(
                offline=OFFLINE,
                tag="joint_encoder_ankle",
                bus="/dev/i2c-1",
                A1_adr_pin=False,
                A2_adr_pin=True,  # -> address 0x42; verify against i2cdetect
                zero_position=0,
                enable_diagnostics=False,
            ),
        },
    )

    LOGGER.info("Finished setting up VSO...")

    session = load_model(MODEL_PATHS[MODEL]) if ML_TESTING else None
    if ML_TESTING:
        LOGGER.warning(
            "features[3] carries stiffness as a percentage, but the model was trained on Nm/rad "
            f"over {FEATURE_MIN[3]}-{FEATURE_MAX[3]}. Convert it before trusting predictions."
        )
    datalog.info("Starting VSO initialization sequence...")

    features = np.zeros(len(FEATURE_MIN))
    window = np.zeros((len(FEATURE_MIN), WINDOW_SIZE))
    prediction = {"activity": 0, "confidence": 0.0, "last_print": 0.0}
    samples_collected = 0

    angle = 0.0
    with vso, datalog:
        # _validate_frequency() overwrites .frequency if the request was not a valid
        # decimation, so this is the authoritative stream rate. Expect 500 for both.
        LOGGER.info(
            f"IMU stream rates: foot={vso.sensors['foot_imu'].frequency} Hz, "
            f"shank={vso.sensors['shank_imu'].frequency} Hz"
        )

        # LordMicrostrainIMU.update() indexes data_packets[-1] with no empty-list guard,
        # so reading before the streams have delivered a packet raises IndexError.
        LOGGER.info("Waiting for IMU streams to start...")
        for _ in range(100):
            try:
                vso.update()
                break
            except IndexError:
                time.sleep(0.02)
        else:
            raise RuntimeError("No IMU packets received. Check IMU wiring, port and baud rate.")

        ankle_sensor = vso.sensors.get("ankle_encoder")

        if ankle_sensor is not None:
            LOGGER.info("Capturing unloaded equilibrium angle. Waiting for ankle encoder warmup.")
            time.sleep(2)
            ankle_sensor.update()
            calib_offset = SIDE * np.rad2deg(ankle_sensor.position)
            LOGGER.info(f"Ankle encoder offset calibrated. calib_offset={calib_offset:.4f} deg")
        else:
            LOGGER.warning("No ankle encoder found. Angle will not be captured.")

        if PROMPT_BEFORE_CALIBRATION:
            input("\nHave the subject stand still, then press Enter to calibrate IMU offsets...")
        foot_pitch_offset, shank_pitch_offset, foot_roll_offset, shank_roll_offset = calibrate_imu(vso)
        # setup_logger(datalog, features, prediction, angle)
        # ---- trial loop: calibration above is reused for every trial below ----
        completed = 0
        while True:
            trial = prompt_trial_config()

            # read_features() and the tracked lambdas read these at module scope.
            STIFFNESS_PERCENT = trial["stiffness_percent"]
            ACTIVITY = trial["class_label"]

            datalog.reset()  # clears _header_written and the tracked variables
            datalog.set_file_name(trial["file_name"])
            register_trial_columns(datalog)

            loop = SoftRealtimeLoop(dt=DT)
            angle = 0.0
            loop_time = 0.0
            next_progress = 10.0
            dropped_cycles = 0

            LOGGER.info(f"Recording {trial['slug']} at {trial['stiffness_percent']}% stiffness. Start walking.")
            try:
                for loop_time in loop:
                    try:
                        vso.update()
                    except IndexError:
                        dropped_cycles += 1  # no packet buffered this cycle; skip the row
                        continue
                    features[:] = read_features(
                        vso, foot_pitch_offset, shank_pitch_offset, foot_roll_offset, shank_roll_offset
                    )
                    angle_raw = SIDE * np.rad2deg(vso.sensors["ankle_encoder"].position) - calib_offset
                    angle = ENCODER_ALPHA * angle_raw + (1 - ENCODER_ALPHA) * angle

                    datalog.update()

                    if TRIAL_DURATION_S and loop_time >= next_progress:
                        next_progress += 10.0
                        LOGGER.info(f"  {loop_time:.0f} / {TRIAL_DURATION_S:.0f} s")
                    if TRIAL_DURATION_S and loop_time >= TRIAL_DURATION_S:
                        LOGGER.info("Trial duration reached.")
                        break

                    # Oldest sample is dropped, newest goes in the last column.
                    # window[:, :-1] = window[:, 1:]
                    # window[:, -1] = features
                    # samples_collected += 1

                    # if ML_TESTING and samples_collected >= WINDOW_SIZE and samples_collected % PREDICT_EVERY == 0:
                    #     predict_activity(session, window, prediction)
            finally:
                datalog.flush_buffer()
                if dropped_cycles:
                    LOGGER.warning(f"{dropped_cycles} cycles had no IMU packet and were not logged.")
                LOGGER.info(f"Saved {LOG_PATH}/{trial['file_name']}.csv")
                loop.print_report()

            completed += 1
            try:
                answer = input(f"\n{completed} trial(s) done. Next trial? [Enter = yes, q = finish]: ")
            except (EOFError, KeyboardInterrupt):
                break
            if answer.strip().lower() in {"q", "n", "no", "quit", "exit"}:
                break

        LOGGER.info(f"Session finished after {completed} trial(s).")

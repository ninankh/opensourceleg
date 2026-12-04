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
# The IMU streams from the estimation-filter class, whose base rate is 500 Hz on the GX5.
# 200 is not an integer divisor of 500, so asking for 200 silently gets decimated to 250.
# Stream at 500 Hz instead and keep only the newest packet each loop, so the effective
# sampling rate is set by the loop (200 Hz) with <2 ms of staleness.
IMU_FREQUENCY = 500
IMU_UPDATE_TIMEOUT = 2  # ms; only reached when the packet buffer is dry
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
STIFFNESS_NM_PER_RAD = 0.0  # TODO: set to the orthosis's real stiffness. 0 is outside the trained range.
ACTIVITY = "LEVEL_0STIFF_08ms"
ACTIVITY_LIST = ["FLAT", "INCLINE", "DECLINE", "STAIR ASCENT", "STAIR DESCENT"]

# Training feature order: ankle (deg), foot sagittal (deg), shank sagittal (deg), stiffness (Nm/rad), foot accel Y.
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


def calibrate_imu(vso: VSO) -> tuple[float, float, float, float]:
    """Calibrate the IMUs by averaging pitch and roll over a number of cycles."""
    foot_imu = vso.sensors["foot_imu"]
    shank_imu = vso.sensors["shank_imu"]

    foot_pitch_offset_acc = []
    shank_pitch_offset_acc = []
    foot_roll_offset_acc = []
    shank_roll_offset_acc = []

    LOGGER.info(f"Calibrating IMUs over {CALIBRATION_CYCLES} cycles. Hold still...")
    for _ in range(CALIBRATION_CYCLES):
        vso.update()
        foot_pitch_offset_acc.append(foot_imu.pitch)
        shank_pitch_offset_acc.append(shank_imu.pitch)
        foot_roll_offset_acc.append(foot_imu.roll)
        shank_roll_offset_acc.append(shank_imu.roll)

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
        STIFFNESS_NM_PER_RAD,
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


def setup_logger(datalog: Logger, features: np.ndarray, prediction: dict, angle: float) -> None:
    """Register all CSV columns with the data logger. Call once, before the first datalog.update()."""
    start_time = time.time()
    ACTIVITY = "LEVEL"
    axes = [
        (lambda: time.time() - start_time, "Time (s)"),
        (lambda: features[3], "Stiffness (Nm/rad)"),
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
    datalog = Logger(
        log_path="./logs",
        file_name="ML_logger_0_stiffness_LEVEL_08ms.csv",
    )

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
                A2_adr_pin=False,
                zero_position=0,
                enable_diagnostics=False,
            ),
        },
    )

    LOGGER.info("Finished setting up VSO...")

    session = load_model(MODEL_PATHS[MODEL]) if ML_TESTING else None
    if not FEATURE_MIN[3] <= STIFFNESS_NM_PER_RAD <= FEATURE_MAX[3]:
        LOGGER.warning(
            f"STIFFNESS_NM_PER_RAD={STIFFNESS_NM_PER_RAD} is outside the trained range; predictions will be unreliable."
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

        LOGGER.info("calibrating imu offset, press enter to continue...")
        # input()
        foot_pitch_offset, shank_pitch_offset, foot_roll_offset, shank_roll_offset = calibrate_imu(vso)
        # setup_logger(datalog, features, prediction, angle)
        LOGGER.info(f"Collecting {WINDOW_SIZE} samples before the first prediction...")
        loop = SoftRealtimeLoop(dt=DT)
        angle = 0.0
        t = 0
        datalog.track_function(lambda: t, "Time (s)")
        datalog.track_function(lambda: features[3], "Stiffness (Nm/rad)")
        datalog.track_function(lambda: features[0], "Ankle Angle IMU (deg)")
        datalog.track_function(lambda: features[1], "Foot Sagittal Angle (deg)")
        datalog.track_function(lambda: features[2], "Shank Sagittal Angle (deg)")
        datalog.track_function(lambda: features[4], "Accel Y Foot (m/s^2)")
        # (lambda: prediction["activity"], "Activity Label"),
        datalog.track_function(lambda: ACTIVITY, "Activity Label")
        datalog.track_function(lambda: angle, "Ankle Angle Encoder (rad)")
        # These must advance at the same rate as "Time (s)". If they advance slower,
        # packets are queueing faster than the loop drains them and the data is stale.
        datalog.track_function(lambda: vso.sensors["foot_imu"].timestamp, "Foot IMU Time (s)")
        datalog.track_function(lambda: vso.sensors["shank_imu"].timestamp, "Shank IMU Time (s)")
        try:
            for _t in loop:
                vso.update()
                features[:] = read_features(
                    vso, foot_pitch_offset, shank_pitch_offset, foot_roll_offset, shank_roll_offset
                )
                angle_raw = SIDE * np.rad2deg(vso.sensors["ankle_encoder"].position) - calib_offset
                angle = ENCODER_ALPHA * angle_raw + (1 - ENCODER_ALPHA) * angle
                # print(angle)

                datalog.update()

                # # Oldest sample is dropped, newest goes in the last column.
                # window[:, :-1] = window[:, 1:]
                # window[:, -1] = features
                # samples_collected += 1

                # if ML_TESTING and samples_collected >= WINDOW_SIZE and samples_collected % PREDICT_EVERY == 0:
                #     predict_activity(session, window, prediction)
        finally:
            print("exiting")
            loop.print_report()

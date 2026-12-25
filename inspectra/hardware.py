"""Connects the real cameras, lights, CNC, power supply and thermal camera."""
import time
import cv2
from .cnc import Grbl
from .device import device_of
from .filters import merge_lights


class RealHardware:
    simulated = False
    faults = {}                        # only the simulator can pretend faults

    def __init__(self, cfg):
        self.cfg = cfg
        self.cnc = Grbl.open(cfg)
        self.over = _camera(cfg["overview"]["source"], cfg["overview"]["size_px"])
        self.close_cam = _camera(cfg["closeup"]["source"], cfg["closeup"]["size_px"])
        self.lights = _Lights(cfg["lights"], device_of(cfg))
        self.supply = self.mlx = None

    def overview(self):
        self.lights.set(self.cfg["lights"]["low_angle"], self.cfg["lights"]["high_angle"])
        return self.over()

    def closeup(self):
        l = self.cfg["lights"]
        self.lights.set(l["low_angle"], 0); low = self.close_cam()
        self.lights.set(0, l["high_angle"]); high = self.close_cam()
        return merge_lights(low, high)

    def power(self, on, voltage=None, limit=None):
        """SCPI bench supply with USB. Off is always safe to call."""
        if self.supply is None:
            if not on: return
            port = self.cfg["thermal"].get("supply_port")
            if not port:
                raise RuntimeError("Set thermal.supply_port to the address of a programmable power supply")
            import serial
            self.supply = serial.Serial(port, 9600, timeout=1)
        if on:
            self._scpi(f"VOLT {voltage:.3f}"); self._scpi(f"CURR {limit:.3f}")
        self._scpi("OUTP ON" if on else "OUTP OFF")

    def _scpi(self, text):
        self.supply.write((text + "\n").encode()); time.sleep(.05)

    def current(self):
        self._scpi("MEAS:CURR?")
        return float(self.supply.readline().decode().strip())

    def thermal(self):
        import numpy as np
        if self.mlx is None:
            import board, busio, adafruit_mlx90640
            self.mlx = adafruit_mlx90640.MLX90640(busio.I2C(board.SCL, board.SDA, frequency=800000))
            self.mlx.refresh_rate = adafruit_mlx90640.RefreshRate.REFRESH_4_HZ
        frame = [0.0] * 768
        self.mlx.getFrame(frame)
        return np.array(frame, np.float32).reshape(24, 32)

    def wait(self, s): time.sleep(s)

    def close(self):
        try:
            self.power(False)
        finally:
            self.lights.set(0, 0); self.cnc.close()


def _camera(source, size):
    if str(source).startswith("picamera:"):
        from picamera2 import Picamera2
        cam = Picamera2(int(str(source).split(":")[1]))
        cam.configure(cam.create_still_configuration({"size": tuple(size), "format": "RGB888"}))   # BGR order in memory
        cam.start(); time.sleep(1)
        if "AfMode" in cam.camera_controls:
            cam.autofocus_cycle()
        return cam.capture_array
    if str(source).startswith("csi:"):
        cap = cv2.VideoCapture(jetson_pipeline(int(str(source).split(":")[1]), size), cv2.CAP_GSTREAMER)
    else:
        cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0]); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    if not cap.isOpened():
        raise RuntimeError(f"Camera {source} does not open")

    def grab():
        for _ in range(4): cap.grab()              # drop old pictures waiting in the buffer
        ok, img = cap.read()
        if not ok: raise RuntimeError(f"Camera {source} gave no picture")
        return img if (img.shape[1], img.shape[0]) == tuple(size) else cv2.resize(img, tuple(size))
    return grab


def jetson_pipeline(sensor, size):
    """The Jetson's camera connector is read through NVIDIA's GStreamer source."""
    return (f"nvarguscamerasrc sensor-id={sensor} ! video/x-raw(memory:NVMM),format=NV12 ! nvvidconv ! "
            f"video/x-raw,width={size[0]},height={size[1]},format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1")


class _Lights:
    """LED brightness by PWM, on a Raspberry Pi (gpiozero) or a Jetson (Jetson.GPIO)."""
    def __init__(self, cfg, device):
        pins = cfg["low_angle_pin"], cfg["high_angle_pin"]
        if device == "jetson":
            import Jetson.GPIO as GPIO
            GPIO.setmode(GPIO.BCM)
            out = []
            for p in cfg.get("jetson_pins") or pins:
                GPIO.setup(p, GPIO.OUT, initial=GPIO.LOW)
                pwm = GPIO.PWM(p, 1000); pwm.start(0); out.append(pwm)
            self._write = lambda values: [pwm.ChangeDutyCycle(100 * v) for pwm, v in zip(out, values)]
        else:
            from gpiozero import PWMLED
            leds = [PWMLED(p) for p in pins]

            def write(values):
                for led, v in zip(leds, values): led.value = v
            self._write = write

    def set(self, low, high):
        self._write((low, high))
        time.sleep(.12)

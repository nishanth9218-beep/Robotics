"""Serial link to the motion ESP32. Frames: $C,v,w,en*XX (command) / $D,dL,dR*XX (bring-up duty) / $T,... (telemetry)."""
import threading, time
from collections import namedtuple
try:
    import serial
except ImportError:          # allows offline tests
    serial = None
import config as C

Tele = namedtuple("Tele", "ms odo v phi phidot yaw encl encr ok fault rx")

def xor(s):
    c = 0
    for b in s.encode():
        c ^= b
    return c

def frame(body):
    return f"${body}*{xor(body):02X}\n"

def parse(line):
    line = line.strip()
    if not line.startswith("$") or "*" not in line:
        return None
    body, _, cs = line[1:].rpartition("*")
    try:
        if xor(body) != int(cs, 16):
            return None
        f = body.split(",")
        if f[0] != "T" or len(f) != 11:
            return None
        return Tele(int(f[1]), float(f[2]), float(f[3]), float(f[4]), float(f[5]), float(f[6]),
                    int(f[7]), int(f[8]), int(f[9]), int(f[10]), time.monotonic())
    except ValueError:
        return None

class MotionLink:
    def __init__(self, port=C.SERIAL_PORT, baud=C.SERIAL_BAUD):
        self.port, self.baud = port, baud
        self._lock = threading.Lock()
        self._tele = None
        self._cmd = ("C", 0.0, 0.0, 0)
        self._run = False

    def start(self):
        self.ser = serial.Serial(self.port, self.baud, timeout=0.05)
        self.ser.dtr = False; self.ser.rts = False     # avoid resetting the ESP32
        time.sleep(2.0)                                # let it boot and calibrate the IMU
        self._run = True
        threading.Thread(target=self._reader, daemon=True).start()
        threading.Thread(target=self._writer, daemon=True).start()

    def _reader(self):
        while self._run:
            try:
                t = parse(self.ser.readline().decode(errors="ignore"))
            except Exception:
                continue
            if t:
                with self._lock:
                    self._tele = t

    def _writer(self):
        period = 1.0 / C.CMD_HZ
        while self._run:
            with self._lock:
                kind, a, b, en = self._cmd
            body = f"C,{a:.3f},{b:.3f},{en}" if kind == "C" else f"D,{a:.3f},{b:.3f}"
            try:
                self.ser.write(frame(body).encode())
            except Exception:
                pass
            time.sleep(period)

    def set(self, v, w, en=1):                         # closed-loop speed / yaw-rate command
        with self._lock:
            self._cmd = ("C", float(v), float(w), int(en))

    def duty(self, left, right):                       # open-loop bring-up only (firmware clamps to 0.35)
        with self._lock:
            self._cmd = ("D", float(left), float(right), 1)

    def latest(self):
        with self._lock:
            return self._tele

    def age(self):
        t = self.latest()
        return 1e9 if t is None else time.monotonic() - t.rx

    def stop(self):
        self.set(0, 0, 0)
        time.sleep(0.2)
        self._run = False
        try:
            self.ser.close()
        except Exception:
            pass

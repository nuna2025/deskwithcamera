"""Camera access + live ON/OFF status.

A background thread keeps reading frames, and is_on is derived from whether
a frame arrived recently. Without OpenCV or without a camera it simply
stays OFF.
"""
import sys
import threading
import time

from core import config

try:
    import cv2
except ImportError:          # the program must also run without a camera
    cv2 = None


MIN_LOCK_MEAN = 25      # a picture darker than this is not a normal one: do not freeze it


class Camera:
    def __init__(self, index=None):
        self.index = config.CAMERA_INDEX if index is None else index
        self._cap = None
        self._thread = None
        self._running = False
        self._lock = threading.Lock()
        self._frame = None
        self._last_ok = 0.0
        self.dip_t = -1e9                   # time of the last sudden dark / bright moment of the whole picture

    @property
    def is_on(self):
        return self._running and (time.time() - self._last_ok) < config.CAMERA_STALE_SECONDS

    @property
    def running(self):
        return self._running

    def dipping(self, seconds=3.0):
        """True shortly after the whole camera picture was suddenly much darker / brighter than just before (projector flicker, camera hunting)."""
        return time.time() - self.dip_t < seconds

    def latest(self):
        """Most recent frame (BGR numpy array) or None."""
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def start(self):
        if self._running:
            return
        if cv2 is None:
            print("[camera] OpenCV is missing: pip install opencv-contrib-python")
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        self._thread = None
        self._frame = None

    def toggle(self):
        self.stop() if self._running else self.start()

    @staticmethod
    def _backends():
        """Which OpenCV backends to try (Windows virtual webcams often need DSHOW or MSMF)."""
        if sys.platform != "win32":
            return [cv2.CAP_ANY]
        table = {"dshow": [cv2.CAP_DSHOW], "msmf": [cv2.CAP_MSMF],
                 "auto": [cv2.CAP_DSHOW, cv2.CAP_MSMF]}
        return table.get(str(config.CAMERA_BACKEND).lower(), table["auto"])

    @staticmethod
    def _apply_fixed(cap):
        """Manual exposure (and gain / white balance if given in config.py). DirectShow: AUTO_EXPOSURE 0.25 = manual."""
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cap.set(cv2.CAP_PROP_EXPOSURE, float(config.CAMERA_EXPOSURE))
        gain = getattr(config, "CAMERA_GAIN", None)
        if gain is not None:
            cap.set(cv2.CAP_PROP_GAIN, float(gain))
        wb = getattr(config, "CAMERA_WB", None)
        if wb is not None:
            cap.set(cv2.CAP_PROP_AUTO_WB, 0)
            cap.set(cv2.CAP_PROP_WB_TEMPERATURE, float(wb))

    def _open(self):
        for backend in self._backends():
            cap = cv2.VideoCapture(self.index, backend)
            if cap.isOpened():
                w, h = config.CAMERA_RESOLUTION
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                if getattr(config, "CAMERA_LOCK_EXPOSURE", False):
                    if getattr(config, "CAMERA_EXPOSURE", None) is not None:
                        self._apply_fixed(cap)                    # fixed values from config.py: right from the first picture, the same in every run
                    else:
                        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)  # start from automatic: another program (or an earlier run) may have left it manual and dark
                        cap.set(cv2.CAP_PROP_AUTO_WB, 1)
                return cap
            cap.release()
        return None

    @staticmethod
    def _mean(frame):
        return float(frame[::8, ::8].mean()) if frame is not None else 0.0

    def _settings(self):
        cap = self._cap
        g = lambda prop: round(float(cap.get(prop)), 2)
        return (f"auto exposure {g(cv2.CAP_PROP_AUTO_EXPOSURE)}, exposure {g(cv2.CAP_PROP_EXPOSURE)}, gain {g(cv2.CAP_PROP_GAIN)}, "
                f"brightness {g(cv2.CAP_PROP_BRIGHTNESS)}, white balance {g(cv2.CAP_PROP_WB_TEMPERATURE)}")

    def _save_dip(self, frame):
        """Keeps the camera picture of a sudden dark moment (at most 6 per run): it shows whether the camera got darker or the projected picture did."""
        self._dips = getattr(self, "_dips", 0) + 1
        if self._dips > 6:
            return ""
        try:
            from pathlib import Path
            folder = Path("data") / "debug"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"camera_dark_moment_{self._dips}.png"
            cv2.imwrite(str(path), frame)
            return path.as_posix()
        except Exception:
            return ""

    def _lock_exposure(self, ref_mean):
        """Switch the camera's auto exposure / white balance off and keep the values it had found. If the picture then looks very different
        (the camera did not take the values over), the automatic mode is given back: better a hunting camera than a wrong one."""
        cap = self._cap
        try:
            auto0, exp0 = cap.get(cv2.CAP_PROP_AUTO_EXPOSURE), cap.get(cv2.CAP_PROP_EXPOSURE)
            wb0 = cap.get(cv2.CAP_PROP_WB_TEMPERATURE)
            value = config.CAMERA_EXPOSURE if config.CAMERA_EXPOSURE is not None else exp0
            print(f"[camera] before the lock: auto exposure {auto0}, exposure {exp0}, white balance {wb0}; picture mean {ref_mean:.0f}")
            if config.CAMERA_EXPOSURE is not None:
                self._apply_fixed(cap)                          # values from config.py
            else:
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)       # DirectShow: 0.25 = manual (0.75 = automatic)
                cap.set(cv2.CAP_PROP_EXPOSURE, value)
                cap.set(cv2.CAP_PROP_AUTO_WB, 0)
                if wb0 and wb0 > 0:
                    cap.set(cv2.CAP_PROP_WB_TEMPERATURE, wb0)
                gain0 = cap.get(cv2.CAP_PROP_GAIN)
                if gain0 is not None and gain0 >= 0:
                    cap.set(cv2.CAP_PROP_GAIN, gain0)           # an automatic gain would also make the picture hunt
            cap.set(cv2.CAP_PROP_BACKLIGHT, 0)                  # backlight compensation brightens/darkens by itself (ignored if not available)
            self._lock_info = (auto0, exp0, wb0)
            print(f"[camera] after the lock the camera reports: {self._settings()}")
            return True
        except Exception as exc:
            print(f"[camera] exposure could not be locked: {exc}")
            return False

    def _unlock_exposure(self):
        try:
            self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
            self._cap.set(cv2.CAP_PROP_AUTO_WB, 1)
        except Exception:
            pass

    def _loop(self):
        t_open, state, ref_mean, t_lock = None, "wait", 0.0, 0.0
        watching, off_normal, n_frames = False, False, 0
        ring, rel_open, rel_t0 = [], False, 0.0
        while self._running:
            if self._cap is None:
                self._cap = self._open()
                if self._cap is None:
                    time.sleep(0.5)          # look for the camera again
                    continue
                t_open, state = None, ("wait" if getattr(config, "CAMERA_LOCK_EXPOSURE", False) else "off")
                if state == "wait":
                    print(f"[camera] opened: exposure and white balance are locked in {config.CAMERA_LOCK_DELAY:.1f} s")
                else:
                    print(f"[camera] opened: exposure lock is OFF (CAMERA_LOCK_EXPOSURE is False or missing in {getattr(config, '__file__', 'config.py')})")
            ok, frame = self._cap.read()
            if ok:
                with self._lock:
                    self._frame = frame
                self._last_ok = time.time()
                if state != "off":
                    now = time.time()
                    if t_open is None:
                        t_open = now
                    if state == "wait" and now - t_open >= config.CAMERA_LOCK_DELAY:
                        ref_mean = self._mean(frame)
                        if ref_mean < MIN_LOCK_MEAN:
                            print(f"[camera] not locked: the picture is very dark (mean {ref_mean:.0f}, needs {MIN_LOCK_MEAN}). "
                                  "The camera stays automatic. Close other camera programs (Logitech software, Zoom ...) and start again.")
                            state = "off"
                        else:
                            state = "locked" if self._lock_exposure(ref_mean) else "off"
                        t_lock = now
                    elif state == "locked" and now - t_lock >= 1.2:
                        m = self._mean(frame)                    # did the picture stay about the same?
                        ratio = m / max(ref_mean, 1.0)
                        if 0.6 <= ratio <= 1.7:
                            print(f"[camera] exposure and white balance locked (picture mean {ref_mean:.0f} -> {m:.0f})")
                            watching, off_normal = True, False
                        else:
                            print(f"[camera] the picture changed too much by the lock (mean {ref_mean:.0f} -> {m:.0f}): automatic exposure is back on. "
                                  "Set CAMERA_EXPOSURE in core/config.py to a fixed number or CAMERA_LOCK_EXPOSURE = False.")
                            self._unlock_exposure()
                        state = "off"
                if watching:
                    n_frames += 1
                    if n_frames % 4 == 0:                        # look at the camera settings whenever the whole picture gets much darker/brighter
                        m_now = self._mean(frame)
                        ratio = m_now / max(ref_mean, 1.0)
                        t_now = time.time()
                        if len(ring) >= 8:                       # sudden change against the last 5 seconds (works on every screen, the lock picture is not needed)
                            med = sorted(v for _, v in ring)[len(ring) // 2]
                            rel = m_now / max(med, 1.0)
                            if rel < 0.72 or rel > 1.4:
                                self.dip_t = t_now
                                if not rel_open:
                                    rel_open, rel_t0 = True, t_now
                                    trace = " ".join(f"{v / max(med, 1.0):.2f}" for _, v in ring[-12:])
                                    print(f"[camera] sudden change of the whole picture: {rel:.2f} x the last seconds (last pictures: {trace})")
                            elif rel_open and 0.85 <= rel <= 1.2:
                                rel_open = False
                                print(f"[camera] the picture is steady again after {t_now - rel_t0:.1f} s")
                        ring.append((t_now, m_now))
                        while ring and t_now - ring[0][0] > 5.0:
                            ring.pop(0)
                        if not off_normal and not (0.55 <= ratio <= 1.8):
                            off_normal = True
                            saved = self._save_dip(frame)
                            print(f"[camera] the whole picture is {ratio:.2f} x as bright as at the lock - camera now: {self._settings()}"
                                  + (f" | saved {saved}" if saved else ""))
                        elif off_normal and 0.7 <= ratio <= 1.5:
                            off_normal = False
                            print(f"[camera] the whole picture is normal again ({ratio:.2f} x) - camera now: {self._settings()}")
            else:
                watching = False
                self._cap.release()
                self._cap = None
                time.sleep(0.2)
        if self._cap is not None:
            self._unlock_exposure()                              # other programs (Logitech software, video calls) get a normal camera again
            self._cap.release()
            self._cap = None

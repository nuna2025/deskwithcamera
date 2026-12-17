"""App: opening the display (projection mode), main loop, module switching, camera status."""
import os
import subprocess
import sys
import time

# Must be set before pygame starts: by default SDL minimizes a fullscreen window as soon as another
# window gets the focus (e.g. when you click into VS Code), and the desktop shows through.
os.environ.setdefault("SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS", "0")

import pygame

from core import config
from core import theme as themes
from core.board import Board, compute_layout
from core.buttons import ButtonPanel, ButtonSpec
from core.calibration import Calibration
from core.camera_check import CameraWatch
from core.camera import Camera
from core.sound import play_startup

try:
    from core import vision
except ImportError:                       # OpenCV missing: no hand detection, the mouse still works
    vision = None

PRE_WAIT_MAX = 10.0                                 # seconds at most that the first camera picture may take at program start
PRE_CHECK_MAX = 4.0                                 # seconds at most that the check before a module starts may take
AFTER_CAL_PATIENCE = 60.0   # seconds the picture of the empty buttons may take after an automatic calibration (normally BUTTON_CAPTURE_MAX)
PRE_CHECK_FAR = 0.08         # before a module starts: a frame side this far off (fraction of the screen) = the camera was moved, even if only one side is off
CALIBRATE_AT_START = True    # the program always calibrates once when it starts at Home (False: only if the camera check says it was moved)
AUTO_COOLDOWN = 10.0        # seconds between two automatic calibrations at Home (a person needs time to fix the camera; no loop)
BUSY_WATCH_MAX = 6.0      # the camera check pauses while a hand is on a button, but at most this long
CAMERA_LOST_TEXT = "Camera cannot see the screen: check it"
CAMERA_MOVED_TEXT = "Camera moved too far: restart this module"
CHECKING_TEXT = "Checking the camera ..."
CAM_OFF_TEXT = "Cam OFF: the camera is not working, so nothing can be recognized yet"

WIN_MODES = {"extend": "/extend", "external": "/external",
             "clone": "/clone", "internal": "/internal"}


def apply_windows_mode(mode):
    """Same effect as Win+P (Windows only)."""
    if sys.platform != "win32" or mode not in WIN_MODES:
        return
    subprocess.run(["DisplaySwitch.exe", WIN_MODES[mode]], check=False)
    time.sleep(2.5)                       # wait a moment until the screens have switched


def keep_on_top():
    """Windows: keep the projection window above all other windows, even when it has no focus."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_int, wintypes.UINT]
        user32.SetWindowPos.restype = wintypes.BOOL
        hwnd = pygame.display.get_wm_info()["window"]
        HWND_TOPMOST, SWP_NOSIZE, SWP_NOMOVE, SWP_NOACTIVATE = -1, 0x0001, 0x0002, 0x0010
        user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE)
    except Exception as e:                      # never crash the demo because of this
        print(f"[display] could not keep window on top: {e}")


class App:
    def __init__(self, modules, profile=None, project_title="", start_index=0, home_index=None):
        self.modules = modules
        self.index = start_index
        self.home_index = home_index          # index of the Home module (None = no Home, no HOME button)
        self.project_title = project_title
        self.panel = ButtonPanel()            # hand-on-button buttons of the module on screen
        self.running = False
        self.profile_name = profile or config.DISPLAY_PROFILE
        self.profile = config.PROFILES[self.profile_name]
        self.board = Board()
        self.camera = Camera()
        self.calib = Calibration.load()      # shared by all modules: app.calib
        self.screen = None
        self.watch = CameraWatch()           # notices when the camera was moved since the calibration
        self._watch_base = None              # the frame lines as seen with the module's own screen (first look after the start): the notice follows changes from there
        self.camera_moved = False            # the camera moved so far that the modules cannot work: a notice at the top asks for a new calibration
        self._return_index = None            # module to go back to after an automatic re-calibration (only done right when a module starts)
        self._return_t = 0.0
        self._no_auto = False                # no second automatic re-calibration for this module (never loop)
        self._force_cal = False              # set at program start: the check before Home is replaced by a calibration
        self._last_auto_cal = -1e9           # time of the last automatic calibration
        self._after_cal = False              # the module starts again right after an automatic calibration: its button picture gets more time
        self._busy_t = 0.0                   # seconds a button has been 'busy' (hand on it / waiting for it to leave) without a break
        self._pre = False                    # the camera is checked before a module starts (the module is not running yet)
        self._pre_t = 0.0                    # seconds of looking (only counted while the camera delivers pictures)
        self._pre_wait = 0.0                 # seconds waiting for the first camera picture
        self._booted = False                 # the first module has been started (at program start the camera is still opening)

    @property
    def module(self):
        return self.modules[self.index]

    # --- Actions for buttons ---------------------------------------------------
    def go_home(self):
        if self.home_index is not None:
            self.switch(self.home_index)

    def quit(self):
        self.running = False

    def _enter(self):
        """Start the current module. Before that (every module, also at program start) the camera is checked once - see _pre_check."""
        cal = self._calibration_index()
        waits = self.camera.is_on or not self._booted        # (right at program start the camera is only just opening: wait for it)
        forced = (not self._booted and CALIBRATE_AT_START and self.home_index is not None and self.index == self.home_index)
        self._booted = True
        if (cal is not None and self.index != cal and config.CAMERA_ENABLED and waits
                and self.calib.ok and (self.watch.enabled or forced)):
            self._force_cal = forced                         # (program start at Home: always calibrate first, whatever the check would say)
            self._pre, self._pre_t, self._pre_wait = True, 0.0, 0.0
            self.panel.navy_reset_sampling()
            self.watch.reset()
            self.panel.set_buttons([])
            return
        self._start_module()

    def _start_module(self):
        """The module starts now (buttons, on_enter). From here on nothing is calibrated by itself any more."""
        self._pre = False
        self._watch_base = None
        self.panel.navy_finish()                              # (the table was empty and navy while the camera was checked: measure the navy)
        self.watch.reset()
        self.panel.capture_patience = AFTER_CAL_PATIENCE if self._after_cal else 0.0        # (after a calibration the person is still near the camera: wait longer, never the 'old way')
        self._after_cal = False
        if self.module.show_buttons and self.module.capture_buttons(self) is not None:
            self.panel.request_capture()                      # every module that lists its buttons: one quick picture of them on the empty table
        self.module.on_enter(self)
        self.refresh_buttons()

    def _pre_check(self, dt):
        """Before a module starts: is the camera where the calibration says? Not clearly moved -> the module starts at once.
        Moved so far that the module could not work -> calibrate again by itself, then come back (once). The camera does not see the
        projector screen at all -> the module starts and the notice shows (a calibration is impossible then)."""
        frame = self.camera.latest()
        if frame is None:
            self._pre_wait += dt
            if self._pre_wait > PRE_WAIT_MAX:
                print("[camera] no camera picture yet: the module starts without the check")
                self._start_module()
            return
        if self._force_cal:
            self._force_cal = False
            print("[calibration] program start: calibrating again before Home (CALIBRATE_AT_START)")
            self._calibrate_first("Calibrating at the start - keep the table clear")
            return
        self._pre_t += dt
        lay = compute_layout(*self.screen.get_size())
        res = self.watch.update(dt, frame, self.calib.H, lay.inner.size, self.calib.frame_ref)
        sides = len(self.watch.last or {})
        if res == "moved":
            self._calibrate_first("The camera was moved: calibrating again - keep the table clear")
        elif self.watch.verdict == "ok":
            self._report_check("ok")
            self._start_module()
        elif self.watch.lost or self._pre_t > PRE_CHECK_MAX:
            worst = max([max(abs(e), abs(t)) for e, t in (self.watch.last or {}).values()] or [0.0])
            if sides >= 3 and worst > PRE_CHECK_FAR:          # (one side is FAR off (e.g. 24 %): the camera was moved, only the other sides happen to look fine)
                self._report_check("a side of the frame is far from where it should be")
                self._calibrate_first("The camera was moved: calibrating again - keep the table clear")
            elif sides >= 3:                                  # (three sides of the frame found, none clearly off: nothing to do)
                self._report_check("no clear result")
                self._start_module()
            else:                                             # the frame is not (fully) where the old calibration looks: a new calibration
                self._report_check("the frame is not in the picture where it should be")  # decides - it also says if the camera cannot see the whole screen
                self._calibrate_first("The camera does not see the whole projector screen: it has to see the whole frame")

    def _report_check(self, what):
        rel = self.watch.last or {}
        worst = max([max(abs(e), abs(t)) for e, t in rel.values()] or [0.0]) * 100
        print(f"[camera] check before '{self.module.title}': {what} (largest deviation {worst:.1f} %, sides found {len(rel)}/4, "
              f"calibrates again above {self.watch.tol * 100:.0f} %)")

    def _calibrate_first(self, reason):
        """The camera is not where the calibration says: calibrate again before the module starts, then come back (once)."""
        if self._no_auto:                                     # it was done a moment ago and the check still fails: the module starts, the notice says why
            self.camera_moved = True
            self._start_module()
            return
        cal = self._calibration_index()
        self._last_auto_cal = time.monotonic()
        self._return_index, self._return_t = self.index, 0.0
        self.calib.clear()                                    # (in memory only: the file is replaced when it succeeds)
        self.switch(cal)                                      # (the module was never started: switch() does not "exit" it)
        self.modules[cal].reason = reason

    def refresh_buttons(self):
        """(Re)build the buttons of the current module - a module calls this when its buttons change (e.g. a new step)."""
        mod = self.module
        specs = []
        if mod.show_buttons:
            if self.home_index is not None and self.index != self.home_index and mod.show_home:
                specs.append(ButtonSpec("home", "HOME", lambda app: app.go_home(), "left"))
            specs += list(mod.buttons(self))
        cap = None
        if mod.show_buttons and self.panel.capture_wanted:
            extra = mod.capture_buttons(self)
            if extra is not None:
                cap = [sp for sp in specs if sp.name == "home"] + list(extra)
                if not cap:
                    cap = None
        self.panel.set_buttons(specs, cap)

    # --- Drawing (also used by tests) ----------------------------------------
    def render(self, surface):
        mod = self.module
        themes.apply(mod.theme or themes.DARK)
        if self._pre:                                                    # camera check before the module starts: only the frame and the title
            self.board.draw(surface, mod.area or self.project_title, mod.screen_title(self), CHECKING_TEXT, "info")
            return
        msg = self.panel.message() if mod.show_buttons else None
        hint, mode = msg if msg else mod.hint(self)
        if config.CAMERA_ENABLED and not self.camera.is_on:          # replaces the old "Cam: OFF" at the top left
            hint, mode = CAM_OFF_TEXT, "blink"
        if mod.title != "Calibration" and self.calib.ok and config.CAMERA_ENABLED and self.camera.is_on:
            if getattr(self.watch, "lost", False):                                          # the camera cannot see the screen: not even a calibration is possible
                hint, mode = CAMERA_LOST_TEXT, "blink"
            elif self.camera_moved and mod.watch_camera(self):
                if getattr(mod, "auto_recalibrate", False) and len(self.watch.last or {}) < 4:
                    hint, mode = CAMERA_LOST_TEXT, "blink"                                  # (Home: the whole screen is no longer in the picture: it cannot calibrate by itself)
                else:
                    hint, mode = (getattr(mod, "camera_moved_text", None) or CAMERA_MOVED_TEXT), "blink"
        content = self.board.draw(surface, mod.area or self.project_title, mod.screen_title(self), hint, mode)
        mod.draw(content, self)
        if mod.show_buttons:
            self.panel.draw(content, self)

    def _board_gray(self):
        """Small gray top-down view of the content area for the button detection (None if not possible)."""
        if vision is None or not self.calib.ok or not self.camera.is_on:
            return None
        frame = self.camera.latest()
        if frame is None:
            return None
        bgr, gray = vision.board_bgr_gray(frame, self.calib.H)
        self.panel.last_bgr = bgr                          # (colour: only for the statistics of the button presses)
        return gray

    def update_buttons(self, dt):
        mod = self.module
        if not mod.show_buttons:
            return
        lay = compute_layout(*self.screen.get_size())
        mouse = None
        if pygame.mouse.get_focused():
            mx, my = pygame.mouse.get_pos()
            if lay.inner.collidepoint(mx, my):
                mouse = (mx - lay.inner.x, my - lay.inner.y)
        self.panel.update(dt, self, lay.inner.size, self._board_gray(), mouse)

    # --- Opening the display -------------------------------------------------
    def open_display(self):
        if sys.platform == "win32":
            import ctypes                  # get the true resolution (ignore display scaling)
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass
        if config.AUTO_WINDOWS_MODE:
            apply_windows_mode(self.profile["win_mode"])
        pygame.init()
        monitor = self.profile["monitor"]
        if self.profile["fullscreen"]:
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN, display=monitor)
        else:
            self.screen = pygame.display.set_mode(config.WINDOW_SIZE, pygame.RESIZABLE,
                                                  display=monitor)
        if self.profile["fullscreen"] and getattr(config, "KEEP_ON_TOP", True):
            keep_on_top()
        pygame.mouse.set_visible(not self.profile["fullscreen"])
        pygame.display.set_caption(f"Tischspiele - {self.project_title} - {self.profile['label']}")

    # --- Module switching ----------------------------------------------------
    def switch(self, new_index):
        new_index %= len(self.modules)
        if new_index == self.index:
            return
        self.watch.reset()
        if not self._pre:                                    # (a module that was never started is not left)
            self.module.on_exit(self)
        self._pre = False
        self._no_auto = False
        self.camera_moved = False                    # (the check before the next module decides again - it calibrates by itself if needed)
        self.index = new_index
        if new_index == self._calibration_index():
            self.camera_moved = False                # the person is calibrating: the notice has done its job
        self._enter()

    # --- Camera moved? -------------------------------------------------------
    def _calibration_index(self):
        return next((i for i, m in enumerate(self.modules) if m.title == "Calibration"), None)

    def _watch_camera(self, dt):
        """While a module runs nothing is calibrated by itself. Only if the camera moved so far that the module cannot go on,
        a notice appears at the top (the camera not seeing the screen at all is shown by the same look: .watch.lost)."""
        cal = self._calibration_index()
        if cal is None or not config.CAMERA_ENABLED or self._pre:
            return
        if self.index == cal:
            if self._return_index is not None and self.calib.ok:        # automatic calibration done: back to where we were
                self._return_t += dt
                if self._return_t > 2.5:
                    back, self._return_index, self._return_t = self._return_index, None, 0.0
                    self._after_cal = True
                    self.switch(back)
                    self._no_auto = True                                 # (if it still looks off, only the notice - no loop)
            return
        if not self.calib.ok or not self.camera.is_on:
            return
        if self.panel.busy():                                            # a hand is on a button: its arm may cover a frame line - not now ...
            self._busy_t += dt
            if self._busy_t < BUSY_WATCH_MAX:
                return
        else:                                                            # ... but a button that 'waits for the hand to go' for many seconds is
            self._busy_t = 0.0                                           # stuck because the camera moved: exactly then the check must run
        if not self.module.watch_camera(self):                           # a big bright picture lies up to the frame: the look at the frame lines would be fooled
            if self.camera_moved:
                print("[calibration] camera notice cleared: the module projects a big picture (no frame check now)")
            self.camera_moved = False
            self.watch.reset()
            return
        frame = self.camera.latest()
        lay = compute_layout(*self.screen.get_size())
        res = self.watch.update(dt, frame, self.calib.H, lay.inner.size, self._watch_base or self.calib.frame_ref)
        if self._watch_base is None and not self.camera_moved and self.watch.last:
            fr = self.calib.frame_ref or {}                              # the first look at the module's own screen (the check before the start passed):
            self._watch_base = {k: (e + fr.get(k, (0.0, 0.0))[0], t + fr.get(k, (0.0, 0.0))[1]) for k, (e, t) in self.watch.last.items()}
            worst = max([max(abs(e), abs(t)) for e, t in self.watch.last.values()] or [0.0]) * 100
            print(f"[calibration] frame lines with this screen noted as the starting point (largest deviation from the calibration picture {worst:.1f} %)")
            res = None
        if self.camera_moved and self.watch.verdict == "ok":
            self.camera_moved = False                                    # the camera is back where it was
            self.watch.reset()
        full = len(self.watch.last or {}) >= 4                           # all four sides of the frame in sight = the camera still sees the WHOLE screen
        want = res == "moved" or (self.camera_moved and self.watch.verdict == "moved")
        if want and full and getattr(self.module, "auto_recalibrate", False) and (not self._no_auto or time.monotonic() - self._last_auto_cal > AUTO_COOLDOWN):
            self._no_auto = False                                        # (Home: moved, but the whole screen is still in the picture: calibrate by itself - not within AUTO_COOLDOWN of the last time)
            print("[calibration] the camera was moved while the tiles were showing: calibrating again")
            self._calibrate_first("The camera was moved: calibrating again - keep the table clear")
            return
        if res == "moved":
            self.camera_moved = True
            print("[calibration] the camera moved a lot since the calibration: notice shown")

    # --- Main loop -----------------------------------------------------------
    def run(self):
        self.open_display()
        if config.CAMERA_ENABLED:
            self.camera.start()
        self._enter()
        play_startup()                       # audible "program started" signal
        clock = pygame.time.Clock()
        self.running = True
        while self.running:
            dt = clock.tick(30) / 1000
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.running = False
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_ESCAPE:
                        self.running = False
                    elif e.key == pygame.K_F1:                    # the last button press was NOT a hand (for the statistics)
                        self.panel.mark_last("false")
                    elif e.key == pygame.K_F2:                    # ... it WAS a real hand
                        self.panel.mark_last("real")
                    elif e.key in (pygame.K_RIGHT, pygame.K_TAB):
                        self.switch(self.index + 1)
                    elif e.key == pygame.K_LEFT:
                        self.switch(self.index - 1)
                    elif e.key == pygame.K_c:
                        self.camera.toggle()
                    elif pygame.K_1 <= e.key <= pygame.K_9:
                        n = e.key - pygame.K_1
                        if n < len(self.modules):
                            self.switch(n)
                if not self._pre:
                    self.module.handle_event(e, self)
            if self._pre:
                self.panel.navy_sample(self._board_gray(), dt)
                self._pre_check(dt)
            else:
                self.module.update(dt, self)
            self._watch_camera(dt)
            if not self._pre:
                self.update_buttons(dt)
            self.render(self.screen)
            pygame.display.flip()
        if not self._pre:
            self.module.on_exit(self)
        self.camera.stop()
        pygame.quit()

"""Parent class of all modules. A new module subclasses this and only needs draw()."""


class Module:
    title = "Module"          # screen name: top right of the header (e.g. "Card capture")
    area = ""                 # module theme name: red italic title at the top left (empty = the project title)
    menu_label = None         # set it and the module appears as a tile on the Home screen
    menu_caption = ""         # small text below that tile
    theme = None              # core.theme.LIGHT for a light background (None = default dark colors)
    show_buttons = True       # False = no hand-on-button row (e.g. calibration needs the whole area)
    show_home = True          # False = no automatic HOME button

    def on_enter(self, app):
        """Called once when the module starts."""

    def on_exit(self, app):
        """Called once when the module ends."""

    def handle_event(self, event, app):
        """pygame events (keyboard etc.)."""

    def update(self, dt, app):
        """Per-frame logic (dt = elapsed seconds). Camera frames: app.camera.latest()."""

    def draw(self, surf, app):
        """surf = area inside the frame. Coordinate (0, 0) is its top-left corner."""

    def screen_title(self, app):
        """Screen name at the top right of the header. By default the fixed `title`; a module overrides this to name what
        is happening right now (e.g. "Step 1 · Teach"). Keep it short (about 20 letters)."""
        return self.title

    def hint(self, app):
        """Explanation in the middle of the header: (text, mode). mode: "info" (normal), "blink" (the user has to act: blinks)."""
        return "", "info"

    def buttons(self, app):
        """List of core.buttons.ButtonSpec for this module (HOME is added automatically)."""
        return []

    camera_moved_text = None   # None: the app's standard notice ('Camera moved too far: restart this module')
    auto_recalibrate = False   # True: when the camera was moved, the app calibrates again by itself (Home: no tile can be pressed otherwise)

    def watch_camera(self, app):
        """False while this module projects something big and bright up to the frame (the camera check would take it for a moved frame)."""
        return True

    def capture_ignore(self, app):
        """Parts of the screen (x, y, w, h as fractions of the content area) where this module draws something bright of its own (a heading):
        the check 'is the table clear?' does not look there."""
        return []

    def capture_buttons(self, app):
        """All buttons whose empty look has to be photographed once when the module starts (shown for a moment, all bright, at their places).
        None = this module takes no such picture (the buttons then compare themselves with a picture taken after every screen change)."""
        return None

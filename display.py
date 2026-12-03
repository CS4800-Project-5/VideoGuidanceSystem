"""Everything the operator sees, in one place: the OpenCV window (with keyboard shortcuts) and the
web dashboard. Used by the ROS node and by run_video.py."""

import os
import time

import cv2

from visualizer import Overlay, color_hex_for


class Display:
    def __init__(self, window=True, web_port=0, web_fps=15.0, ui_height=720,
                 title="VideoGuidanceSystem", snapshot_dir="~/vgs_snapshots", logger=None):
        self.log = logger
        self.overlay = Overlay(ui_height=ui_height)
        self.title = title
        self.snapshot_dir = os.path.expanduser(snapshot_dir)
        self.window = bool(window) and self._can_open_window()
        self.window_open = False
        self.fullscreen = False
        self.last_image = None
        self.web = None
        self.urls = []
        if web_port and int(web_port) > 0:
            from web_ui import WebState, start_server
            self.web = WebState(max_fps=web_fps)
            try:
                _, self.urls = start_server(self.web, int(web_port))
                self._info("Web dashboard: " + "  ".join(self.urls))
            except OSError as error:
                self._warn(f"Web dashboard could not start on port {web_port}: {error}")
                self.web = None

    def _info(self, msg):
        (self.log.info if self.log else print)(msg)

    def _warn(self, msg):
        (self.log.warn if self.log else print)(msg)

    def _can_open_window(self):
        if os.name == "posix" and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            self._info("No screen attached (DISPLAY not set): OpenCV window off. "
                       "Use the web dashboard or /perception/image_annotated instead.")
            return False
        return True

    def needs_image(self, also=False):
        return self.window or (self.web is not None and self.web.wanted()) or also

    def show(self, frame, result, identity, depth=None, backend="", camera="", camera_ok=True,
             recording=False, latency_ms=None, render=None):
        """Draw and show one processed frame. Returns the annotated image if one was drawn (for the
        annotated topic), and the user's action ('quit' or None)."""
        roster = identity.roster(result.stamp) if result is not None else []
        info = dict(fps=result.fps if result is not None else None,
                    latency_ms=latency_ms, known=len(identity.people),
                    backend=backend, roster=roster, camera_ok=camera_ok, recording=recording,
                    show_keys=self.window)
        image = None
        if render or self.needs_image():
            image = self.overlay.render(frame, result, info, depth)
            self.last_image = image
        if self.web is not None:
            stats = dict(fps=info["fps"], latency_ms=latency_ms, known=info["known"], backend=backend,
                         camera=camera, camera_ok=camera_ok,
                         roster=[dict(id=pid, visible=vis, ago=round(ago, 1), distance=dist, how=how,
                                      color=color_hex_for(pid)) for pid, vis, ago, dist, how in roster])
            self.web.publish(image if image is not None else self.web.frame, stats)
        action = None
        if self.window and image is not None:
            action = self._window(image)
        return image, action

    def idle(self, camera_ok=False, camera=""):
        """No camera frames: keep the window responsive and tell the dashboard."""
        if self.web is not None:
            with self.web.cond:
                self.web.stats = {**self.web.stats, "camera_ok": camera_ok, "camera": camera}
        if self.window and self.window_open:
            key = cv2.waitKey(30)
            return self._act(self.overlay.handle_key(key))
        time.sleep(0.03)
        return None

    def event(self, event):
        """Add an enter / leave event (identity.Event) to the dashboard's log."""
        if self.web is None:
            return
        text = event.short()
        self.web.add_event(dict(time=time.strftime("%H:%M:%S"), id=event.person_id, kind=event.kind,
                                color=color_hex_for(event.person_id), text=text))

    def _window(self, image):
        try:
            if not self.window_open:
                cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.title, image.shape[1], image.shape[0])
                self.window_open = True
            cv2.imshow(self.title, image)
            key = cv2.waitKey(1)
        except cv2.error as error:
            self._warn(f"OpenCV window failed ({error}); turning it off.")
            self.window = False
            return None
        return self._act(self.overlay.handle_key(key))

    def _act(self, action):
        if action == "snapshot" and self.last_image is not None:
            os.makedirs(self.snapshot_dir, exist_ok=True)
            path = os.path.join(self.snapshot_dir, time.strftime("vgs_%Y%m%d_%H%M%S.jpg"))
            cv2.imwrite(path, self.last_image)
            self.overlay.flash(f"Saved {os.path.basename(path)}")
            self._info(f"Snapshot saved: {path}")
            return None
        if action == "fullscreen" and self.window_open:
            self.fullscreen = not self.fullscreen
            cv2.setWindowProperty(self.title, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
            return None
        return action

    def close(self):
        if self.window_open:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

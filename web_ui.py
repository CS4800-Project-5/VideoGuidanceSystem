"""Live web dashboard, served by the node itself: the annotated video plus who is in view, who is
remembered, and every enter / leave event. For the drone, whose Jetson has no monitor: open
http://<jetson-ip>:8080 on any laptop or phone on the same network.

Only the Python standard library; nothing is downloaded by the page, so it works offline in the
field. Frames are only JPEG-encoded while someone is watching.
"""

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2


class WebState:
    def __init__(self, max_fps=15.0, quality=78):
        self.cond = threading.Condition()
        self.frame = None          # latest annotated BGR frame
        self.frame_id = 0
        self.jpeg = None
        self.jpeg_id = -1
        self.stats = {}
        self.events = []           # newest last
        self.viewers = 0
        self.max_fps = float(max_fps)
        self.quality = int(quality)

    def publish(self, frame, stats):
        with self.cond:
            self.frame = frame
            self.frame_id += 1
            self.stats = stats
            self.cond.notify_all()

    def add_event(self, event):
        with self.cond:
            self.events.append(event)
            del self.events[:-80]

    def wanted(self):
        return self.viewers > 0

    def jpeg_for(self, last_id, timeout=2.0):
        """The newest frame as JPEG once it is newer than last_id (shared by all viewers)."""
        with self.cond:
            if self.frame_id == last_id:
                self.cond.wait(timeout)
            if self.frame is None:
                return None, last_id
            if self.jpeg_id != self.frame_id:
                ok, buf = cv2.imencode(".jpg", self.frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                self.jpeg, self.jpeg_id = (buf.tobytes() if ok else None), self.frame_id
            return self.jpeg, self.jpeg_id


def _handler(state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body, ctype, code=200, extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self._send(PAGE.encode(), "text/html; charset=utf-8")
            elif path == "/stats.json":
                with state.cond:
                    body = json.dumps({**state.stats, "events": state.events[-40:][::-1],
                                       "viewers": state.viewers}).encode()
                self._send(body, "application/json")
            elif path == "/snapshot.jpg":
                jpeg, _ = state.jpeg_for(-1, timeout=0)
                if jpeg is None:
                    self._send(b"No frame yet", "text/plain", 503)
                else:
                    name = time.strftime("vgs_%Y%m%d_%H%M%S.jpg")
                    self._send(jpeg, "image/jpeg",
                               extra={"Content-Disposition": f'attachment; filename="{name}"'})
            elif path == "/stream.mjpg":
                self._stream()
            else:
                self._send(b"Not found", "text/plain", 404)

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with state.cond:
                state.viewers += 1
            last, next_time = -1, 0.0
            try:
                while True:
                    jpeg, last = state.jpeg_for(last)
                    if jpeg is None:
                        continue
                    wait = next_time - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                    next_time = time.monotonic() + 1.0 / max(1.0, state.max_fps)
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                with state.cond:
                    state.viewers -= 1

    return Handler


def start_server(state, port=8080, host="0.0.0.0"):
    """Start the dashboard in a background thread. Returns (server, list of URLs to open)."""
    server = ThreadingHTTPServer((host, int(port)), _handler(state))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="web_ui", daemon=True).start()
    return server, [f"http://{ip}:{port}" for ip in local_addresses()]


def local_addresses():
    ips = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))   # no packet is sent; picks the outgoing interface
        ips.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            if info[4][0] not in ips and not info[4][0].startswith("127."):
                ips.append(info[4][0])
    except OSError:
        pass
    return ips or ["localhost"]


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VideoGuidanceSystem live view</title>
<style>
  :root {
    --slate: #161D27; --slate-2: #1E2734; --line: #2C3849;
    --fog: #E7EDF3; --muted: #8D9BAD; --amber: #F2B544; --ok: #78D67C; --bad: #E65A5A;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; background: var(--slate); color: var(--fog);
    font-family: "DejaVu Sans Condensed", "Ubuntu Condensed", "Roboto Condensed", "Arial Narrow",
                 system-ui, sans-serif;
    font-variant-numeric: tabular-nums; }
  body { display: grid; grid-template-rows: auto 1fr; }
  header { display: flex; align-items: baseline; gap: 18px; padding: 12px 20px;
    border-bottom: 1px solid var(--line); }
  header h1 { font-size: 18px; font-weight: 700; margin: 0; letter-spacing: .01em; }
  header .sub { color: var(--muted); font-size: 14px; }
  #conn { margin-left: auto; font-size: 14px; display: flex; align-items: center; gap: 8px; }
  #conn i { width: 9px; height: 9px; border-radius: 50%; background: var(--muted); display: inline-block; }
  #conn.live i { background: var(--ok); } #conn.lost i { background: var(--bad); }
  main { display: grid; grid-template-columns: minmax(0, 1fr) 340px; min-height: 0; }
  .video { padding: 16px; display: flex; flex-direction: column; gap: 10px; min-height: 0; }
  .video .frame { flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center;
    background: #0E141C; border-radius: 6px; overflow: hidden; }
  .video img { max-width: 100%; max-height: 100%; display: block; }
  .video .bar { display: flex; gap: 10px; align-items: center; color: var(--muted); font-size: 14px; }
  .video .bar a { color: var(--fog); text-decoration: none; border: 1px solid var(--line);
    padding: 6px 12px; border-radius: 4px; font-size: 14px; }
  .video .bar a:hover, .video .bar a:focus-visible { border-color: var(--fog); outline: none; }
  aside { border-left: 1px solid var(--line); display: flex; flex-direction: column; min-height: 0; }
  section { padding: 16px 18px; border-bottom: 1px solid var(--line); }
  section h2 { font-size: 15px; font-weight: 700; margin: 0 0 12px; }
  .count { font-size: 40px; font-weight: 700; line-height: 1; }
  .count small { font-size: 15px; font-weight: 400; color: var(--muted); margin-left: 8px; }
  .tokens { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
  .tok { width: 34px; height: 34px; border-radius: 50%; display: grid; place-items: center;
    font-weight: 700; font-size: 14px; color: #10151C; border: 2px solid transparent;
    transition: background-color .3s, color .3s; }
  .tok.away { background: transparent !important; color: var(--muted); }
  .people { list-style: none; margin: 0; padding: 0; }
  .people li { display: grid; grid-template-columns: 22px 1fr auto; align-items: center;
    padding: 6px 0; font-size: 15px; }
  .people li .dot { width: 11px; height: 11px; border-radius: 50%; }
  .people li.away { color: var(--muted); }
  .people li.away .dot { background: transparent !important; border: 2px solid; }
  .people li .right { color: var(--muted); font-size: 14px; }
  dl { display: grid; grid-template-columns: auto 1fr; gap: 6px 14px; margin: 0; font-size: 14px; }
  dt { color: var(--muted); } dd { margin: 0; text-align: right; }
  .log { flex: 1; min-height: 120px; overflow: auto; padding-top: 12px; }
  .log ol { list-style: none; margin: 0; padding: 0; }
  .log li { display: grid; grid-template-columns: 68px 30px 1fr; gap: 6px; align-items: start;
    font-size: 14px; padding: 5px 0; border-bottom: 1px solid #222C3A; }
  .log time { color: var(--muted); }
  .log .id { font-weight: 700; }
  .log .left { color: var(--muted); }
  .empty { color: var(--muted); font-size: 14px; }
  @media (max-width: 860px) {
    main { grid-template-columns: 1fr; }
    aside { border-left: none; border-top: 1px solid var(--line); }
    .video .frame { min-height: 240px; }
    header .sub { display: none; }
  }
  @media (prefers-reduced-motion: reduce) { .tok { transition: none; } }
</style>
</head>
<body>
<header>
  <h1>VideoGuidanceSystem</h1>
  <span class="sub">Person tracking, live from the drone</span>
  <span id="conn"><i></i><span id="connText">Connecting</span></span>
</header>
<main>
  <div class="video">
    <div class="frame"><img id="stream" src="/stream.mjpg" alt="Camera view with tracked people"></div>
    <div class="bar">
      <a href="/snapshot.jpg" download>Save snapshot</a>
      <span id="backend"></span>
    </div>
  </div>
  <aside>
    <section aria-live="polite">
      <div class="count"><span id="inView">0</span><small id="inViewLabel">people in view</small></div>
      <div class="tokens" id="tokens"></div>
    </section>
    <section>
      <h2>In view</h2>
      <ul class="people" id="people"><li class="empty">Nobody in view.</li></ul>
    </section>
    <section>
      <dl>
        <dt>Frame rate</dt><dd id="fps">-</dd>
        <dt>Processing</dt><dd id="lat">-</dd>
        <dt>Remembered</dt><dd id="known">-</dd>
        <dt>Camera</dt><dd id="cam">-</dd>
      </dl>
    </section>
    <section class="log">
      <h2>Events</h2>
      <ol id="log"><li class="empty">Enter and leave events appear here.</li></ol>
    </section>
  </aside>
</main>
<script>
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function ago(s) { return s < 60 ? `seen ${Math.round(s)} s ago` : s < 3600 ? `seen ${Math.round(s/60)} min ago` : `seen ${(s/3600).toFixed(1)} h ago`; }
let failures = 0;
async function poll() {
  try {
    const r = await fetch("/stats.json", {cache: "no-store"});
    const d = await r.json();
    failures = 0;
    const live = d.camera_ok !== false;
    $("conn").className = live ? "live" : "lost";
    $("connText").textContent = live ? "Live" : "No camera frames";
    const people = d.roster || [];
    const inView = people.filter(p => p.visible);
    $("inView").textContent = inView.length;
    $("inViewLabel").textContent = inView.length === 1 ? "person in view" : "people in view";
    $("tokens").innerHTML = people.slice(0, 24).map(p =>
      `<span class="tok ${p.visible ? "" : "away"}" style="background:${p.color};border-color:${p.color}" title="ID ${p.id}: ${p.visible ? "in view" : ago(p.ago)}">${p.id}</span>`).join("");
    const how = {new: "first seen", reidentified: "recognized", late: "recognized", nearby: "re-acquired", tracker: "tracked"};
    $("people").innerHTML = inView.length ? inView.slice(0, 12).map(p => `
      <li><span class="dot" style="background:${p.color};border-color:${p.color}"></span>
      <span>ID ${p.id}</span><span class="right">${p.distance != null ? p.distance.toFixed(1) + " m away" : (how[p.how] || "in view")}</span></li>`).join("")
      : `<li class="empty">${people.length ? "Nobody in view. Remembered people are outlined above." : "Nobody seen yet."}</li>`;
    $("fps").textContent = d.fps != null ? d.fps.toFixed(1) + " fps" : "-";
    $("lat").textContent = d.latency_ms != null ? Math.round(d.latency_ms) + " ms per frame" : "-";
    $("known").textContent = d.known != null ? d.known + (d.known === 1 ? " person" : " people") : "-";
    $("cam").textContent = d.camera || "-";
    $("backend").textContent = d.backend || "";
    const ev = d.events || [];
    $("log").innerHTML = ev.length ? ev.map(e => `
      <li class="${e.kind === "left" ? "left" : ""}"><time>${esc(e.time)}</time>
      <span class="id" style="color:${e.color}">${e.id}</span><span>${esc(e.text)}</span></li>`).join("")
      : '<li class="empty">Enter and leave events appear here.</li>';
  } catch (err) {
    failures++;
    if (failures > 2) { $("conn").className = "lost"; $("connText").textContent = "Reconnecting"; }
  }
}
setInterval(poll, 600); poll();
$("stream").addEventListener("error", () => setTimeout(() => { $("stream").src = "/stream.mjpg?" + Date.now(); }, 1000));
</script>
</body>
</html>
"""

"""Record video/stage.html (the real app beside captions) to a WebM file.

Uses what is already on an Ubuntu desktop: Firefox, driven headless through its own
Marionette port, and GStreamer (VP9 in WebM). Nothing is installed or downloaded.

  cd web && npm run build && cd ..
  python3 video/record.py video/demo.webm               # about 3 minutes, in real time
  python3 video/record.py video/cover.png               # the cover image only
"""
import base64
import functools
import http.server
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FPS, PORT, MARIONETTE = 15, 4188, 2828
SCALE = 1.5  # 1280x720 layout drawn at 1920x1080


class Marionette:
    def __init__(self):
        for _ in range(120):
            try:
                self.s = socket.create_connection(("127.0.0.1", MARIONETTE), timeout=60)
                break
            except OSError:
                time.sleep(0.5)
        self.buf, self.n = b"", 0
        self._read()
        self("WebDriver:NewSession", {})

    def _read(self):
        while b":" not in self.buf:
            self.buf += self.s.recv(65536)
        size, _, rest = self.buf.partition(b":")
        while len(rest) < int(size):
            rest += self.s.recv(1 << 20)
        self.buf = rest[int(size):]
        return json.loads(rest[:int(size)])

    def __call__(self, name, params):
        self.n += 1
        msg = json.dumps([0, self.n, name, params]).encode()
        self.s.sendall(str(len(msg)).encode() + b":" + msg)
        _, _, err, res = self._read()
        if err:
            raise RuntimeError(err)
        return res.get("value") if isinstance(res, dict) and "value" in res else res

    def js(self, script):
        return self("WebDriver:ExecuteScript", {"script": script, "args": []})


def main(out: Path) -> None:
    # Ubuntu's Firefox is a snap: its profile must sit where the snap may write.
    base = Path.home() / "snap/firefox/common"
    work = Path(tempfile.mkdtemp(prefix="lss-video-"))
    profile = Path(tempfile.mkdtemp(prefix="lss-video-", dir=base if base.exists() else None))
    (profile / "user.js").write_text(f'user_pref("layout.css.devPixelsPerPx", "{SCALE}");\n')
    site = work / "site"
    shutil.copytree(ROOT / "web/dist", site)
    for page in ("stage.html", "cover.html"):
        shutil.copy(ROOT / "video" / page, site / page)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site))
    handler.log_message = lambda *a: None
    http.server.SimpleHTTPRequestHandler.log_message = lambda *a: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    ff = subprocess.Popen(["firefox", "--headless", "--no-remote", "--marionette", "--profile", str(profile),
                           "--width", "1280", "--height", "720"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    m = Marionette()
    try:
        m("WebDriver:Navigate", {"url": f"http://127.0.0.1:{PORT}/stage.html"})  # about:newtab can't run scripts
        m("WebDriver:SetWindowRect", {"width": 1280, "height": 900})
        dw, dh = m.js("return [1280 - innerWidth, 720 - innerHeight]")
        m("WebDriver:SetWindowRect", {"width": 1280 + dw, "height": 900 + dh})
        print("viewport", m.js("return [innerWidth, innerHeight]"))
        if out.suffix == ".png":
            m("WebDriver:Navigate", {"url": f"http://127.0.0.1:{PORT}/cover.html"})
            body = next(iter(m("WebDriver:FindElement", {"using": "css selector", "value": "body"}).values()))
            out.write_bytes(base64.b64decode(m("WebDriver:TakeScreenshot", {"id": body, "full": False, "hash": False})))
            return
        m.js("window.failed = null; play().catch(e => { window.failed = String(e.stack || e) })")
        frames, start = work / "frames", time.time()
        frames.mkdir()
        shots = []
        while True:
            png = base64.b64decode(m("WebDriver:TakeScreenshot", {"full": False, "hash": False}))
            shots.append((time.time() - start, png))
            (frames / f"s{len(shots):06d}.png").write_bytes(png)
            shots[-1] = (shots[-1][0], f"s{len(shots):06d}.png")
            if m.js("return !!(window.done || window.failed)"):
                break
        if err := m.js("return window.failed"):
            raise SystemExit(f"stage failed: {err}")
        marks = m.js("return window.done")
        length = shots[-1][0]
        print(f"{len(shots)} screenshots in {length:.0f} s")
        # Constant frame rate: each output frame shows the latest screenshot taken by then.
        seq, j = work / "seq", 0
        seq.mkdir()
        for k in range(int(length * FPS)):
            while j + 1 < len(shots) and shots[j + 1][0] <= k / FPS:
                j += 1
            (seq / f"f{k:06d}.png").symlink_to(frames / shots[j][1])
        subprocess.run(["gst-launch-1.0", "-q", "multifilesrc", f"location={seq}/f%06d.png", "start-index=0",
                        f"caps=image/png,framerate={FPS}/1", "!", "pngdec", "!", "videoconvert", "!", "video/x-raw,format=I420", "!",
                        "vp9enc", "deadline=1", "cpu-used=4", "threads=8", "end-usage=cq", "cq-level=24", "target-bitrate=4000000", "!",
                        "webmmux", "!", "filesink", f"location={out}"], check=True)
        print(f"{out}: {out.stat().st_size / 1e6:.1f} MB, {length:.0f} s")
        for t, name in marks:
            print(f"{int(float(t) // 60)}:{float(t) % 60:04.1f}  {name}")
        keep = out.with_suffix(".frames")
        if "--keep" in sys.argv:
            shutil.rmtree(keep, ignore_errors=True)
            shutil.copytree(frames, keep)
    finally:
        m("Marionette:Quit", {"flags": ["eForceQuit"]})  # a snap can't be signalled from outside
        ff.wait(30)
        server.shutdown()
        shutil.rmtree(profile, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())

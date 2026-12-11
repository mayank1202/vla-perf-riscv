"""Browser GUI: python -m npusim.gui

Starts a small local web server (Python standard library only) and opens the page in your
default browser. It listens on 127.0.0.1 only, so nothing is reachable from other machines.
Stop it with Ctrl+C.
"""
import json
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .. import api

PAGE = Path(__file__).with_name("index.html")
PORT = 8765
LOCK = threading.Lock()          # GenZ keeps global state: one simulation at a time
CACHE = {}                       # built workloads, so hardware tweaks re-run fast


def _workload(spec, batch):
    key = json.dumps(spec, sort_keys=True) + f"|{batch}"
    if key not in CACHE:
        if len(CACHE) > 16:
            CACHE.clear()
        CACHE[key] = api.workload_from_spec(spec, batch)
    return CACHE[key]


def _value(text):
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return text


def _options():
    data = api.bundled()
    data["fields"] = {name: api.flat_fields(spec) for name, spec in data["hardware"].items()}
    return data


def _run(req):
    hw = api.Hardware(req["hardware"])
    batch = max(1, int(req.get("batch", 1)))
    name, stages, meta = _workload(req["workload"], batch)
    sweep = [(s["key"], [_value(v) for v in s["values"]])
             for s in req.get("sweep", []) if s.get("key") and s.get("values")]
    return api.run(hw, name, stages, meta, req.get("precision", "int8"), batch,
                   int(req.get("samples", 0)), int(req.get("reopt", 0)), 0, sweep)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):        # keep the console quiet
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        elif path == "/api/options":
            with LOCK:
                self._send(200, _options())
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.split("?")[0] != "/api/run":
            self._send(404, {"error": "not found"})
            return
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            with LOCK:
                result = _run(req)
            self._send(200, result)
        except Exception as e:                    # report to the page, keep serving
            self._send(400, {"error": f"{type(e).__name__}: {e}",
                             "trace": traceback.format_exc()})


def main():
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:                               # port busy: let the OS pick one
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"npusim GUI running at {url}  (Ctrl+C to stop)")
    threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

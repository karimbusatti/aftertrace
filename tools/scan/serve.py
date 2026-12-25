"""Serves this folder to the baking pages, and saves the pictures they make in out/. For this machine only."""
import functools
import http.server
import os
import re

PORT = 4879
HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
NAME = re.compile(r"[a-z0-9_-]+\.(webp|jpg|json|bin)")
MOST = 64 << 20


class H(http.server.SimpleHTTPRequestHandler):
    def ours(self):
        """Nobody but a page of our own may ask: another site that is open in the same browser could try."""
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in HOSTS and (self.command == "GET" or origin in {f"http://{h}" for h in HOSTS})

    def do_GET(self):
        if not self.ours():
            return self.send_error(403)
        super().do_GET()

    def do_POST(self):
        size, name = self.headers.get("Content-Length", ""), os.path.basename(self.path)
        if not self.ours() or not size.isdigit() or int(size) > MOST or (name != "log" and not NAME.fullmatch(name)):
            return self.send_error(403)
        body = self.rfile.read(int(size))
        if name == "log":
            with open("log.txt", "ab") as f:
                f.write(body + b"\n")
        else:
            os.makedirs("out", exist_ok=True)
            with open(os.path.join("out", name), "wb") as f:
                f.write(body)
        self.send_response(204)
        self.end_headers()

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    http.server.ThreadingHTTPServer(("127.0.0.1", PORT), functools.partial(H, directory=".")).serve_forever()

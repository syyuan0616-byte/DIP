"""Bind the local server before opening a browser. Keep server.py usable directly."""

import argparse
import webbrowser
import threading
from server import HOST, PORT, Handler, ThreadingHTTPServer


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        httpd = LocalServer((HOST, PORT), Handler)
    except OSError as exc:
        if exc.errno not in (48, 98, 10048) and getattr(exc, "winerror", None) not in (10013, 10048):
            raise
        httpd = LocalServer((HOST, 0), Handler)
    with httpd:
        url = f"http://{HOST}:{httpd.server_port}/"
        print(f"Open {url}  (Ctrl+C to stop)", flush=True)
        if not args.no_browser:
            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

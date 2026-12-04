"""Serve the listening page on all IPv4 interfaces and print its available port."""
import argparse
import socket
from pathlib import Path

from aiohttp import web

ROOT = Path(__file__).resolve().parent


async def serve_asset(request):
    key = request.match_info.get("asset", "index.html")
    path = (ROOT / key).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise web.HTTPNotFound()
    return web.FileResponse(path)


def application():
    app = web.Application()
    app.router.add_get("/", serve_asset)
    app.router.add_get(r"/{asset:index\.html|app\.js|style\.css|media/catalog\.js}", serve_asset)
    app.router.add_get(r"/{asset:media/clip[0-9]+/[a-z0-9_]+\.(?:flac|m4a|shc|png)}", serve_asset)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0,
                        help="TCP port, defaults to 0 to select an available port")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    with socket.create_server(("0.0.0.0", args.port)) as listener:
        port = listener.getsockname()[1]
        print(f"Serving 0.0.0.0:{port}\nLocal: http://127.0.0.1:{port}/\n"
              f"LAN: http://<host-LAN-IP>:{port}/", flush=True)
        web.run_app(application(), sock=listener, print=None)


if __name__ == "__main__":
    main()

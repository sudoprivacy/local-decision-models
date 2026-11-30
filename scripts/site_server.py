"""Let an installed bridge finish active requests before an update or uninstall."""

import os


def serve(server, stop_directory):
    if stop_directory is None:
        server.serve_forever()
        return
    stop_file = stop_directory / f"stop-{os.getpid()}"
    server.daemon_threads = False
    server.timeout = 0.25
    try:
        while not stop_file.exists():
            server.handle_request()
    finally:
        stop_file.unlink(missing_ok=True)

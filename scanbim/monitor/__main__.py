"""python -m scanbim.monitor [--data data] [--port 8770]"""
import argparse
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def lower_priority():
    """The monitor must never slow down the reconstruction: run below normal priority."""
    try:
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
        else:
            import os
            os.nice(10)
    except (OSError, AttributeError):
        pass


def main():
    p = argparse.ArgumentParser(prog="scanbim.monitor")
    p.add_argument("--data", default=str(ROOT / "data"))
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    lower_priority()
    import uvicorn
    from .server import create_app
    from .service import Monitor
    monitor = Monitor(args.data)
    # The first scan reads every recorded run (several minutes with dozens of large scenes). It runs in the background
    # loop (its first pass scans immediately), so the web page answers at once and fills in as the runs are read.
    threading.Thread(target=monitor.loop, daemon=True).start()
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(f"http://127.0.0.1:{args.port}/")).start()
    uvicorn.run(create_app(monitor), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

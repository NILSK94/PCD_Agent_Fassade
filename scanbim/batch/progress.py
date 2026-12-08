"""Terminal status for parallel agents with open-ended reconstruction plans."""
import os
import shutil
import sys
import threading
import time


class Progress:
    def __init__(self):
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.rows = {}
        self.visible = 0
        self.terminal = self._live_terminal()
        self.thread = threading.Thread(target=self._refresh, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        with self.lock:
            self._clear()

    def reset(self, rows):
        with self.lock:
            self._clear()
            self.rows = rows
            self._draw()

    def update(self, harness, **fields):
        with self.lock:
            self.rows[harness].update(fields)

    def event(self, harness, event):
        with self.lock:
            row = self.rows[harness]
            row["events"] = row.get("events", 0) + 1
            message = event.get("message")
            model = event.get("model") or (message.get("model") if isinstance(message, dict) else None)
            if isinstance(model, str):
                row["model"] = model

    def log(self, line):
        with self.lock:
            self._clear()
            print(line, flush=True)
            if self.terminal:
                self._draw()

    def _clear(self):
        if self.visible:
            sys.stdout.write("\x1b[{}A\x1b[J".format(self.visible))
            self.visible = 0

    def _refresh(self):
        while not self.stop.wait(1 if self.terminal else 30):
            with self.lock:
                self._clear()
                self._draw()

    @staticmethod
    def _live_terminal():
        if not sys.stdout.isatty():
            return False
        if os.name != "nt":
            return True
        import ctypes
        import msvcrt
        from ctypes import wintypes

        kernel = ctypes.windll.kernel32
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(sys.stdout.fileno()))
        mode = wintypes.DWORD()
        return bool(kernel.GetConsoleMode(handle, ctypes.byref(mode)) and
                    kernel.SetConsoleMode(handle, mode.value | 0x0004))

    def _draw(self):
        if not self.rows:
            return
        now = time.time()
        width = shutil.get_terminal_size().columns - 1
        for harness, row in self.rows.items():
            phase = row["phase"]
            count = f"{row['done']}/{row['total']} done"
            name = row.get("model") or harness
            label = f"{harness} / {name}" if name != harness else harness
            if phase == "running":
                marker = int(now) % 10
                bar = "." * marker + ">" + "." * (9 - marker)
                phase = f"[{bar}] {int(time.monotonic() - row['started'])}s | {row.get('events', 0)} events"
            elif phase == "quota wait":
                retry = row["retry_at"]
                stamp = "%H:%M:%S" if time.localtime(retry).tm_yday == time.localtime(now).tm_yday else "%m-%d %H:%M:%S"
                phase += f" until {time.strftime(stamp, time.localtime(retry))} ({max(0, int(retry - now))}s)"
            line = f"  {row['bridge']} | {label} | {count} | {phase}"
            print(line[:width] if self.terminal else line, flush=True)
        self.visible = len(self.rows) if self.terminal else 0

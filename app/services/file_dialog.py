from __future__ import annotations

"""Shows one Windows file dialog and prints the chosen paths as JSON."""

import json
import sys

VIDEO_TYPES = (".mkv", ".mp4", ".mov", ".avi", ".webm", ".m4v", ".ts", ".mts", ".m2ts", ".mpeg", ".mpg", ".wmv", ".mxf", ".vob", ".3gp")
FOLDERS = {"folder": "Choose the output folder", "batch": "Choose a folder of videos to add to the queue"}


def main() -> None:
    import tkinter                               # here, so the server can read the list above without it
    from tkinter import filedialog
    kind, start = sys.argv[1], sys.argv[2] or None
    try:                                         # sharp text on scaled displays
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", True)            # otherwise it opens behind the browser
    if kind in FOLDERS:
        chosen = filedialog.askdirectory(parent=root, title=FOLDERS[kind], initialdir=start)
        paths = [chosen] if chosen else []
    else:
        patterns = " ".join("*" + suffix for suffix in VIDEO_TYPES)
        paths = list(filedialog.askopenfilenames(parent=root, title="Choose the video", initialdir=start, filetypes=[("Videos", patterns)]))
    root.destroy()
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(paths, ensure_ascii=False))


if __name__ == "__main__":
    main()

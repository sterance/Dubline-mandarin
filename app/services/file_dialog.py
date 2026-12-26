from __future__ import annotations

"""Shows one Windows file dialog and prints the chosen paths as JSON."""

import json
import sys
import tkinter
from tkinter import filedialog

KINDS = {
    "video": ("Choose the video", "Videos", "*.mkv *.mp4 *.mov *.avi *.webm *.m4v *.ts *.mts *.m2ts *.mpeg *.mpg *.wmv *.mxf *.vob *.3gp"),
    "subtitles": ("Choose its original subtitles", "Subtitles", "*.srt *.ass *.ssa *.vtt"),
}


def main() -> None:
    kind, start = sys.argv[1], sys.argv[2] or None
    try:                                         # sharp text on scaled displays
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", True)            # otherwise it opens behind the browser
    if kind == "folder":
        chosen = filedialog.askdirectory(parent=root, title="Choose the output folder", initialdir=start)
        paths = [chosen] if chosen else []
    else:
        title, name, patterns = KINDS[kind]
        paths = list(filedialog.askopenfilenames(parent=root, title=title, initialdir=start, filetypes=[(name, patterns)]))
    root.destroy()
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(paths, ensure_ascii=False))


if __name__ == "__main__":
    main()

from __future__ import annotations

"""Shows one Windows file dialog and prints the chosen paths as JSON."""

import json
import sys
import tkinter
from tkinter import filedialog

MEDIA = ("*.mkv *.mp4 *.mov *.avi *.webm *.m4v *.ts *.mts *.m2ts *.mpeg *.mpg *.wmv *.mxf *.vob *.3gp "
         "*.wav *.flac *.mp3 *.m4a *.aac *.ogg *.opus *.wma *.aiff *.aif")
SUBTITLES = "*.srt *.ass *.ssa *.vtt *.sub *.idx"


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
        paths = list(filedialog.askopenfilenames(
            parent=root, title="Choose a video, and its subtitles if you have them", initialdir=start,
            filetypes=[("Video, audio and subtitles", f"{MEDIA} {SUBTITLES}"), ("All files", "*.*")]))
    root.destroy()
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(paths, ensure_ascii=False))


if __name__ == "__main__":
    main()

from __future__ import annotations

"""Finds when known subtitle text is spoken.  Never recognises or changes any wording.

Runs in the Qwen environment, which lacks the app's dependencies: do not import app.config.
"""

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text(encoding="utf-8"))
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

    from app.services.worker_profile import loading
    loaded = loading(sorted(Path(spec["aligner_model"]).glob("*.safetensors")), 2)
    import soundfile as sf
    import torch
    from qwen_asr import Qwen3ForcedAligner
    loaded()

    model = Qwen3ForcedAligner.from_pretrained(spec["aligner_model"], dtype=torch.bfloat16, device_map="cuda:0")
    loaded()
    results = []
    with sf.SoundFile(spec["audio"]) as reader:
        rate = reader.samplerate
        for index, window in enumerate(spec["windows"]):
            reader.seek(min(len(reader), round(window["start"] * rate)))
            samples = reader.read(round((window["end"] - window["start"]) * rate), dtype="float32", always_2d=True).mean(axis=1)
            words = []
            if len(samples) >= rate // 4:
                aligned = model.align((samples, rate), window["text"], spec["language"])[0]
                words = [[item.text, round(window["start"] + item.start_time, 3), round(window["start"] + item.end_time, 3)]
                         for item in aligned.items]
            results.append(words)
            print(json.dumps({"progress": (index + 1) / len(spec["windows"])}), flush=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

from app.config import settings
from app.services import mandarin
from app.services.audio_fit import active_seconds, fit_audio
from app.services.tts import IndexTTSEngine
from app.services.worker_profile import report_timers, timed


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)  # so the page hears about each loaded part straight away
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--wait", action="store_true", help="prepare now, then read the manifest path from stdin")
    args = parser.parse_args()
    if args.wait:
        get_ready()
        line = sys.stdin.readline().strip()
        if not line:
            return                               # the job ended before voicing began
        args.manifest = Path(line)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    items = manifest["items"]
    engine = IndexTTSEngine(manifest["engine"])
    if (settings.dub_voice_batch > 1 and engine.mode == "indextts"
            and all(mandarin.is_mandarin(item.get("language")) for item in items)):
        voice_together(engine, items)
        finish()
    for index, item in enumerate(items):
        raw = Path(item["raw"])
        fitted = Path(item["fitted"])
        language = item.get("language", "EN")
        applied_factor: float | None = None      # unknown for a take resumed from disk
        if not raw.exists():
            vector = item.get("emotion_vector")
            emotion_audio = Path(item["emotion_audio"]) if item.get("emotion_audio") else None
            if engine.mode != "preview":
                engine._load()               # so that loading is not counted as voicing
            with timed("first_takes"):
                applied_factor = engine.synthesize(
                    item["text"], Path(item["reference"]), raw, slot_for(item),
                    vector, float(item["emotion_strength"]), emotion_audio, language,
                    bool(item.get("use_random", False)),
                )
        target = slot_for(item)
        actual = duration(raw)
        active = active_seconds(raw)
        attempts = 1
        initial_error = max(0.0, active / target - 1.0)
        retry_factor: float | None = None
        retry_can_help = True
        if mandarin.is_mandarin(language):
            if applied_factor is None:
                applied_factor = engine.plan_factor(item["text"], target, language)
            else:
                engine.mandarin_rate.observe(item["text"], applied_factor, active)
            retry_factor = mandarin.corrected_factor(applied_factor, target, active)
            # Already as fast as natural speech allows: the wording must change, not the speed.
            retry_can_help = retry_factor < applied_factor - 0.01
        if settings.dub_voice_retry and initial_error > 0.08 and retry_can_help:
            retry = raw.with_name(raw.stem + ".retry.wav")
            corrected_target = target * target / max(active, 0.1)
            with timed("second_takes_to_fit_the_time"):
                engine.synthesize(
                    item["text"], Path(item["reference"]), retry, corrected_target,
                    item.get("emotion_vector"), float(item["emotion_strength"]),
                    Path(item["emotion_audio"]) if item.get("emotion_audio") else None,
                    language, bool(item.get("use_random", False)), duration_factor=retry_factor,
                )
            attempts = 2
            retry_duration = duration(retry); retry_active = active_seconds(retry)
            if max(0.0, retry_active / target - 1.0) < initial_error:
                os.replace(retry, raw)
                actual, active = retry_duration, retry_active
            else:
                retry.unlink(missing_ok=True)
        fitted_valid = False
        if fitted.exists():
            info = sf.info(fitted)
            fitted_valid = (info.samplerate == 24_000
                            and float(item["target"]) - .002 <= info.frames / info.samplerate <= float(item.get("room", target)) + .002)
            if not fitted_valid:
                fitted.unlink(missing_ok=True)
        metrics = fit_audio(raw, fitted, float(item["target"]), anchors=item.get("source_runs"), room=item.get("room")) if not fitted_valid else {
            "active_duration": round(active, 4), "active_fill_percent": round(active / target * 100, 2),
            "padding_ms": 0.0, "phrase_count": 1, "stretch_percent": round(max(0, active / target - 1) * 100, 2),
        }
        print(json.dumps({"progress": (index + 1) / max(1, len(items)), "index": index,
                          "cue_index": int(item.get("cue_index", index)),
                          "raw_duration": round(actual, 4), **metrics, "attempts": attempts}), flush=True)
        if engine.mode != "preview":
            with timed("deliberate_pauses_between_lines"):
                time.sleep(settings.dub_gpu_line_cooldown_seconds)
    finish()


def finish() -> None:
    report_timers()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def get_ready() -> None:
    """Everything that can be done without the graphics card."""
    sys.path.insert(0, str(settings.indextts_repo))
    import indextts.infer_v2_5  # noqa: F401
    model_dir = settings.indextts_model_dir
    for name in ("gpt.pth", "codec.pth", "s2mel.pth", "hf_cache/w2v-bert-2.0/model.safetensors",
                 "hf_cache/bigvgan/bigvgan_generator.pt"):
        with open(model_dir / name, "rb", buffering=0) as handle:
            while handle.read(16 * 1024 * 1024):
                pass


RUSHED = 12.0                  # percent a take may be sped up before it is worth trying again
FASTEST_SPEECH = 9.0           # syllables a second; a take quicker than this lost some of its words


def slot_for(item: dict) -> float:
    """The time to aim for: the line's own, or what its words normally need when silence follows."""
    target = float(item["target"])
    return min(float(item.get("room", target)), max(target, mandarin.predicted_seconds(item["text"])))


def better_take(text: str, first: dict, second: dict) -> bool:
    """Whether the second take needs clearly less speeding up and still says the whole line."""
    whole = float(second["active_duration"]) >= mandarin.syllables(text) / FASTEST_SPEECH
    return whole and float(second["stretch_percent"]) < float(first["stretch_percent"]) - 3


def voice_together(engine: IndexTTSEngine, items: list[dict]) -> None:
    """Voice groups of lines on the graphics card while the processor fits the finished ones."""
    from app.services.fast_voice import GroupVoice
    pool, waiting, finished, group = ThreadPoolExecutor(max_workers=4), [], 0, None
    first_takes: dict[int, dict] = {}
    share = .85 if settings.dub_second_take_rushed else 1.0      # of the progress; the rest is for second takes

    def fit(item: dict) -> dict:
        raw = Path(item["raw"])
        return {**fit_audio(raw, Path(item["fitted"]), float(item["target"]), anchors=item.get("source_runs"), room=item.get("room")),
                "raw_duration": round(duration(raw), 4)}

    def report(everything: bool = False) -> None:
        nonlocal finished
        while waiting and (everything or waiting[0][1].done()):
            item, result = waiting.pop(0)
            metrics = result.result(); finished += 1
            first_takes[int(item["cue_index"])] = metrics
            print(json.dumps({"progress": share * finished / max(1, len(items)), "index": finished - 1,
                              "cue_index": int(item["cue_index"]), **metrics, "attempts": 1}), flush=True)

    def done(item: dict, _factor: float) -> None:
        waiting.append((item, pool.submit(fit, item)))
        report()

    missing = []
    for item in items:
        if Path(item["raw"]).exists():
            done(item, 1.0)                      # voiced before the job was paused
        else:
            missing.append(item)
    if missing:
        model = engine._load()
        with timed("lines_voiced_together"):
            group = GroupVoice(model)
            left = group.synthesize(missing, missing[0]["language"], done)
        for item in left:
            with timed("lines_voiced_one_by_one"):
                engine.synthesize(item["text"], Path(item["reference"]), Path(item["raw"]), slot_for(item),
                                  item.get("emotion_vector"), float(item["emotion_strength"]),
                                  Path(item["emotion_audio"]) if item.get("emotion_audio") else None, item["language"])
            done(item, 1.0)
    with timed("waiting_for_the_last_lines_to_be_fitted"):
        report(everything=True)
    if not settings.dub_second_take_rushed:
        return

    rushed = [{**item, **{name: str(Path(item[name]).with_name(Path(item[name]).stem + ".second.wav")) for name in ("raw", "fitted")}}
              for item in items if float(first_takes[int(item["cue_index"])]["stretch_percent"]) > RUSHED]
    if not rushed:
        return
    originals, tried = {int(item["cue_index"]): item for item in items}, 0

    def tell(index: int, metrics: dict, result: str) -> None:
        nonlocal tried
        tried += 1
        print(json.dumps({"progress": share + (1 - share) * tried / len(rushed), "index": tried - 1, "cue_index": index,
                          **metrics, "attempts": 2, "second_take": result, "rushed_lines": len(rushed)}), flush=True)

    def choose(second: dict, _factor: float) -> None:
        index = int(second["cue_index"]); kept = originals[index]; first = first_takes[index]; metrics = fit(second)
        better = better_take(second["text"], first, metrics)
        for name in ("raw", "fitted"):
            if better:
                os.replace(second[name], kept[name])
            else:
                Path(second[name]).unlink(missing_ok=True)
        tell(index, metrics if better else first, "used" if better else "not better")

    group = group or GroupVoice(engine._load())
    with timed("second_takes_of_rushed_lines"):
        for item in group.synthesize(rushed, rushed[0]["language"], choose):     # could not be voiced again
            tell(int(item["cue_index"]), first_takes[int(item["cue_index"])], "not better")


def duration(path: Path) -> float:
    return max(0.01, sf.info(path).duration)


if __name__ == "__main__":
    main()

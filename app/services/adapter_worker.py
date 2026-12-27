from __future__ import annotations

"""Two-pass scene translation and cue adaptation using local Hy-MT2."""

import argparse
import difflib
import json
import os
import math
import re
import time
from pathlib import Path

from app.config import settings
from app.services import mandarin
from app.services.llm_json import DIALOGUE, REQUESTS, StructuredOutputError, array_of, ask_json, count_request, number
from app.services.worker_profile import mark, report_timers, timed


# Words per VOICED second of our TTS engines, measured on core-v1 baseline-3 (p50 over
# 52 fr / 30 es / 10 en takes). The old universal 2.65 over-predicted French by ~40 %.
MEASURED_RATES = {"fr": 3.7, "es": 3.5, "en": 2.65}


def speaking_rate() -> float:
    if not settings.adapter_language_rates:
        return 2.65
    from app.services.languages import iso2
    return MEASURED_RATES.get(iso2(TARGET)[:2], 3.0)


def predicted_seconds(text: str) -> float:
    if mandarin.is_mandarin(TARGET):
        return mandarin.predicted_seconds(text)
    words = len(re.findall(r"[\w']+", text))
    return max(0.35, words / speaking_rate() + text.count(",") * 0.08 + text.count(".") * 0.1)


def hard_line(cue: dict) -> bool:
    if cue.get("_skip_adaptation"):
        return False
    target = max(0.3, float(cue["end"]) - float(cue["start"]))
    ratio = predicted_seconds(cue.get("faithful_translation") or cue.get("literal_translation")
                              or cue.get("english", "")) / target
    return bool(cue.get("force_adaptation")) or ratio > 1.06 or not cue.get("translation_was_supplied", True)


def protected_names(text: str) -> set[str]:
    common = {"The", "A", "An", "In", "On", "At", "To", "From", "He", "She", "It",
              "We", "They", "I", "You", "This", "That", "What", "How", "Why", "Ready"}
    return {name for name in re.findall(r"\b[A-Z][A-Za-z'-]+\b", text) if name not in common}


def syllable_count(text: str) -> int:
    if mandarin.is_mandarin(TARGET):
        return max(1, mandarin.syllables(text))
    groups = re.findall(r"[aeiouy]+", text.lower())
    return max(1, len(groups))


def rhythm_score(text: str, cue: dict | None = None) -> float:
    cue = cue or {}
    punctuation_pauses = len(re.findall(r"[,;:—…，、；：]", text)) + text.count("...")
    expected = round(float(cue.get("source_performance", {}).get("pause_ratio", .15)) * 4)
    return max(0.0, 1.0 - abs(punctuation_pauses - expected) / 4)


def viseme_score(text: str, cue: dict | None = None) -> float:
    cue = cue or {}
    if mandarin.is_mandarin(TARGET) and cue.get("end") is not None:
        expected = max(1.0, (float(cue["end"]) - float(cue["start"])) * mandarin.NATURAL_RATE)
        return max(0.0, 1.0 - abs(syllable_count(text) - expected) / max(expected, 3.0))
    source_units = len(cue.get("words") or [])
    if not source_units:
        source_units = max(1, len(re.findall(r"\w+", cue.get("source", ""))))
    expected = max(1.0, source_units * .72)
    return max(0.0, 1.0 - abs(syllable_count(text) - expected) / max(expected, 3.0))


def choose_candidate(literal: str, candidates: list[str], target: float,
                     translation_is_target: bool, semantic: list[dict] | None = None,
                     cue: dict | None = None) -> tuple[str, float]:
    required_names = protected_names(literal)
    cue = cue or {}
    all_candidates = list(dict.fromkeys([literal, *candidates]))
    semantic = semantic or []
    judged = {int(item.get("index", -1)): item for item in semantic if isinstance(item, dict)}
    best, best_score, best_quality = literal, float("inf"), 0.0
    for index, candidate in enumerate(all_candidates):
        lexical = difflib.SequenceMatcher(None, literal.lower(), candidate.lower()).ratio()
        evidence = judged.get(index, {})
        adequacy = float(evidence.get("adequacy", lexical if translation_is_target else .72))
        terminology = float(evidence.get("terminology", 1.0))
        register = float(evidence.get("register", .8))
        missing_names = len([name for name in required_names if name.lower() not in candidate.lower()])
        duration_error = min(1.5, abs(predicted_seconds(candidate) - target) / target)
        rhythm_loss = 1 - rhythm_score(candidate, cue)
        viseme_loss = 1 - viseme_score(candidate, cue)
        mouth_visible = bool(cue.get("mouth_visible"))
        if mouth_visible:
            score = ((1 - adequacy) * .35 + duration_error * .22 + viseme_loss * .18
                     + (1 - terminology) * .12 + (1 - register) * .07 + rhythm_loss * .06)
        else:
            score = ((1 - adequacy) * .48 + duration_error * .24 + (1 - terminology) * .15
                     + (1 - register) * .08 + rhythm_loss * .05)
        score += missing_names * 1.5
        acceptable = adequacy >= .62 and terminology >= .65 and missing_names == 0
        if acceptable and score < best_score:
            best, best_score, best_quality = candidate, score, adequacy
    if not math.isfinite(best_score):
        best, best_score, best_quality = literal, .35, .75
    confidence = max(0.0, min(1.0, .55 * (1 - best_score) + .45 * best_quality))
    if translation_is_target and best == literal:
        confidence = max(confidence, 0.75)
    return best, confidence


TARGET = "English"  # set from the manifest in main(); prompts read it at call time
TARGET_LABEL = "English"  # the same language, named the way the LLM should be asked for it
SAMPLING = {"temperature": settings.translation_temperature, "top_p": settings.translation_top_p}


def judge_candidates(llm, cue: dict, faithful: str, candidates: list[str]) -> list[dict]:
    values = list(dict.fromkeys([faithful, *candidates]))
    numbered = "\n".join(f"{i}: {value}" for i, value in enumerate(values))
    prompt = f"""Judge {TARGET_LABEL} dubbing candidates against the source and faithful translation.
Score every candidate index from 0 to {len(values) - 1}. Scores are 0 to 1. Adequacy means all meaning and
facts are preserved. Penalize additions, omissions, wrong names and changed intent. Terminology covers names
and scene terms. Register covers tone and relationship. Do not prefer brevity by itself.
Source: {cue.get('source', '')}
Faithful {TARGET}: {faithful}
Candidates:
{numbered}"""
    schema = array_of({
        "type": "object",
        "properties": {"index": {"type": "integer", "enum": list(range(len(values)))},
                       "adequacy": {"type": "number"}, "terminology": {"type": "number"},
                       "register": {"type": "number"}},
        "required": ["index", "adequacy", "terminology", "register"],
    }, "scores", min_items=len(values), max_items=len(values))
    try:
        scored = ask_json(llm, prompt, schema, max_tokens=60 + 40 * len(values),
                          purpose="scoring the versions of a line", **SAMPLING)["scores"]
    except StructuredOutputError:
        return []
    return [{"index": int(item["index"]), "adequacy": number(item.get("adequacy")),
             "terminology": number(item.get("terminology")), "register": number(item.get("register"))}
            for item in scored]


def scene_batches(cues: list[dict], size: int = 12) -> list[list[int]]:
    return [list(range(start, min(len(cues), start + size))) for start in range(0, len(cues), size)]


def plausible_length(source: str, translation: str) -> bool:
    """Reject translations whose length is wildly out of proportion to the source."""
    src = len(re.findall(r"\w+", str(source))); out = len(re.findall(r"\w+", str(translation)))
    if mandarin.is_mandarin(TARGET):
        out = round(mandarin.syllables(translation) / 1.6)      # about 1.6 hanzi per English word
    if src == 0 or out == 0:
        return False
    return out <= 3 * src + 2 and out >= max(1, src // 4)


def translate_line(llm, source: str, *prompts: str) -> str:
    """Try each prompt in turn. One stubborn line must never stop a whole film."""
    schema = {"type": "object", "properties": {"translation": DIALOGUE}, "required": ["translation"]}
    for prompt in prompts:
        try:
            answer = ask_json(llm, prompt, schema, max_tokens=240, purpose="translating a line", **SAMPLING)
        except StructuredOutputError as exc:
            print(json.dumps({"warning": f"line translation failed: {exc}"}), flush=True)
            continue
        translated = " ".join(str(answer.get("translation") or "").strip().strip('"').split())
        if translated:
            return translated
    # The adaptation pass still tries this line, and translation QC flags it if it stays untranslated.
    return source


def plain_answer(text: str) -> str:
    """The first line of a free-text answer, without labels or wrapping quotes."""
    for line in str(text or "").splitlines():
        line = re.sub(r"^\s*(?:译文|翻译|中文|Translation)\s*[:：]\s*", "", line).strip()
        line = re.sub(r"^\d+\s*[:：.]\s*", "", line)
        for left, right in (('"', '"'), ("“", "”"), ("「", "」"), ("'", "'")):
            if len(line) > 2 and line.startswith(left) and line.endswith(right):
                line = line[1:-1].strip()
        if line:
            return " ".join(line.split())
    return ""


def room_for(cues: list[dict], index: int, text: str = "") -> float:
    """Seconds a line may last: its own time, plus the silence after it as far as ``text`` needs it."""
    own = max(0.3, float(cues[index]["end"]) - float(cues[index]["start"]))
    following = float(cues[index + 1]["start"]) if index + 1 < len(cues) else float("inf")
    return own + min(max(0.0, following - float(cues[index]["end"]) - 0.15), max(own * 0.45, predicted_seconds(text) - own))


def shortened(llm, source: str, translated: str, room: float) -> str:
    """A shorter wording when the voice could not say this one in time, otherwise the line unchanged.

    The model sees only this line: shown the scene, it answered the line or copied the next one.
    """
    longest = room / mandarin.FASTEST            # what fits when the voice speaks as fast as it may
    if not mandarin.is_mandarin(TARGET) or predicted_seconds(translated) <= longest:
        return translated
    now = mandarin.syllables(translated)
    size = max(2, round(room * 1.1 * mandarin.NATURAL_RATE), round(now * .55))
    if size >= now:
        return translated
    prompt = (f"Shorten this {TARGET_LABEL} sentence to about {size} Chinese characters. Keep its meaning, names and numbers. "
              f"A question stays a question. Do not answer it. Output only the shorter sentence.\n"
              f"English meaning: {source}\nSentence: {translated}")
    began = time.perf_counter()
    response = llm.create_chat_completion(messages=[{"role": "user", "content": prompt}],
                                          max_tokens=max(32, size * 4), **SAMPLING)
    count_request("shortening a line", response, time.perf_counter() - began)
    shorter = plain_answer(response["choices"][0]["message"]["content"])
    return shorter if response["choices"][0].get("finish_reason") != "length" and same_line(translated, shorter) else translated


def same_line(longer: str, shorter: str) -> bool:
    """Whether ``shorter`` still looks like the same sentence, only tighter."""
    before, after = mandarin.syllables(longer), mandarin.syllables(shorter)
    if not before * .45 <= after < before:
        return False
    if longer.rstrip("”’」』\"' ").endswith(("？", "?")) != shorter.rstrip("”’」』\"' ").endswith(("？", "?")):
        return False
    known = [char for char in shorter if "\u4e00" <= char <= "\u9fff"]
    return sum(char in longer for char in known) >= .6 * len(known)


def plain_pass(llm, cues: list[dict]) -> None:
    """Turbo: one short request per line, sized to its time, without the slow answer format.

    The scene comes first and is identical for its whole batch, so the model reads it once.
    """
    wanted = {index for index, cue in enumerate(cues)
              if not cue.get("translation_is_target", True) and str(cue.get("source") or "").strip()}
    done = 0
    for batch in scene_batches(cues):
        scene = "\n".join(str(cues[index].get("source", "")) for index in batch)
        for index in batch:
            cue = cues[index]
            cue["translation_was_supplied"] = bool(cue.get("translation_is_target", True))
            if index not in wanted:
                continue
            source = str(cue["source"])
            seconds = max(0.3, float(cue["end"]) - float(cue["start"]))
            size = max(4, round(seconds * mandarin.NATURAL_RATE * 1.15))
            natural = settings.dub_shorten_only_misfits
            limit = f" Use at most {size} Chinese characters." if mandarin.is_mandarin(TARGET) and not natural else ""
            if natural:
                limit = " It is spoken by a character: translate it, do not answer it. Keep its full meaning and add nothing."
                size = max(size, 2 * len(source.split()) + 8)
            prompt = (f"Film scene, for context only:\n{scene}\n\nTranslate the line below into natural, idiomatic "
                      f"{TARGET_LABEL} for dubbing.{limit} Output only the translation, on one line, with no explanation.\n"
                      f"Line: {source}")
            began = time.perf_counter()
            response = llm.create_chat_completion(messages=[{"role": "user", "content": prompt}],
                                                  max_tokens=max(32, size * 3), **SAMPLING)
            count_request("translating a line", response, time.perf_counter() - began)
            translated = plain_answer(response["choices"][0]["message"]["content"])
            if response["choices"][0].get("finish_reason") == "length" or not plausible_length(source, translated):
                translated = translate_line(llm, source, f"Translate to natural {TARGET_LABEL} only:\n{source}")
            cue["faithful_translation"] = translated
            if natural:
                translated = shortened(llm, source, translated, room_for(cues, index, translated))
            cue["literal_translation"] = cue["english"] = translated
            cue["translation_is_target"] = True
            cue["translation_model"] = "Hy-MT2-7B Q4 · single plain pass"
            done += 1
            print(json.dumps({"progress": done / max(1, len(wanted)), "index": index}), flush=True)


def faithful_pass(llm, cues: list[dict]) -> None:
    for batch in scene_batches(cues):
        untranslated = [index for index in batch if not cues[index].get("translation_is_target", True)]
        for index in batch:
            cue = cues[index]
            cue["translation_was_supplied"] = bool(cue.get("translation_is_target", True))
            if cue["translation_was_supplied"]:
                cue["faithful_translation"] = cue.get("literal_translation") or cue.get("english", "")
        if not untranslated:
            continue
        numbered = "\n".join(f"{index}: {cues[index].get('source', '')}" for index in batch)
        if settings.translation_per_line:
            # EXP-TRANS-001: one line per call, scene as context. Batched output occasionally
            # labels translations with the wrong line number (content shifted by one after
            # short fragments), which an id-based schema cannot detect.
            for index in untranslated:
                source = cues[index].get("source", "")
                translated = translate_line(
                    llm, source, f"""Translate ONE line of this film scene faithfully into idiomatic {TARGET_LABEL}.
Maintain names, terminology, facts, register, jokes, relationships and continuity with the scene.
Do not shorten for timing and never romanize instead of translating. Translate only line {index}; never merge neighbouring lines into it.
Scene:
{numbered}
Line {index} to translate: {source}""",
                    f"Translate to natural {TARGET_LABEL} only:\n{source}")
                cues[index]["faithful_translation"] = translated
                cues[index]["literal_translation"] = translated
                cues[index]["english"] = translated
                cues[index]["translation_is_target"] = True
                cues[index]["translation_model"] = "Hy-MT2-7B Q4 · per-line scene-context pass"
            continue
        wanted = ", ".join(str(index) for index in untranslated)
        prompt = f"""Translate this complete film scene faithfully into idiomatic {TARGET_LABEL}.
Maintain names, terminology, facts, register, jokes, relationships and continuity across lines.
Do not shorten for timing and never romanize instead of translating.
Translate each requested line separately; never merge or split lines. Requested lines: {wanted}
Scene:
{numbered}"""
        schema = array_of({
            "type": "object",
            "properties": {"line": {"type": "integer", "enum": untranslated}, "translation": DIALOGUE},
            "required": ["line", "translation"],
        }, "lines", min_items=len(untranslated), max_items=len(untranslated))
        answers: dict[int, str] = {}
        try:
            for item in ask_json(llm, prompt, schema, max_tokens=200 + 120 * len(untranslated),
                                 purpose="translating a scene", **SAMPLING)["lines"]:
                answers.setdefault(int(item["line"]), str(item.get("translation") or ""))
        except StructuredOutputError:
            pass
        for index in untranslated:
            translated = answers.get(index)
            if translated and not plausible_length(cues[index].get("source", ""), translated):
                # A sentence attached to a two-word line (or the reverse) is content
                # drifting between neighbouring lines: translate this line on its own.
                translated = None
            if not translated:
                source = cues[index].get("source", "")
                translated = translate_line(llm, source, f"Translate to natural {TARGET_LABEL} only:\n{source}")
            translated = " ".join(str(translated).strip().strip('"').split())
            cues[index]["faithful_translation"] = translated
            cues[index]["literal_translation"] = translated
            cues[index]["english"] = translated
            cues[index]["translation_is_target"] = True
            cues[index]["translation_model"] = "Hy-MT2-7B Q4 · scene-faithful pass"


def adaptation_pass(llm, cues: list[dict], output: Path) -> None:
    difficult = [index for index, cue in enumerate(cues) if hard_line(cue)]
    for position, index in enumerate(difficult):
        cue = cues[index]
        faithful = cue.get("faithful_translation") or cue.get("literal_translation") or cue.get("english", "")
        target = max(0.3, float(cue["end"]) - float(cue["start"]))
        context = cues[max(0, index - 5):min(len(cues), index + 6)]
        context_text = "\n".join(
            f"{offset + max(0, index - 5)}: {item.get('faithful_translation') or item.get('english', '')}"
            for offset, item in enumerate(context)
        )
        previous_stretch = float(cue.get("qc", {}).get("stretch_percent") or 0.0)
        previous_fill = float(cue.get("qc", {}).get("active_fill_percent") or 100.0)
        too_short = bool(cue.get("too_short"))
        timing_limit = 5.0 if cue.get("mouth_visible") else 8.0
        urgency = (f"A previous spoken take was {previous_stretch:.1f}% too long; the shorter choice must be "
                   "materially shorter. " if previous_stretch > timing_limit else "")
        if too_short:
            urgency = (f"A previous spoken take filled only {previous_fill:.0f}% of the actor's speaking time. "
                       "Every version must be FULL length: keep every clause, aside, repetition and emphasis of "
                       "the faithful translation, and make the 'natural' and 'rhythmic' versions at least as long "
                       "as it. Do not compress. ")
        length_hint = (f"about {max(1, round(target * mandarin.NATURAL_RATE))} Chinese characters"
                       if mandarin.is_mandarin(TARGET) else f"roughly {max(1, round(target * speaking_rate()))} words")
        prompt = f"""Adapt one already-translated film line for dubbing. Do not translate it again.
Produce six distinct versions: natural, shorter, lip_compatible, rhythmic, literal_short, idiomatic_short.
All values must be idiomatic {TARGET_LABEL}, never transliteration. Preserve meaning, names, facts and register.
{urgency}Target spoken duration: {target:.2f} seconds, {length_hint}.
Mouth clearly visible: {bool(cue.get('mouth_visible'))}. Match vowel/syllable rhythm more closely when true.
Faithful {TARGET} translation: {faithful}
Scene context:
{context_text}"""
        names = ("natural", "shorter", "lip_compatible", "rhythmic", "literal_short", "idiomatic_short")
        try:
            versions = ask_json(llm, prompt, {
                "type": "object", "properties": {name: DIALOGUE for name in names},
                "required": list(names)}, max_tokens=640 if mandarin.is_mandarin(TARGET) else 320,
                purpose="writing versions of a line", **SAMPLING)
        except StructuredOutputError:
            versions = {}
        candidates = list(dict.fromkeys(
            " ".join(str(versions[name]).split()) for name in names
            if isinstance(versions.get(name), str) and versions[name].strip()))
        semantic = judge_candidates(llm, cue, faithful, candidates)
        selected, confidence = choose_candidate(faithful, candidates, target, True,
                                                 semantic=semantic, cue=cue)
        if previous_stretch > timing_limit:
            required_names = protected_names(faithful)
            judged = {int(item.get("index", -1)): item for item in semantic if isinstance(item, dict)}
            shorter = []
            for candidate_index, candidate in enumerate(candidates, 1):
                evidence = judged.get(candidate_index, {})
                adequacy = float(evidence.get("adequacy", 0.0))
                terminology = float(evidence.get("terminology", 0.0))
                if (predicted_seconds(candidate) < predicted_seconds(faithful) * 0.88
                        and adequacy >= .65 and terminology >= .65
                        and all(name.lower() in candidate.lower() for name in required_names)):
                    duration_fit = 1 - min(1.0, abs(predicted_seconds(candidate) - target) / target)
                    shorter.append((.65 * adequacy + .2 * terminology + .15 * duration_fit, candidate))
            if shorter:
                selected = max(shorter)[1]
                confidence = max(confidence, 0.7)
        if too_short:
            required_names = protected_names(faithful)
            judged = {int(item.get("index", -1)): item for item in semantic if isinstance(item, dict)}
            fuller = []
            for candidate_index, candidate in enumerate([faithful, *candidates]):
                evidence = judged.get(candidate_index, {})
                adequacy = float(evidence.get("adequacy", 1.0 if candidate_index == 0 else 0.0))
                if adequacy >= .65 and all(name.lower() in candidate.lower() for name in required_names):
                    fuller.append((predicted_seconds(candidate), adequacy, candidate))
            if fuller:
                # Longest adequate phrasing; the faithful translation is always a candidate.
                selected = max(fuller)[2]
                confidence = max(confidence, 0.7)
        cue["translation_candidates"] = candidates
        cue["candidate_semantic_scores"] = semantic
        cue["adaptation_scoring"] = "semantic + terminology + duration + rhythm + viseme"
        cue["adapted_dialogue"] = selected; cue["english"] = selected
        cue["adaptation_confidence"] = round(confidence, 3)
        cue["adaptation_attempts"] = 1 + len(candidates)
        cue["adaptation_model"] = "Hy-MT2-7B Q4 · duration pass"
        cue["force_adaptation"] = False
        cue["too_short"] = False
        output.write_text(json.dumps(cues, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"progress": (position + 1) / max(1, len(difficult)), "index": index,
                          "difficult": len(difficult)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text(encoding="utf-8")); cues = spec["cues"]
    global TARGET, TARGET_LABEL
    TARGET = str(spec.get("target_language") or "English")
    TARGET_LABEL = mandarin.prompt_label(TARGET)
    from llama_cpp import Llama
    gpu_layers = settings.dub_llama_gpu_layers
    llm = Llama(model_path=spec["model"], n_ctx=8192, n_batch=512, n_threads=10, seed=int(os.getenv("DUB_SEED", "1247")),
                n_threads_batch=12, n_gpu_layers=gpu_layers, verbose=False,
                **({"flash_attn": True} if settings.dub_plain_translation else {}))
    mark("model loaded")
    with timed("translating_every_line"):
        (plain_pass if settings.dub_plain_translation else faithful_pass)(llm, cues)
    if settings.dub_fit_wording:
        with timed("fitting_lines_to_their_time"):
            adaptation_pass(llm, cues, args.output)
    report_timers()
    mark("requests", requests=REQUESTS)
    for cue in cues:
        cue.setdefault("faithful_translation", cue.get("literal_translation") or cue.get("english", ""))
        cue.setdefault("adapted_dialogue", cue.get("english", ""))
        cue.setdefault("adaptation_confidence", 0.9); cue.setdefault("adaptation_attempts", 1)
    args.output.write_text(json.dumps(cues, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"progress": 1.0, "complete": True}), flush=True)


if __name__ == "__main__":
    main()

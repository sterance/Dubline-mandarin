from __future__ import annotations

"""Turbo voicing for IndexTTS-2.5: shortcuts inside the model, and many Mandarin lines at once.

The model spends most of its time on one small step after another, with the graphics card
half idle.  Running a group of lines through those steps together costs little more than one.
"""

from pathlib import Path
from typing import Callable

import numpy as np

from app.config import settings
from app.services import mandarin
from app.services.worker_profile import mark

RATE = 22_050
FRAMES_PER_CODE = 1.72 * 256 / RATE        # seconds of sound per decoded frame, as the model lays it out
PAUSE = 0.2                                # between the parts of a very long line


def tune(model) -> None:
    """Apply the shortcuts that work whether lines are voiced one by one or together."""
    import torch

    cfm, vocoder, load = model.s2mel.models["cfm"], model.bigvgan, model._load_and_cut_audio
    refine = cfm.inference
    device = str(model.device).split(":")[0]

    def lighter():
        return torch.autocast(device, dtype=torch.bfloat16, enabled=settings.dub_voice_half_precision)

    def quick_refine(mu, x_lens, prompt, style, f0, n_timesteps, temperature=1.0, inference_cfg_rate=0.5):
        with lighter():
            return refine(mu, x_lens, prompt, style, f0, settings.dub_voice_steps, temperature=temperature,
                          inference_cfg_rate=settings.dub_voice_guidance).float()

    def quick_load(path, seconds, *args, **kwargs):
        return load(path, min(seconds, settings.dub_voice_reference_seconds), *args, **kwargs)

    cfm.inference = quick_refine
    model._load_and_cut_audio = quick_load
    if settings.dub_voice_half_precision:
        speak = vocoder.forward

        def quick_speak(values):
            with lighter():
                return speak(values).float()
        vocoder.forward = quick_speak


def groups(sizes: list[int], limit: int) -> list[list[int]]:
    """Lines of similar length together: a group takes as long as its longest line."""
    order = sorted(range(len(sizes)), key=lambda index: sizes[index])
    return [order[start:start + limit] for start in range(0, len(order), limit)]


def fitted_factor(natural_seconds: float, target_seconds: float) -> float:
    """Speaking speed that fills the slot. The length is known before any sound is made,
    so nothing has to be guessed and no second take is needed."""
    return min(mandarin.SLOWEST, max(mandarin.FASTEST, target_seconds / max(0.1, natural_seconds)))


def longest_answer(text: str) -> int:
    """Codes to allow for one part, so a voice that never stops cannot hold up its group."""
    return min(1500, round((mandarin.syllables(text) / 2 + 3.0) * 25))      # 25 codes make one second


class CardMemory:
    """Keeps the work inside the graphics card's own memory.

    Windows raises no error when the card is full: it quietly moves the rest to ordinary memory, and
    everything becomes many times slower. With a limit at what is really free, PyTorch first gives up
    its leftovers and then says that the work does not fit, so that it can be made smaller.
    """

    def __init__(self, device):
        self.card = str(device).startswith("cuda")

    def keep_within(self) -> None:
        """Drop the leftovers of earlier work, and allow what is free now: other programs use the card too."""
        if self.card:
            import torch
            torch.cuda.empty_cache()
            room = torch.cuda.memory_reserved() + torch.cuda.mem_get_info()[0]
            torch.cuda.set_per_process_memory_fraction(min(1.0, room / torch.cuda.get_device_properties(0).total_memory))

    def no_limit(self) -> None:
        if self.card:
            import torch
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(1.0)


class GroupVoice:
    def __init__(self, model):
        self.model = model
        self.memory = CardMemory(model.device)
        self.too_much = float("inf")             # lines × length of the smallest group that did not fit
        self.split = self.overflowed = 0         # how often that happened, for the performance log
        self.voices: dict[str, dict] = {}
        self.deliveries: dict[str, tuple] = {}

    # --- what the voice sounds like: worked out once per character ----------------
    def _embedding(self, audio_16k):
        inputs = self.model.extract_features(audio_16k, sampling_rate=16000, return_tensors="pt")
        return self.model.get_emb(inputs["input_features"].to(self.model.device),
                                  inputs["attention_mask"].to(self.model.device))

    def _tone(self, embedding):
        import torch
        length = torch.tensor([embedding.shape[-1]], device=embedding.device)
        with torch.amp.autocast(embedding.device.type, enabled=self.model.dtype is not None, dtype=self.model.dtype):
            return self.model.gpt.get_emovec(embedding, length)

    def voice(self, path: str) -> dict:
        import torch
        import torchaudio
        if path not in self.voices:
            model = self.model
            audio, rate = model._load_and_cut_audio(path, 15)
            audio_16k = torchaudio.transforms.Resample(rate, 16000)(audio)
            embedding = self._embedding(audio_16k)
            mel = model.mel_fn(torchaudio.transforms.Resample(rate, RATE)(audio).to(embedding.device).float())
            bands = torchaudio.compliance.kaldi.fbank(audio_16k.to(mel.device), num_mel_bins=80, dither=0,
                                                      sample_frequency=16000)
            style = model.campplus_model((bands - bands.mean(dim=0, keepdim=True)).unsqueeze(0))
            prompt = model.s2mel.models["length_regulator"](
                embedding, ylens=torch.LongTensor([mel.size(2)]).to(mel.device), n_quantizers=3, f0=None)[0]
            self.voices[path] = {"style": style, "prompt": prompt, "mel": mel, "tone": self._tone(embedding)}
        return self.voices[path]

    def delivery(self, item: dict, voice: dict):
        """The emotion for one line, mixed the way the model's own single-line code does it."""
        import torch
        strength = float(item.get("emotion_strength", 1.0))
        vector, audio = item.get("emotion_vector"), item.get("emotion_audio")
        if vector is not None:
            from indextts.infer_v2_5 import find_most_similar_cosine
            weights = torch.tensor([int(value * min(1.0, max(0.0, strength)) * 10000) / 10000 for value in vector],
                                   device=self.model.device)
            nearest = [find_most_similar_cosine(voice["style"], table) for table in self.model.spk_matrix]
            table = torch.cat([rows[index].unsqueeze(0) for index, rows in zip(nearest, self.model.emo_matrix)], 0)
            return (weights.unsqueeze(1) * table).sum(0).unsqueeze(0) + (1 - weights.sum()) * voice["tone"]
        if audio:
            samples, _ = self.model._load_and_cut_audio(str(audio), 15, False, sr=16000)
            return voice["tone"] + strength * (self._tone(self._embedding(samples)) - voice["tone"])
        return voice["tone"]

    # --- text ---------------------------------------------------------------------
    def parts(self, text: str, language: str) -> list:
        """Token rows for one line; more than one only when the line is very long."""
        import re
        import torch
        from indextts.infer_v2_5 import apply_pronunciation_annotations
        process, prefix = self.model.text_process, f"<|{language.lower()}|> "
        text = process.clean_pattern.sub(lambda found: process.char_rep_map[found.group()], text)
        text = apply_pronunciation_annotations(process.normalize(text).lower())
        text = re.sub(r"<\|([^|]+)\|>", lambda found: f"<|{found.group(1).upper()}|>", text)
        return [torch.IntTensor(self.model.tokenizer.encode(prefix + part, allowed_special="all"))
                for part in self.model.split_text_by_tokens(text, 120, prefix)]

    # --- speech -------------------------------------------------------------------
    def codes(self, rows: list[dict], language: str) -> list:
        """Speech codes for each row, or None where the voice did not finish cleanly."""
        import torch
        from indextts.utils.tokenizer import lang_to_token
        model, device = self.model, self.model.device
        longest = max(len(row["tokens"]) for row in rows) + 1
        tokens = torch.full((len(rows), longest), model.gpt.stop_text_token, dtype=torch.int32, device=device)
        for index, row in enumerate(rows):
            tokens[index, :len(row["tokens"])] = row["tokens"].to(device)
        styles = torch.cat([row["voice"]["style"] for row in rows]).unsqueeze(1)
        with torch.amp.autocast(tokens.device.type, enabled=model.dtype is not None, dtype=model.dtype):
            produced, _ = model.gpt.inference_speech(
                styles, tokens, torch.LongTensor([lang_to_token(language)] * len(rows)).to(device),
                emo_vec=torch.cat([row["delivery"] for row in rows]), campplus_embedding=styles,
                do_sample=True, top_p=0.8, top_k=30, temperature=0.8, length_penalty=0.0, repetition_penalty=10.0,
                num_return_sequences=1, num_beams=settings.dub_voice_beams,
                max_generate_length=max(row["limit"] for row in rows))
        results = []
        for row in produced:
            stops = (row == model.stop_mel_token).nonzero()
            length = int(stops[0]) if len(stops) else 0
            results.append(row[:length].unsqueeze(0) if length >= 4 else None)
        return results

    def sound(self, codes, voice: dict, factor: float):
        import torch
        model = self.model
        length = torch.LongTensor([max(1, int(codes.shape[1] * 1.72 * factor))]).to(model.device)
        shaped = model.s2mel.models["length_regulator"](codes, ylens=length, n_quantizers=3, f0=None)[0]
        joined = torch.cat([voice["prompt"], shaped], dim=1)
        mel = model.s2mel.models["cfm"].inference(joined, torch.LongTensor([joined.size(1)]).to(model.device),
                                                  voice["mel"], voice["style"], None, settings.dub_voice_steps,
                                                  inference_cfg_rate=settings.dub_voice_guidance)
        wave = model.bigvgan(mel[:, :, voice["mel"].size(-1):].float()).squeeze()
        return torch.clamp(wave, -1.0, 1.0).float().cpu().numpy()

    def _anyway(self, work: Callable):
        """Do something that cannot be made smaller, even if it is slow because the card is full."""
        import torch
        try:
            return work()
        except torch.cuda.OutOfMemoryError:
            pass                                 # retried outside, where the failed attempt's memory is released
        self.overflowed += 1
        self.memory.no_limit()
        try:
            return work()
        finally:
            self.memory.keep_within()

    def fitting(self, rows: list[dict]) -> int:
        """How many of these rows to voice together, going by the groups that did not fit so far."""
        count, longest = min(len(rows), settings.dub_voice_batch), max(row["limit"] for row in rows)
        while count > 1 and count * longest >= self.too_much:
            count -= 1
        return count

    def _speak(self, rows: list[dict], language: str, again: bool = True) -> None:
        """Fill in row["codes"]; a group that does not fit in memory is split."""
        import torch
        produced = None
        if len(rows) == 1:
            produced = self._anyway(lambda: self.codes(rows, language))
        else:
            try:
                produced = self.codes(rows, language)
            except torch.cuda.OutOfMemoryError:
                pass                             # as above: split only once its memory is released
        if produced is None:
            self.split += 1
            self.too_much = min(self.too_much, len(rows) * max(row["limit"] for row in rows))
            self.memory.keep_within()
            middle = len(rows) // 2
            self._speak(rows[:middle], language, again); self._speak(rows[middle:], language, again)
            return
        for row, codes in zip(rows, produced):
            row["codes"] = codes
        failed = [row for row in rows if row["codes"] is None]
        if failed and again:
            self._speak(failed, language, again=False)

    def synthesize(self, items: list[dict], language: str, done: Callable[[dict, float], None]) -> list[dict]:
        """Voice ``items`` into their ``raw`` files. Returns the few this method could not voice."""
        try:
            return self._synthesize(items, language, done)
        finally:
            self.memory.no_limit()
            mark("voicing memory", groups_split=self.split, steps_too_big_for_the_card=self.overflowed)

    def _synthesize(self, items: list[dict], language: str, done: Callable[[dict, float], None]) -> list[dict]:
        import soundfile as sf
        import torch
        unfinished = []
        with torch.inference_mode():
            for members in groups([mandarin.syllables(item["text"]) for item in items], settings.dub_voice_batch):
                self.memory.keep_within()
                rows = []
                for index in members:
                    voice = self._anyway(lambda: self.voice(str(items[index]["reference"])))
                    delivery = self._anyway(lambda: self.delivery(items[index], voice))
                    rows += [{"item": index, "tokens": tokens, "voice": voice, "delivery": delivery,
                              "limit": longest_answer(items[index]["text"])}
                             for tokens in self.parts(items[index]["text"], language)]
                left = rows
                while left:
                    count = self.fitting(left)
                    self._speak(left[:count], language)
                    left = left[count:]
                for index in members:
                    item, own = items[index], [row for row in rows if row["item"] == index]
                    if not own or any(row["codes"] is None for row in own):
                        unfinished.append(item)
                        continue
                    decoded = [self._anyway(lambda: self.model.semantic_codec.decode(row["codes"])) for row in own]
                    pauses = PAUSE * (len(own) - 1)
                    natural = sum(value.shape[1] for value in decoded) * FRAMES_PER_CODE
                    # A line that needs more than its slot may use the silence after it, at normal speed.
                    slot = min(float(item.get("room", item["target"])), max(float(item["target"]), natural + pauses))
                    factor = fitted_factor(natural, max(0.1, slot - pauses))
                    pieces = []
                    for value, row in zip(decoded, own):
                        pieces += [np.zeros(round(PAUSE * RATE), np.float32)] if pieces else []
                        pieces.append(self._anyway(lambda: self.sound(value, row["voice"], factor)))
                    raw = Path(item["raw"])
                    raw.parent.mkdir(parents=True, exist_ok=True)
                    partial = raw.with_name(raw.stem + ".partial.wav")
                    sf.write(partial, np.concatenate(pieces), RATE, subtype="PCM_16")
                    partial.replace(raw)
                    done(item, factor)
        return unfinished

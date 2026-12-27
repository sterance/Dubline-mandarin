"""Voicing stays inside the graphics card's memory: tested with a made-up card that holds so many lines of a length."""

import json
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from app.config import settings
from app.services.fast_voice import CardMemory, GroupVoice, longest_answer


class Tensor:
    """Stands in for the memory that a failed attempt was using."""


@pytest.fixture
def voice(monkeypatch):
    monkeypatch.setattr(settings, "dub_voice_batch", 8)
    group = GroupVoice(SimpleNamespace(device="cpu", semantic_codec=SimpleNamespace(decode=lambda codes: np.zeros((1, 50)))))
    group.tried, group.limited, group.holds, held = [], True, float("inf"), []

    def codes(rows, language):
        assert all(ref() is None for ref in held), "the failed attempt still holds its memory"
        size = len(rows) * max(row["limit"] for row in rows)
        group.tried.append((len(rows), size <= group.holds))
        memory = Tensor(); held.append(weakref.ref(memory))
        if group.limited and size > group.holds:
            raise torch.cuda.OutOfMemoryError("full")
        return [np.ones((1, 5))] * len(rows)
    monkeypatch.setattr(group, "codes", codes)
    monkeypatch.setattr(group, "voice", lambda path: {})
    monkeypatch.setattr(group, "delivery", lambda item, voice: None)
    monkeypatch.setattr(group, "parts", lambda text, language: [text])
    monkeypatch.setattr(group, "sound", lambda codes, voice, factor: np.zeros(2205, np.float32))
    monkeypatch.setattr(group.memory, "keep_within", lambda: setattr(group, "limited", True))
    monkeypatch.setattr(group.memory, "no_limit", lambda: setattr(group, "limited", False))
    return group


def lines(folder, count, words=6):
    return [{"cue_index": n, "text": "水" * words, "target": 1.0, "reference": "someone.wav", "raw": str(folder / f"{words}-{n}.wav")}
            for n in range(count)]


def test_a_group_that_does_not_fit_is_split_and_later_ones_start_smaller(tmp_path, voice, capsys):
    voice.holds, done = 5 * longest_answer("水" * 6), []
    assert voice.synthesize(lines(tmp_path, 32), "zh", lambda item, factor: done.append(item["cue_index"])) == []
    assert sorted(done) == list(range(32))
    # Eight did not fit. From then on seven are tried, then six, and only what fits after that.
    assert voice.tried[:3] == [(8, False), (4, True), (4, True)]
    assert [size for size, fits in voice.tried if not fits] == [8, 7, 6] and voice.tried[-2:] == [(5, True), (3, True)]
    assert json.loads(capsys.readouterr().out)["groups_split"] == 3 and voice.overflowed == 0


def test_longer_lines_get_smaller_groups(voice):
    voice.too_much = 8 * longest_answer("水" * 10)
    rows = lambda words: [{"limit": longest_answer("水" * words)}] * 20                 # noqa: E731
    sizes = [voice.fitting(rows(words)) for words in (5, 10, 30, 60)]
    assert sizes[0] == 8 and sizes == sorted(sizes, reverse=True) and sizes[-1] < 4


def test_groups_stay_whole_while_everything_fits(tmp_path, voice):
    voice.synthesize(lines(tmp_path, 20), "zh", lambda *_: None)
    assert voice.tried == [(8, True), (8, True), (4, True)] and voice.split == 0


def test_a_single_line_is_voiced_even_when_the_card_is_too_full(tmp_path, voice):
    voice.holds, done = 1, []
    assert voice.synthesize(lines(tmp_path, 3), "zh", lambda item, factor: done.append(item)) == []
    assert len(done) == 3 and voice.overflowed == 3 and not voice.limited


def test_other_errors_are_not_hidden(tmp_path, voice, monkeypatch):
    monkeypatch.setattr(voice, "codes", lambda rows, language: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        voice.synthesize(lines(tmp_path, 3), "zh", lambda *_: None)
    assert not voice.limited


def test_the_limit_is_what_is_really_free(monkeypatch):
    calls, limits, card = [], [], 12_000
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("released"))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 7_000)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (3_500, card))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=card))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", limits.append)
    CardMemory("cuda:0").keep_within()
    assert calls == ["released"] and limits == [pytest.approx(10_500 / 12_000)]
    CardMemory("cuda").no_limit()
    assert limits[-1] == 1.0
    CardMemory("cpu").keep_within(); CardMemory("cpu").no_limit()
    assert len(limits) == 2

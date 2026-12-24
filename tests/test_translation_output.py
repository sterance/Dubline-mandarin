import json
import re

import pytest

from app.services import adapter_worker
from app.services.llm_json import DIALOGUE


class Model:
    """Replies with the given texts in turn, as if each had been cut off or finished."""
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def create_chat_completion(self, messages, **_):
        self.prompts.append(messages[0]["content"])
        text, finish = self.replies.pop(0)
        return {"choices": [{"message": {"content": text}, "finish_reason": finish}]}


RUNAWAY = ('{"translation": "我叫它小雪。” } （注：保留昵称。））））））', "length")


def good(text):
    return json.dumps({"translation": text}, ensure_ascii=False), "stop"


@pytest.fixture(autouse=True)
def into_chinese(monkeypatch):
    monkeypatch.setattr(adapter_worker, "TARGET", "Chinese")
    monkeypatch.setattr(adapter_worker.settings, "translation_per_line", True)


def cues():
    return [{"source": text, "english": text, "translation_is_target": False, "start": i, "end": i + 1}
            for i, text in enumerate(["I call the kitten Snowy.", "Good name."])]


def test_dialogue_cannot_contain_a_false_ending():
    for text in ("我叫它小雪。”}", "我叫它小雪。” （注：昵称）", "我叫它小雪。\n说明", "“小雪”"):
        assert not re.search(DIALOGUE["pattern"], text), text
    for text in ("我叫它‘小雪’。", "它叫小雪，对吧？", "It's called Snowy…", "¿Cómo se llama?"):
        assert re.search(DIALOGUE["pattern"], text), text


def test_a_line_that_runs_on_is_retried_without_the_scene():
    lines = cues()
    model = Model(RUNAWAY, RUNAWAY, good("我叫它小雪。"), good("好名字。"))
    adapter_worker.faithful_pass(model, lines)
    assert [line["faithful_translation"] for line in lines] == ["我叫它小雪。", "好名字。"]
    assert "Scene:" in model.prompts[0] and "Scene:" not in model.prompts[2]


def test_one_impossible_line_does_not_stop_the_film():
    lines = cues()
    adapter_worker.faithful_pass(Model(*[RUNAWAY] * 4, good("好名字。")), lines)
    assert lines[0]["faithful_translation"] == lines[0]["source"]      # left for adaptation and QC
    assert adapter_worker.hard_line(lines[0])
    assert lines[1]["faithful_translation"] == "好名字。"

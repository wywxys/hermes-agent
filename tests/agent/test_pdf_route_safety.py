"""PDF ``file`` parts are replaced by a marker only on routes known not to take them; history is never mutated."""

import copy
from unittest.mock import patch

import pytest

from agent import audio_eviction_policy as aep
from agent import media_input

PDF = {"type": "file", "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,JVBERi0="}}


def _history():
    return [
        {"role": "user", "content": [{"type": "text", "text": "read this"}, PDF]},
        {"role": "assistant", "content": "ok"},
        {"role": "tool", "tool_call_id": "c", "content": {"_multimodal": True, "text_summary": "s", "content": [PDF]}},
    ]


class _Agent:
    provider, model, requested_provider, api_mode, session_id = "custom:aicore-xl", "claude-x", "custom:aicore-xl", "chat_completions", "s"


def test_strip_pdf_parts_replaces_with_marker_without_mutating():
    msgs = _history()
    snapshot = copy.deepcopy(msgs)
    out, n = aep.strip_pdf_parts(msgs)
    assert n == 2 and msgs == snapshot
    assert out[0]["content"][1] == {"type": "text", "text": "[document omitted: this model does not take PDF file input; file report.pdf]"}
    assert out[2]["content"]["content"][0]["type"] == "text" and out[1] is msgs[1]


def test_non_pdf_file_part_is_kept():
    other = {"type": "file", "file": {"filename": "a.txt", "file_data": "data:text/plain;base64,QQ=="}}
    msgs = [{"role": "user", "content": [other]}]
    assert aep.strip_pdf_parts(msgs) == (msgs, 0)


@pytest.mark.parametrize("verdict,stripped", [(False, True), (True, False), (None, False)])
def test_prepare_audio_for_route_honours_supports_pdf(verdict, stripped):
    msgs = _history()
    snapshot = copy.deepcopy(msgs)
    with patch.object(media_input, "lookup_supports_pdf", return_value=verdict), \
            patch("hermes_cli.config.load_config_readonly", return_value={}):
        sent = aep.prepare_audio_for_route(_Agent(), msgs)
    assert msgs == snapshot
    assert (sent[0]["content"][1]["type"] == "text") is stripped
    if not stripped:
        assert sent is msgs


def test_lookup_supports_pdf_uses_endpoint_capability():
    with patch("agent.image_routing._custom_endpoint_capability", return_value=False) as cap:
        assert media_input.lookup_supports_pdf("custom:aicore-xl", "claude-x", {}) is False
    assert cap.call_args.args[3] == "supports_pdf"

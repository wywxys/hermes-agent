"""Custom-provider ``/v1/models`` capability discovery (vision/audio/video/reasoning efforts)."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from agent import image_routing, media_input, model_metadata, model_metadata_http, reasoning_effort

BASE = "http://127.0.0.1:9/v1"

PAYLOAD = {"data": [
    {"id": "omni", "architecture": {"input_modalities": ["Text", "IMAGE", "audio", "video", "pdf"]},
     "capabilities": {"vision": True, "audio": True, "video": True, "pdf": False,
                      "reasoning_efforts": ["none", "minimal", "low", "medium", "high", "bogus", 3]}},
    {"id": "textonly", "architecture": {"input_modalities": ["text"]}},
    {"id": "caps-win", "architecture": {"input_modalities": ["text", "image"]}, "capabilities": {"vision": False}},
    {"id": "bare", "name": "Bare"},
    {"id": "junk", "architecture": {"input_modalities": "image"}, "capabilities": {"vision": "yes", "reasoning_efforts": "low"}},
    {"id": "flat", "input": ["text", "image"], "reasoning": {"supported_efforts": ["low", "high"]}},
]}


@pytest.fixture(autouse=True)
def _clean_cache():
    model_metadata._endpoint_model_metadata_cache.clear()
    model_metadata._endpoint_model_metadata_cache_time.clear()
    yield
    model_metadata._endpoint_model_metadata_cache.clear()
    model_metadata._endpoint_model_metadata_cache_time.clear()


@pytest.fixture
def fetched():
    """Seed the endpoint cache through the real parser; any HTTP attempt fails the test."""
    parsed = model_metadata._parse_models_payload(PAYLOAD)
    with patch.object(model_metadata, "fetch_endpoint_model_metadata", return_value=parsed) as fetch:
        yield fetch


def test_parse_modalities_and_capabilities():
    parsed = model_metadata._parse_models_payload(PAYLOAD)
    omni = parsed["omni"]
    assert omni["input_modalities"] == ("text", "image", "audio", "video", "pdf")
    assert (omni["supports_vision"], omni["supports_audio"], omni["supports_video"]) == (True, True, True)
    assert omni["reasoning_efforts"] == ("none", "minimal", "low", "medium", "high")
    text = parsed["textonly"]
    assert (text["supports_vision"], text["supports_audio"], text["supports_video"]) == (False, False, False)
    assert parsed["caps-win"]["supports_vision"] is False  # strict bool beats the modality list
    flat = parsed["flat"]
    assert flat["supports_vision"] is True and flat["reasoning_efforts"] == ("low", "high")


def test_malformed_or_missing_fields_degrade_to_none():
    parsed = model_metadata._parse_models_payload(PAYLOAD)
    for key in ("bare", "junk"):
        assert not {"supports_vision", "supports_audio", "supports_video", "reasoning_efforts", "input_modalities"} & parsed[key].keys()
    with patch.object(model_metadata, "fetch_endpoint_model_metadata", return_value=parsed):
        assert model_metadata.get_endpoint_model_capabilities("bare", BASE) is None
        assert model_metadata.get_endpoint_model_capabilities("junk", BASE) is None
        assert model_metadata.get_endpoint_model_capabilities("unknown", BASE) is None
    with patch.object(model_metadata, "fetch_endpoint_model_metadata", side_effect=RuntimeError("boom")):
        assert model_metadata.get_endpoint_model_capabilities("omni", BASE) is None


def test_lookup_guards(fetched):
    assert model_metadata.get_endpoint_model_capabilities("omni", "") is None
    assert model_metadata.get_endpoint_model_capabilities("", BASE) is None
    assert model_metadata.get_endpoint_model_capabilities("omni", "https://openrouter.ai/api/v1") is None
    fetched.assert_not_called()
    caps = model_metadata.get_endpoint_model_capabilities("OMNI", BASE)
    assert caps["supports_audio"] is True and caps["reasoning_efforts"][-1] == "high"
    with model_metadata_http.offline():
        assert model_metadata.get_endpoint_model_capabilities("omni", BASE) is None


def test_lookup_tolerates_disk_memo_lists():
    with patch.object(model_metadata, "fetch_endpoint_model_metadata",
                      return_value={"m": {"input_modalities": ["text", "image"], "supports_vision": True}}):
        assert model_metadata.get_endpoint_model_capabilities("m", BASE) == {
            "input_modalities": ("text", "image"), "supports_vision": True}


def _cfg(default="omni", **model):
    return {"model": {"provider": "custom", "base_url": BASE, "default": default, **model}}


def test_vision_fallback_and_config_override(fetched):
    assert image_routing._lookup_supports_vision("custom", "omni", _cfg()) is True
    assert image_routing._lookup_supports_vision("custom", "textonly", _cfg()) is False
    assert image_routing._lookup_supports_vision("custom", "bare", _cfg()) is None
    assert image_routing._lookup_supports_vision("custom", "omni", _cfg(supports_vision=False)) is False
    assert image_routing._lookup_supports_vision("custom", "textonly", _cfg("textonly", supports_vision=True)) is True
    assert image_routing.decide_image_input_mode("custom", "omni", _cfg()) == "native"


def test_audio_video_fallback_and_config_override(fetched):
    assert media_input.lookup_supports_audio("custom", "omni", _cfg()) is True
    assert media_input.lookup_supports_video("custom", "omni", _cfg()) is True
    assert media_input.lookup_supports_audio("custom", "textonly", _cfg()) is False
    assert media_input.lookup_supports_audio("custom", "omni", _cfg(supports_audio=False)) is False
    assert media_input.lookup_supports_video("custom", "omni", _cfg(supports_video=False)) is False
    assert media_input.lookup_supports_audio("custom", "textonly", _cfg("textonly", supports_audio=True)) is True


def test_non_custom_provider_never_probes_endpoint(fetched):
    assert image_routing._custom_endpoint_capability("openrouter", "omni", _cfg(), "supports_vision") is None
    assert image_routing._custom_endpoint_capability("custom", "omni", {}, "supports_vision") is None
    fetched.assert_not_called()


def test_reasoning_efforts_endpoint_below_config(fetched):
    assert reasoning_effort.explicit_route_efforts("custom", "omni", BASE) == ("none", "minimal", "low", "medium", "high")
    assert reasoning_effort.explicit_route_efforts("custom", "bare", BASE) == ()
    assert reasoning_effort.explicit_route_efforts("openai", "omni", BASE) == ()
    cfg = {"providers": {"gw": {"base_url": BASE, "models": {"omni": {"reasoning_efforts": ["low"]}}}}}
    assert reasoning_effort.explicit_route_efforts("custom", "omni", BASE, cfg) == ("none", "low")
    assert reasoning_effort.route_supported_efforts("custom", "omni", "chat_completions", BASE)[-1] == "high"


def test_local_endpoint_http_parse_without_disk_cache(monkeypatch):
    """Real fetch path against a faked transport: 127.0.0.1 is parsed and never written to the disk memo."""
    import contextlib

    class Resp:
        status_code = 200
        def raise_for_status(self): pass
        def read(self): pass
        def json(self): return PAYLOAD

    @contextlib.contextmanager
    def fake_stream(*a, **k):
        yield Resp()

    puts = []
    monkeypatch.setattr(model_metadata.model_metadata_http, "stream", fake_stream)
    monkeypatch.setattr(model_metadata, "detect_local_server_type", lambda *a, **k: None)
    monkeypatch.setattr(model_metadata, "_endpoint_disk_cache_put", lambda *a, **k: puts.append(a))
    monkeypatch.setattr(model_metadata, "_endpoint_disk_cache_get", lambda *a, **k: puts.append(("get",)))
    caps = model_metadata.get_endpoint_model_capabilities("omni", "http://127.0.0.1:4321/v1")
    assert caps["supports_vision"] is True and caps["input_modalities"][0] == "text"
    assert puts == []


def test_supports_pdf_extraction():
    payload = {"data": [
        {"id": "gemini", "architecture": {"input_modalities": ["text", "image", "pdf"]}},
        {"id": "claude", "architecture": {"input_modalities": ["text", "image"]}},
        {"id": "caps-win", "architecture": {"input_modalities": ["text", "pdf"]}, "capabilities": {"pdf": False}},
        {"id": "caps-only", "capabilities": {"pdf": True}},
        {"id": "junk", "capabilities": {"pdf": "yes"}},
        {"id": "bare"},
    ]}
    parsed = model_metadata._parse_models_payload(payload)
    assert parsed["gemini"]["supports_pdf"] is True
    assert parsed["claude"]["supports_pdf"] is False
    assert parsed["caps-win"]["supports_pdf"] is False
    assert parsed["caps-only"]["supports_pdf"] is True
    assert "supports_pdf" not in parsed["junk"] and "supports_pdf" not in parsed["bare"]
    with patch.object(model_metadata, "fetch_endpoint_model_metadata", return_value=parsed):
        assert model_metadata.get_endpoint_model_capabilities("gemini", BASE)["supports_pdf"] is True
        assert model_metadata.get_endpoint_model_capabilities("claude", BASE)["supports_pdf"] is False

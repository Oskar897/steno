"""Model downloads are checked against pinned checksums (small fake files, no network)."""

from __future__ import annotations

import hashlib
import io
import logging
import tarfile
from pathlib import Path

import pytest

from steno import asr, integrity, segmentation, speakers

PAYLOAD = b"not a real model, just some bytes" * 100
SHA = hashlib.sha256(PAYLOAD).hexdigest()


class FakeResponse(io.BytesIO):
    """What ``urllib.request.urlopen`` returns, enough for the download code."""

    def __init__(self, data: bytes):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def serve(monkeypatch, module, data: bytes) -> list[str]:
    seen: list[str] = []

    def fake_urlopen(url, *a, **kw):
        seen.append(getattr(url, "full_url", url))
        return FakeResponse(data)

    monkeypatch.setattr(module.urllib.request, "urlopen", fake_urlopen)
    return seen


# --------------------------------------------------------------------------- helper


def test_verify_sha256_accepts_a_match_and_deletes_a_mismatch(tmp_path):
    f = tmp_path / "m.bin"
    f.write_bytes(PAYLOAD)
    integrity.verify_sha256(f, SHA.upper(), "test file")  # case does not matter
    assert f.exists()
    with pytest.raises(integrity.IntegrityError, match="integrity check"):
        integrity.verify_sha256(f, "0" * 64, "test file")
    assert not f.exists()


def test_verify_sha256_without_a_pin_warns_and_accepts(tmp_path, caplog):
    f = tmp_path / "m.bin"
    f.write_bytes(PAYLOAD)
    with caplog.at_level(logging.WARNING, logger="steno.integrity"):
        integrity.verify_sha256(f, None, "your own model")
    assert f.exists() and "your own model" in caplog.text


# --------------------------------------------------------------------------- speaker model


def test_speaker_model_with_the_right_checksum_is_installed(tmp_path, monkeypatch):
    monkeypatch.setitem(speakers.MODEL_SHA256, "fake.onnx", SHA)
    seen = serve(monkeypatch, speakers, PAYLOAD)
    dest = tmp_path / "models" / "fake.onnx"
    dest.parent.mkdir()
    assert speakers.download_model("fake.onnx", dest) == dest
    assert dest.read_bytes() == PAYLOAD and not dest.with_name("fake.onnx.part").exists()
    assert seen == [speakers.MODEL_URL_BASE + "fake.onnx"]


def test_speaker_model_with_a_wrong_checksum_is_deleted_and_refused(tmp_path, monkeypatch):
    monkeypatch.setitem(speakers.MODEL_SHA256, "fake.onnx", SHA)
    serve(monkeypatch, speakers, PAYLOAD + b"tampered")
    dest = tmp_path / "fake.onnx"
    with pytest.raises(speakers.SpeakerError, match="integrity check"):
        speakers.download_model("fake.onnx", dest)
    assert not dest.exists() and not dest.with_name("fake.onnx.part").exists()


def test_speaker_model_without_a_pin_still_installs(tmp_path, monkeypatch, caplog):
    serve(monkeypatch, speakers, PAYLOAD)
    dest = tmp_path / "mine.onnx"
    with caplog.at_level(logging.WARNING, logger="steno.integrity"):
        speakers.download_model("mine.onnx", dest)
    assert dest.read_bytes() == PAYLOAD and "mine.onnx" in caplog.text


def test_every_pinned_speaker_checksum_is_a_sha256_of_a_known_model():
    assert speakers.MODEL_SHA256
    assert speakers.SpeakerError and all(
        len(h) == 64 and int(h, 16) >= 0 and name.endswith(".onnx")
        for name, h in speakers.MODEL_SHA256.items())


# --------------------------------------------------------------------------- segmentation


def fake_archive() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
        for name in ("model.onnx", "LICENSE"):
            info = tarfile.TarInfo(f"{segmentation.SEG_DIRNAME}/{name}")
            info.size = len(PAYLOAD)
            tar.addfile(info, io.BytesIO(PAYLOAD))
    return buf.getvalue()


def test_segmentation_archive_is_checked_before_it_is_unpacked(tmp_path, monkeypatch):
    archive = fake_archive()
    monkeypatch.setattr(segmentation, "SEG_SHA256", hashlib.sha256(archive).hexdigest())
    serve(monkeypatch, segmentation, archive)
    model = segmentation.ensure_model(tmp_path / "seg")
    assert model.read_bytes() == PAYLOAD


def test_segmentation_archive_with_a_wrong_checksum_unpacks_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(segmentation, "SEG_SHA256", "f" * 64)
    serve(monkeypatch, segmentation, fake_archive())
    with pytest.raises(segmentation.SegmentationError, match="integrity check"):
        segmentation.ensure_model(tmp_path / "seg")
    assert list((tmp_path / "seg").iterdir()) == []


# --------------------------------------------------------------------------- ASR models


def test_default_asr_models_are_pinned_to_a_commit():
    from steno.config import AsrConfig, PostConfig, RefineConfig

    ids = {AsrConfig().model, AsrConfig().english_model, RefineConfig().model,
           RefineConfig().fallback_model, RefineConfig().english_model,
           PostConfig().asr_model, PostConfig().english_model}
    for model_id in ids:
        rev = asr.pinned_revision(model_id)
        assert rev and len(rev) == 40 and int(rev, 16) >= 0, model_id
    assert asr.pinned_revision("someone/own-model") is None


def test_whisper_download_uses_the_pinned_commit_but_a_local_folder_does_not(
        tmp_path, monkeypatch):
    import faster_whisper

    calls: list[dict] = []

    class FakeModel:
        def __init__(self, source, **kw):
            calls.append({"source": source, **kw})

    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeModel)
    monkeypatch.setattr(faster_whisper, "BatchedInferencePipeline", lambda m: m)

    asr.WhisperTranscriber("KBLab/kb-whisper-small").load()
    assert calls[-1]["source"] == "KBLab/kb-whisper-small"
    assert calls[-1]["revision"] == asr.PINNED_REVISIONS["KBLab/kb-whisper-small"]

    asr.WhisperTranscriber("someone/own-model").load()
    assert calls[-1]["revision"] is None

    local: Path = Path(asr.paths.models_dir()) / "KBLab_kb-whisper-small"
    local.mkdir(parents=True)
    (local / "model.bin").write_bytes(b"x")  # already on disk: used as is
    asr.WhisperTranscriber("KBLab/kb-whisper-small").load()
    assert calls[-1]["source"] == str(local) and calls[-1]["revision"] is None

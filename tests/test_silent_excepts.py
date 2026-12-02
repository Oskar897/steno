"""Failures that used to be swallowed without a trace now leave a line in the log."""

from __future__ import annotations

import logging
from types import SimpleNamespace

from steno import audio


class BrokenPyAudio:
    def get_host_api_info_by_type(self, kind):
        raise OSError("no WASAPI here")

    def get_default_input_device_info(self):
        raise OSError("no input device")


def test_default_input_index_logs_why_it_found_nothing(caplog):
    with caplog.at_level(logging.DEBUG, logger="steno.audio"):
        assert audio._default_input_index(BrokenPyAudio(), SimpleNamespace(paWASAPI=13)) is None
    assert "No WASAPI default input device" in caplog.text and "no WASAPI here" in caplog.text
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "no input device" in warnings[0].getMessage()


def test_default_input_index_still_falls_back_to_the_generic_device(caplog):
    class NoWasapi(BrokenPyAudio):
        def get_default_input_device_info(self):
            return {"index": 3}

    with caplog.at_level(logging.DEBUG, logger="steno.audio"):
        assert audio._default_input_index(NoWasapi(), SimpleNamespace(paWASAPI=13)) == 3
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

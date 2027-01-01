"""Tests for the sinks' routing, the one decision the pump and the replay share.

The property under test is the one the stall watchdog's timing makes hard to see from
a whole session: frames the depacketizer produces while the audio input is being
given up have no pipe left to go to, and they are counted rather than vanished --
audio that never reached FFmpeg has to be a number the close-path report can name.
"""

from __future__ import annotations

import io

import pytest

from ezviz_stream_bridge.pipes import _Sinks
from ezviz_stream_bridge.rtp import AacHbrDepacketizer, adts_frame

_SSRC = b"\x55\x66\x77\x88"  # the sentinel the session tests' packets carry


def _audio_packet(unit: bytes, *, payload_type: int = 104) -> bytes:
    """One AAC-hbr packet as this camera sends it: RTP header, AU header section, Unit.

    The single-Unit shape 0x1408 implies -- a 16-bit AU-headers-length and one 13-bit
    size beside a 3-bit index -- rather than the general builder, because these tests
    are about what the sinks do with such a packet and not about how one is assembled.
    """
    section = (16).to_bytes(2, "big") + (len(unit) << 3).to_bytes(2, "big")
    header = bytes([0x80, 0x80 | payload_type]) + (0xB3A3).to_bytes(2, "big")
    return header + (0).to_bytes(4, "big") + _SSRC + section + unit


def test_frames_parsed_while_the_watchdog_gives_audio_up_are_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The give-up can land between the parse and the write, and that costs frames.

    `owns_audio` checks the input is there, the write reads the bound reference, and
    the whole Access Unit parse runs in between -- so a watchdog dropping the
    reference in that window leaves frames with no pipe to go to. They belong in a
    count, not on the floor: the session folds them into the audio it reports as
    never having reached FFmpeg.
    """
    audio = io.BytesIO()
    sinks = _Sinks(
        video=io.BytesIO(),
        depacketizer=None,
        audio=audio,
        audio_depacketizer=AacHbrDepacketizer(payload_type=104),
    )
    parse = sinks.audio_depacketizer.feed

    def parse_then_give_up(body: bytes) -> bytes:
        frames = parse(body)
        sinks.give_up_audio()  # the watchdog, between the parse and the write
        return frames

    monkeypatch.setattr(sinks.audio_depacketizer, "feed", parse_then_give_up)

    unit = bytes(8)
    sinks.feed(_audio_packet(unit))  # must not raise, and must not write either

    assert sinks.audio is None, "the give-up took the input"
    assert audio.closed
    assert sinks.dropped_audio_bytes == len(adts_frame(unit)), (
        "frames with no pipe left are counted, not vanished"
    )


def test_frames_the_pipe_takes_are_not_counted_as_dropped() -> None:
    """The counter is the give-up race's alone: an input still open writes, not counts."""
    audio = io.BytesIO()
    sinks = _Sinks(
        video=io.BytesIO(),
        depacketizer=None,
        audio=audio,
        audio_depacketizer=AacHbrDepacketizer(payload_type=104),
    )

    unit = bytes(8)
    sinks.feed(_audio_packet(unit))

    assert audio.getvalue() == adts_frame(unit)
    assert sinks.dropped_audio_bytes == 0

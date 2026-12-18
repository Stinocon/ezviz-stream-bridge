"""Tests for the stream head the VTM handshake carries.

The head is the one place a camera that never repeats its parameter sets in-band still
has them, so the tests pin the three honest outcomes: decoded and validated sets,
decoded but unusable, and not decodable at all.
"""

from __future__ import annotations

import base64

from ezviz_stream_bridge import streamhead

# Real HEVC parameter sets, out of libx265 for a 160x90 picture, as in test_hevc.py:
# the validator keeps only units that read as what they claim to be.
HEVC_VPS = bytes.fromhex("40010c01ffff01600000030090000003000003001e959809")
HEVC_SPS = bytes.fromhex(
    "42010101600000030090000003000003001ea0142061f265959a4932bc05a020000003002000000300a1"
)
HEVC_PPS = bytes.fromhex("4401c172b46240")

# An H.264 SPS a decoder would accept the shape of (NAL 7, baseline profile) and its PPS
# (NAL 8) -- the same classification bar the RTP path applies.
H264_SPS = b"\x67\x42\x00\x1e\x95\xa8\xc0\x4b\x20"
H264_PPS = b"\x68\xee\x31\x12"


def _annex_b(*units: bytes) -> bytes:
    return b"".join(b"\x00\x00\x00\x01" + unit for unit in units)


def test_a_base64_head_is_decoded() -> None:
    raw = _annex_b(H264_SPS, H264_PPS)

    assert streamhead.decode(base64.b64encode(raw).decode("ascii")) == raw


def test_a_head_that_is_not_base64_is_refused() -> None:
    assert streamhead.decode("the camera says: hello") is None


def test_an_empty_head_is_none() -> None:
    assert streamhead.decode(None) is None
    assert streamhead.decode("") is None


def test_h264_sets_are_read() -> None:
    sets = streamhead.parameter_sets(_annex_b(H264_SPS, H264_PPS))

    assert sets is not None
    assert sets.codec == "h264"
    assert sets.vps == ()
    assert sets.sps == (H264_SPS,)
    assert sets.pps == (H264_PPS,)


def test_hevc_sets_are_read() -> None:
    sets = streamhead.parameter_sets(_annex_b(HEVC_VPS, HEVC_SPS, HEVC_PPS))

    assert sets is not None
    assert sets.codec == "hevc"
    assert sets.vps == (HEVC_VPS,)
    assert sets.sps == (HEVC_SPS,)
    assert sets.pps == (HEVC_PPS,)


def test_hevc_sets_that_do_not_read_are_refused() -> None:
    broken_sps = HEVC_SPS[:2] + bytes((i * 151 + 89) & 0xFF for i in range(len(HEVC_SPS) - 2))

    assert streamhead.parameter_sets(_annex_b(HEVC_VPS, broken_sps, HEVC_PPS)) is None


def test_slices_without_sets_are_refused() -> None:
    slice_only = b"\x41\x9a\x22\x33"

    assert streamhead.parameter_sets(_annex_b(slice_only)) is None


def test_a_head_without_start_codes_is_refused() -> None:
    assert streamhead.parameter_sets(b"\x67\x42\x00\x1e\x95\xa8") is None


def test_h264_sets_without_a_pps_are_refused() -> None:
    assert streamhead.parameter_sets(_annex_b(H264_SPS)) is None


def test_sets_survive_extra_units_around_them() -> None:
    """A head may carry more than its parameter sets; only the sets are kept."""

    sets = streamhead.parameter_sets(_annex_b(b"\x41\x9a\x22", H264_SPS, b"\x41\x9b\x44", H264_PPS))

    assert sets is not None
    assert sets.sps == (H264_SPS,)
    assert sets.pps == (H264_PPS,)


def test_read_reports_what_the_handshake_carried() -> None:
    raw = _annex_b(H264_SPS, H264_PPS)

    assert streamhead.read(base64.b64encode(raw).decode("ascii")) is not None
    assert streamhead.read(None) is None
    assert streamhead.read("") is None
    assert streamhead.read("not base64 at all!") is None

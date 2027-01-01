"""Tests for the stream head the VTM handshake carries.

The head is the one place a camera that never repeats its parameter sets in-band still
has them, so the tests pin the three honest outcomes: decoded and validated sets,
decoded but unusable, and not decodable at all.
"""

from __future__ import annotations

import base64
import time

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


def test_sets_wrapped_in_a_hikvision_head_are_found() -> None:
    """The shape the cloud actually sends: an IMKH structure with the units inside it.

    Measured on a CPD5 doorphone: 40 base64-decoded bytes starting with the IMKH magic,
    no Annex-B start code anywhere, and the units are embedded at an offset the
    structure does not declare. The reader scans for where they start -- a byte that
    names an H.264 SPS with a real profile, then the PPS after it.
    """
    info = bytes.fromhex("494d4b48") + bytes.fromhex(
        "0101000002000001012001 10803e0000007d0000".replace(" ", "")
    )
    blob = info + H264_SPS + H264_PPS

    sets = streamhead.parameter_sets(blob)

    assert sets is not None
    assert sets.codec == "h264"
    assert sets.sps == (H264_SPS,)
    assert sets.pps == (H264_PPS,)


def test_an_embedded_scan_still_refuses_sets_that_do_not_read() -> None:
    info = bytes.fromhex("494d4b48") + b"\x00" * 20

    assert streamhead.parameter_sets(info + b"\x67\xff\x00\x1e\x95" + b"\x68\xee\x31\x12") is None


def test_an_h264_sps_that_does_not_read_is_not_a_set() -> None:
    """PS-02: the profile byte was the whole bar, and one encrypted body in sixteen
    still clears it. A set whose fields do not read is refused on both paths the
    head is read by -- the Annex-B one and the embedded scan."""
    scrambled = H264_SPS[:2] + bytes((i * 151 + 89) & 0xFF for i in range(len(H264_SPS) - 2))

    assert streamhead.parameter_sets(_annex_b(scrambled, H264_PPS)) is None
    assert streamhead.parameter_sets(_annex_b(H264_SPS, b"\x68\x00\x00\x00")) is None


def test_an_embedded_h264_sps_that_does_not_read_is_refused() -> None:
    """PS-02 in the IMKH structure: the scan starts the sets where a clear SPS header
    with a real profile byte sits, and a body behind it that does not read is not the
    set the structure carries."""
    info = bytes.fromhex("494d4b48") + b"\x00" * 20
    scrambled = H264_SPS[:2] + bytes((i * 151 + 89) & 0xFF for i in range(len(H264_SPS) - 2))

    assert streamhead.parameter_sets(info + scrambled + H264_PPS) is None


def test_a_head_larger_than_the_bound_is_refused() -> None:
    """HEAD-02: the head is untrusted input no protocol bounds, and the reader used to
    decode and scan all of it. A head no camera sends is refused rather than parsed --
    the same None the rest of this module answers everything unusable with."""
    within = base64.b64encode(b"\x41" * (64 * 1024)).decode("ascii")
    assert streamhead.decode(within) == b"\x41" * (64 * 1024)

    oversized = base64.b64encode(b"\x41" * (64 * 1024 + 1)).decode("ascii")
    assert streamhead.decode(oversized) is None
    assert streamhead.read(oversized) is None
    # Refused before the decode even runs, for a text no bounded head can come from.
    assert streamhead.decode("A" * 200_000) is None


def test_a_head_full_of_pps_shaped_bytes_is_bounded() -> None:
    """F5: the embedded-set scan used to re-parse a growing prefix per candidate
    position -- O(n^2) over an untrusted head. Candidate attempts are capped now;
    this head must answer quickly and refuse."""
    sps_header = b"\x67\x42"  # type 7 + a real profile byte, so the scan engages
    head = sps_header + b"\x68" * 4000 + b"\x00" * 100
    started = time.monotonic()
    assert streamhead.parameter_sets(head) is None
    assert time.monotonic() - started < 5.0

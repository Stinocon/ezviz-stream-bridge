"""The stream head the VTM handshake carries, decoded and validated.

The StreamInfoRsp the cloud answers ``start()`` with has a ``streamhead`` field: the
codec header -- H.264 SPS/PPS, HEVC VPS/SPS/PPS -- the camera's stream opened with, out
of band. A camera whose stream never repeats its parameter sets in-band cannot be
served from the payload at all: measured on a CPD5 doorphone, twenty-five seconds of
MPEG-PS packets without one readable set, and FFmpeg's probe dying with ``dimensions
not set`` while the stream itself was healthy. The handshake is the only other place
the sets exist, and every session gets one.

pyezvizapi decodes the field as text (utf-8, ``errors="replace"``), so the bytes
survive only if the cloud encodes them itself -- it sends base64. Everything here is
defensive about that: what does not decode and validate is reported, never guessed.
"""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass

from .h264 import pps_problem, sps_problem
from .hevc import sets_problem, unit_problem
from .rtp import _H264_PROFILES, H264, HEVC, detect_codec

# H.264's parameter-set NAL types: the header byte's low five bits.
_H264_SPS_TYPE = 7
_H264_PPS_TYPE = 8
# HEVC's, in the first byte's bits 1..6.
_HEVC_VPS_TYPE = 32
_HEVC_SPS_TYPE = 33
_HEVC_PPS_TYPE = 34

_START_CODE = b"\x00\x00\x00\x01"
_SHORT_START_CODE = b"\x00\x00\x01"
# A NAL unit shorter than this carries no type byte and a body: not a parameter set.
_MIN_NAL_BYTES = 2

# The largest head this module will read (HEAD-02): a codec header is tens of bytes,
# and anything past this is not a head -- it is input no camera framed that the scans
# below would still walk byte by byte, charged to every join's start-up.
_MAX_HEAD_BYTES = 64 * 1024
# Candidate PPS starts tried from the end of an embedded head before giving up:
# bounds the parse count on a head full of PPS-shaped bytes (F5).
_MAX_EMBEDDED_ATTEMPTS = 8
# The base64 that much head comes to, padded: a text longer than this cannot decode to
# a head the byte bound still admits, and refusing it up front keeps the decode's own
# allocation from growing with whatever the handshake carried.
_MAX_HEAD_CHARS = _MAX_HEAD_BYTES * 4 // 3 + 4


@dataclass(frozen=True)
class HeadSets:
    """Complete parameter sets a stream head carried, in Annex-B NAL units."""

    codec: str
    vps: tuple[bytes, ...]
    sps: tuple[bytes, ...]
    pps: tuple[bytes, ...]

    @property
    def complete(self) -> bool:
        if self.codec == H264:
            return bool(self.sps and self.pps)
        return bool(self.vps and self.sps and self.pps)

    def as_annex_b(self) -> bytes:
        return b"".join(
            _START_CODE + unit for group in (self.vps, self.sps, self.pps) for unit in group
        )


def decode(text: str | None) -> bytes | None:
    """The base64 the cloud sends, as bytes; None when the head is not base64.

    ``validate`` is the point: a field that is raw binary went through pyezvizapi's
    utf-8 replacement and is already lost, and guessing an encoding for it would hand
    FFmpeg sets no camera ever sent. So is the size cap (HEAD-02): the head is
    untrusted input with no length the protocol declares, and a head no camera sends
    is refused rather than parsed.
    """
    if not text:
        return None
    if len(text) > _MAX_HEAD_CHARS:
        return None
    try:
        data = base64.b64decode(text.strip(), validate=True)
    except (binascii.Error, ValueError):
        return None
    if len(data) > _MAX_HEAD_BYTES:
        return None
    return data or None


def _nal_units(data: bytes) -> list[bytes]:
    """The Annex-B NAL units a head carries, in order, without their start codes.

    Both start-code spellings appear in the wild (three and four bytes), and a unit may
    also end on the trailing zeros the next one's start code begins with. Splitting on
    the three-byte code and stripping trailing zeros reads both spellings and drops
    nothing a decoder would have wanted.
    """
    units: list[bytes] = []
    position = 0
    while position < len(data):
        start = data.find(_SHORT_START_CODE, position)
        if start < 0:
            break
        end = data.find(_SHORT_START_CODE, start + 3)
        unit_end = len(data) if end < 0 else end
        unit = data[start + 3 : unit_end].rstrip(b"\x00")
        if unit:
            units.append(unit)
        position = unit_end
    return units


def _embedded_sets(data: bytes) -> HeadSets | None:
    """The units inside a Hikvision head structure, scanned for -- the only honest reader.

    The head some clouds send (measured on a CPD5 doorphone) is not Annex-B: it is a
    structure that starts with the IMKH magic, declares no offsets, and carries the
    codec's parameter sets embedded at a position nothing in it names. A byte that
    reads as an H.264 SPS header with a real profile, followed by one that reads as a
    PPS, is where they start; the SPS runs to the PPS, and the PPS to the end of the
    head -- the last thing the structure carries. The bar stays the decoder's: a
    header that names no real profile is refused, not guessed from -- and so is a
    body behind one that does not read as the set it claims (`h264.py`), because a
    clear header is exactly what a camera with Video Encryption on still sends.
    """
    sps_at = -1
    for position in range(len(data) - 1):
        if (
            data[position] & 0x80 == 0
            and data[position] & 0x1F == _H264_SPS_TYPE
            and data[position + 1] in _H264_PROFILES
        ):
            sps_at = position
            break
    if sps_at < 0:
        return None
    # The PPS is the last thing the structure carries, so candidate PPS starts
    # are walked from the end backwards: each candidate costs one parse of a
    # bounded prefix, instead of the forward scan's re-parse of a growing
    # prefix per position -- which was O(n^2) over an untrusted head (measured
    # ~60 s at the 64 KiB bound). Attempts are capped: a head full of PPS-shaped
    # bytes must not buy a parse per byte either.
    attempts = 0
    for position in range(len(data) - 1, sps_at, -1):
        if data[position] & 0x80 == 0 and data[position] & 0x1F == _H264_PPS_TYPE:
            sps = data[sps_at:position].rstrip(b"\x00")
            pps = data[position:].rstrip(b"\x00")
            if (
                len(sps) >= _MIN_NAL_BYTES
                and len(pps) >= _MIN_NAL_BYTES
                and sps_problem(sps) is None
                and pps_problem(pps) is None
            ):
                return HeadSets(H264, (), (sps,), (pps,))
            attempts += 1
            if attempts >= _MAX_EMBEDDED_ATTEMPTS:
                break
    return None


def parameter_sets(data: bytes) -> HeadSets | None:
    """The complete, readable sets a decoded head carries, or None.

    The bar is the one the rest of the bridge already applies: an H.264 set has to
    *read* as the set it claims -- a real profile and the fields behind it (see
    ``h264.py``) -- and an HEVC set has to read as the type it claims (see
    ``hevc.py``), because a head is served to a decoder, not to a hope.
    """
    vps: list[bytes] = []
    sps: list[bytes] = []
    pps: list[bytes] = []
    hevc_groups = {_HEVC_VPS_TYPE: vps, _HEVC_SPS_TYPE: sps, _HEVC_PPS_TYPE: pps}
    hevc_kinds = {_HEVC_VPS_TYPE: "vps", _HEVC_SPS_TYPE: "sps", _HEVC_PPS_TYPE: "pps"}
    for unit in _nal_units(data):
        if len(unit) < _MIN_NAL_BYTES:
            continue
        if detect_codec(unit) == H264:
            # The profile byte was the whole bar once, and one encrypted body in
            # sixteen clears it (PS-02): the fields behind it decide from here.
            if sps_problem(unit) is None:
                sps.append(unit)
        elif unit[0] & 0x1F == _H264_PPS_TYPE:
            if pps_problem(unit) is None:
                pps.append(unit)
        else:
            kind = (unit[0] >> 1) & 0x3F
            group = hevc_groups.get(kind)
            if group is not None and unit_problem(hevc_kinds[kind], unit) is None:
                group.append(unit)
        # Anything else the head carries -- slices, SEI -- is not this function's to keep.

    if sps and pps and not vps:
        return HeadSets(H264, (), tuple(sps), tuple(pps))
    if vps and sps and pps and sets_problem(tuple(vps), tuple(sps), tuple(pps)) is None:
        return HeadSets(HEVC, tuple(vps), tuple(sps), tuple(pps))
    return _embedded_sets(data)


def read(text: str | None) -> HeadSets | None:
    """Decode and validate what the handshake carried: sets a join can open on, or None."""
    data = decode(text)
    if data is None:
        return None
    return parameter_sets(data)

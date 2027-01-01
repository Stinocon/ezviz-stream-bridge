"""Small MPEG-PS reader for caching and replaying HEVC parameter sets.

The bridge otherwise leaves program streams to FFmpeg. This reader only walks pack and PES
boundaries, then inspects video elementary-stream NAL units; it does not rewrite source packets.

A unit is kept only once it reads as the parameter set it claims to be (see `hevc.py`). The
ones that do not are counted instead, because a stream whose parameter sets are all unreadable
is the signature of a camera with video encryption on, and that is worth saying in the log.
"""

# Protocol field values below stay next to the bit tests that use them.
# ruff: noqa: PLR2004

from __future__ import annotations

from dataclasses import dataclass

from .h264 import pps_problem, sps_problem
from .hevc import sets_problem, unit_problem
from .rtp import H264, HEVC

_START = b"\x00\x00\x01"
_PACK = 0xBA
_VIDEO_MIN = 0xE0
_VIDEO_MAX = 0xEF
_MAX_PENDING = 2 * 1024 * 1024
_MAX_PARAMETER_SET = 1024 * 1024
_MAX_PARAMETER_SETS_PER_TYPE = 64
_MAX_PARAMETER_SETS_BYTES = 1024 * 1024
_PES_PACKET_LENGTH_MAX = 0xFFFF
_HEVC_TYPES = {32: "vps", 33: "sps", 34: "pps"}
_H264_SPS = 7
_H264_PPS = 8

# A pack header a session whose prefix carried none can still open a prelude with: the
# same shape the parser reads off a camera's stream (SCR zeroed, the mux rate a real
# encoder once sent). The camera's own header is preferred wherever the prefix showed
# one; this is the fallback, not the choice.
DEFAULT_PACK_HEADER = bytes.fromhex("000001ba2100010001c33367")


@dataclass(frozen=True)
class ParameterSets:
    stream_id: int
    pack_header: bytes
    vps: tuple[bytes, ...]
    sps: tuple[bytes, ...]
    pps: tuple[bytes, ...]
    # H.264 carries no VPS: what "complete" means is the codec's own. The inspector only
    # ever extracts HEVC sets, so everything built the old way keeps the default.
    codec: str = HEVC

    @property
    def complete(self) -> bool:
        if self.codec == H264:
            return bool(self.sps and self.pps)
        return bool(self.vps and self.sps and self.pps)

    def as_annex_b(self) -> bytes:
        return b"".join(
            b"\x00\x00\x00\x01" + unit
            for group in (self.vps, self.sps, self.pps)
            for unit in group
        )


def make_prelude(sets: ParameterSets) -> bytes:
    """Wrap cached Annex-B parameter sets in a timestamped video PES and valid PS pack."""
    if not sets.complete or not (_VIDEO_MIN <= sets.stream_id <= _VIDEO_MAX):
        return b""
    elementary = sets.as_annex_b()
    # PTS=0 gives FFmpeg's MPEG-TS muxer a timestamp for this parameter-only packet; without
    # one, `-c copy` fails before it reaches the first timestamped camera frame.
    packet_length = len(elementary) + 8
    # Video PES permits packet_length=0 when the elementary payload does not fit the 16-bit size.
    encoded_length = (
        packet_length.to_bytes(2, "big")
        if packet_length <= _PES_PACKET_LENGTH_MAX
        else b"\x00\x00"
    )
    pes = (
        _START
        + bytes((sets.stream_id,))
        + encoded_length
        + b"\x80\x80\x05\x21\x00\x01\x00\x01"
        + elementary
    )
    return sets.pack_header + pes


class ProgramStreamInspector:
    """Incrementally extract complete HEVC VPS/SPS/PPS NAL units from video PES packets."""

    def __init__(self) -> None:
        self._pending = bytearray()
        self._pack_header = b""
        self._video_stream_id: int | None = None
        self._elementary = bytearray()
        self._sets: dict[str, list[bytes]] = {name: [] for name in _HEVC_TYPES.values()}
        # Whether the sets kept so far open a stream together; None until they are read again.
        self._usable: bool | None = None
        self._rejected = 0
        self._rejection: str | None = None
        # H.264's sets live in the same three lists, with `_h264` naming the codec the
        # stream turned out to carry. An H.264 PPS is not accepted on its own: 0x48 is
        # also an HEVC filler-data unit, so it waits for the SPS that names it -- the
        # same rule `rtp._detect_parameter_set` applies to a prefix.
        self._h264 = False
        self._h264_pending_pps: list[bytes] = []

    @property
    def rejected(self) -> int:
        """How many parameter-set NAL units were seen and refused as unreadable."""
        return self._rejected

    @property
    def rejection(self) -> str | None:
        """Why the first refused unit was refused, naming the field; None if none was."""
        return self._rejection

    @property
    def pack_header(self) -> bytes:
        """The last pack header the stream showed; empty until one has been read."""
        return self._pack_header

    @property
    def video_stream_id(self) -> int | None:
        """The stream id the stream's video PES packets carry; None until one was read."""
        return self._video_stream_id

    def feed(self, data: bytes) -> ParameterSets | None:
        self._pending.extend(data)
        if len(self._pending) > _MAX_PENDING:
            # A malformed/incomplete PS packet must not turn inspection into unbounded buffering.
            del self._pending[:-4]
            self._elementary.clear()
        self._parse()
        return self.snapshot() if self.complete else None

    @property
    def complete(self) -> bool:
        """True once the sets that open a stream together have been seen.

        HEVC needs a VPS, an SPS and a PPS whose references resolve; H.264 has no VPS
        and no cross-reference to check here.
        """
        if not self._pack_header:
            return False
        if self._h264:
            return bool(self._sets["sps"] and self._sets["pps"])
        if not all(self._sets[name] for name in _HEVC_TYPES.values()):
            return False
        if self._usable is None:
            # Each unit already reads on its own; what is left is that the references resolve
            # -- an SPS naming a VPS that has not arrived yet is not a set to hand over.
            problem = sets_problem(self._sets["vps"], self._sets["sps"], self._sets["pps"])
            self._usable = problem is None
        return self._usable

    @property
    def codec(self) -> str:
        """The codec the inspector has named, for log lines that must name it."""
        return H264 if self._h264 else HEVC

    def snapshot(self) -> ParameterSets | None:
        if not self.complete or self._video_stream_id is None:
            return None
        return ParameterSets(
            self._video_stream_id,
            self._pack_header,
            tuple(self._sets["vps"]),
            tuple(self._sets["sps"]),
            tuple(self._sets["pps"]),
            codec=H264 if self._h264 else HEVC,
        )

    def flush(self) -> ParameterSets | None:
        """Inspect the last NAL after the input stream has ended."""
        if self._elementary:
            start = self._elementary.find(_START)
            if start >= 0:
                # The same trailing-zero rule as `_feed_elementary`: a delimiter the
                # stream ended inside is not the last unit's own bytes.
                unit = bytes(self._elementary[start + len(_START) :]).rstrip(b"\x00")
                self._inspect_nal(unit)
            self._elementary.clear()
        return self.snapshot()

    def _parse(self) -> None:  # noqa: PLR0911, PLR0912, PLR2004 - PS syntax is a bounded wire-format decision tree
        while True:
            start = self._pending.find(_START)
            if start < 0:
                if len(self._pending) > 3:
                    del self._pending[:-3]
                return
            if start:
                del self._pending[:start]
            if len(self._pending) < 4:
                return
            code = self._pending[3]
            if code == _PACK:
                if len(self._pending) < 5:
                    return
                if self._pending[4] & 0xC0 == 0x40:  # MPEG-2 pack header
                    if len(self._pending) < 14:
                        return
                    size = 14 + (self._pending[13] & 0x07)
                else:  # MPEG-1 pack header
                    size = 12
                if len(self._pending) < size:
                    return
                self._pack_header = bytes(self._pending[:size])
                del self._pending[:size]
                continue
            if code == 0xB9:  # program_end_code
                del self._pending[:4]
                continue
            if code in (0xBB, 0xBC, 0xBD, 0xBE, 0xBF) or 0xC0 <= code <= 0xFF:
                if len(self._pending) < 6:
                    return
                length = int.from_bytes(self._pending[4:6], "big")
                if length == 0:
                    # An unbounded packet ends at the next system start code, video or
                    # not -- the decryptor's walker ends one the same way. Ending a
                    # non-video one at its header instead scans inside the audio
                    # payload, where a start-code look-alike in the bytes of an AAC
                    # frame raises a PES that never existed.
                    boundary = _next_system_start(self._pending, 6)
                    if boundary < 0:
                        return
                    total = boundary
                else:
                    total = 6 + length
                if len(self._pending) < total:
                    return
                if _VIDEO_MIN <= code <= _VIDEO_MAX:
                    self._video_stream_id = code
                    payload = _pes_payload(bytes(self._pending[:total]))
                    if payload:
                        self._feed_elementary(payload)
                del self._pending[:total]
                continue
            # Other start codes have no system-layer length. Advance past the marker and keep
            # scanning; video NAL start codes are consumed only inside a PES payload above.
            del self._pending[:4]

    def _feed_elementary(self, payload: bytes) -> None:
        self._elementary.extend(payload)
        while True:
            first = self._elementary.find(_START)
            if first < 0:
                if len(self._elementary) > _MAX_PARAMETER_SET:
                    self._elementary.clear()
                return
            second = self._elementary.find(_START, first + 3)
            if second < 0:
                if first:
                    del self._elementary[:first]
                if len(self._elementary) > _MAX_PARAMETER_SET:
                    self._elementary.clear()
                return
            # A four-byte delimiter (00 00 00 01) is the three-byte one with a zero in
            # front, so the scan above finds this unit's end inside the *next* unit's
            # delimiter, and the zero it begins with rides into the unit. Those zeros
            # are the delimiter's, never the unit's (PS-01) -- and a parameter set
            # never ends in a zero byte anyway: its RBSP closes on a stop bit.
            self._inspect_nal(bytes(self._elementary[first + 3 : second]).rstrip(b"\x00"))
            del self._elementary[:second]

    def _inspect_nal(self, unit: bytes) -> None:  # noqa: PLR0912 - one unit, one bounded decision tree over two codecs
        if len(unit) < 2 or unit[0] & 0x80:
            return
        if unit[0] & 0x01 == 0 and unit[1] & 0x07 != 0:
            kind = (unit[0] >> 1) & 0x3F
            name = _HEVC_TYPES.get(kind)
            if name and len(unit) <= _MAX_PARAMETER_SET:
                problem = unit_problem(name, unit)
                if problem is not None:
                    self._rejected += 1
                    if self._rejection is None:
                        self._rejection = problem
                    return
                self._keep(name, unit)
                return
            # A unit the HEVC reading does not name falls through: an H.264 PPS (0x68)
            # passes that reading without a name, and is still one.
        # H.264 keeps its type in one byte and starts the sets with an odd byte (0x67 for
        # an SPS, 0x68 for a PPS), which the HEVC reading above refuses. The SPS branch
        # gates on the TYPE byte, not on `_detect_parameter_set`: the type byte stays
        # clear under encryption while the profile byte behind it is ciphertext, so
        # gating on the profile is what made an encrypted H.264 camera invisible here --
        # no rejection counted, no key trial, and the session engaged the HEVC decryptor
        # on an H.264 stream (F7). `h264.sps_problem` then decides whether the set
        # reads: a clear header over ciphertext is refused and counted, which is the
        # encrypted-stream signature this inspector exists to report (PS-02). A PPS
        # waits for a named codec, because 0x48 is also an HEVC filler-data unit.
        if len(unit) > _MAX_PARAMETER_SET:
            return
        if unit[0] & 0x1F == _H264_SPS:
            problem = sps_problem(unit)
            if problem is not None:
                self._rejected += 1
                if self._rejection is None:
                    self._rejection = problem
                return
            self._h264 = True
            self._keep("sps", unit)
            for pps in self._h264_pending_pps:
                self._keep("pps", pps)
            self._h264_pending_pps.clear()
        elif unit[0] & 0x1F == _H264_PPS:
            problem = pps_problem(unit)
            if problem is not None:
                if self._h264:
                    # Only once the stream has named its codec is a type-8 unit a
                    # claimed PPS rather than an HEVC filler; a claimed one that does
                    # not read is the encrypted-stream signature the counter exists
                    # for, and saying so is what `rejection` is for.
                    self._rejected += 1
                    if self._rejection is None:
                        self._rejection = problem
                return
            if self._h264:
                self._keep("pps", unit)
            elif (
                len(self._h264_pending_pps) < _MAX_PARAMETER_SETS_PER_TYPE
                and self._parameter_bytes() + len(unit) <= _MAX_PARAMETER_SETS_BYTES
            ):
                # The pending list is charged against the same byte budget the cache
                # holds (PS-03): before, its units sat outside the accounting and a
                # stream that never sent an SPS could park a megabyte here uncounted.
                self._h264_pending_pps.append(unit)

    def _parameter_bytes(self) -> int:
        """Bytes the cache and the pending H.264 PPS list hold together, against the one
        budget both draw on."""
        cached = sum(len(item) for values in self._sets.values() for item in values)
        pending = sum(len(item) for item in self._h264_pending_pps)
        return cached + pending

    def _keep(self, name: str, unit: bytes) -> None:
        """Keep one readable unit in its group, within the cache's bounds."""
        group = self._sets[name]
        cached_size = sum(len(item) for values in self._sets.values() for item in values)
        if (
            unit not in group
            and len(group) < _MAX_PARAMETER_SETS_PER_TYPE
            and cached_size + len(unit) <= _MAX_PARAMETER_SETS_BYTES
        ):
            group.append(unit)
            self._usable = None


def _pes_payload_bounds(packet: bytes) -> tuple[int, int] | None:  # noqa: PLR2004 - PES field values are protocol constants
    """The [start, end) of the elementary bytes inside an MPEG-2 or MPEG-1 PES packet.

    The same walk `_pes_payload` does, but as a splice range: the decryptor replaces
    bytes in place and needs to know where, rather than getting a copy.
    """
    if len(packet) < 6:
        return None
    position = 6
    if position >= len(packet):
        return None
    if packet[position] & 0xC0 == 0x80:
        if len(packet) < 9:
            return None
        position = 9 + packet[8]
    else:
        while position < len(packet) and packet[position] == 0xFF:
            position += 1
        if position < len(packet) and packet[position] & 0xC0 == 0x40:
            position += 2
        if position >= len(packet):
            return None
        flag = packet[position] >> 4
        if flag == 0x02:
            position += 5
        elif flag == 0x03:
            position += 10
        elif packet[position] == 0x0F:
            position += 1
    if position > len(packet):
        return None
    return position, len(packet)


def _pes_payload(packet: bytes) -> bytes:  # noqa: PLR2004 - PES field values are protocol constants
    """Return elementary bytes from an MPEG-2 or MPEG-1 PES packet."""
    bounds = _pes_payload_bounds(packet)
    if bounds is None:
        return b""
    return packet[bounds[0] : bounds[1]]


def _next_system_start(data: bytes | bytearray, offset: int) -> int:  # noqa: PLR2004 - start-code IDs are protocol constants
    """Find the next PS-layer start code, excluding Annex-B HEVC NAL delimiters."""
    position = offset
    while True:
        position = data.find(_START, position)
        if position < 0 or position + 3 >= len(data):
            return -1
        code = data[position + 3]
        if code in (0xB9, 0xBA, 0xBB, 0xBC, 0xBD, 0xBE, 0xBF) or code >= 0xC0:
            return position
        position += 3

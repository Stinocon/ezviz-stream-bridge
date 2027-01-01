"""Decrypting the video of a camera with Video Encryption on.

What the camera sends when the setting is on: the container framing (MPEG-PS packets or
RTP headers) and the codec NAL headers stay in the clear, and only the leading
`_NAL_ENCRYPTED_PREFIX` bytes of each NAL body are encrypted -- AES-128-ECB, with the
camera's media key zero-padded or truncated to 16 bytes. The key is the cloud's
`encryptkey` for the camera (see `media_key.py`), which is derived from the verification
code printed on the device. ECB with a code-derived key is the camera protocol's own
choice, not this bridge's (CRYPTO-01): the bridge decrypts what the camera encrypts and
has no say in how.

Two decryptors live here, one per transport:

- `NalBodyDecryptor` works on an elementary stream whose NAL boundaries are known from
  framing the bridge already owns (the RTP depacketizer reassembles whole NAL units), so
  it only walks the Annex-B start codes.
- `PsVideoDecryptor` works on the program stream itself: it walks pack and PES
  boundaries exactly the way `mpeg_ps.py` does, and runs the NAL decryptor over each
  video PES payload, in place. A NAL may span several PES packets; the state is kept
  across them, and audio PES packets pass through untouched.

Both decrypt, never re-frame. `NalBodyDecryptor` is length-preserving: the bytes out
are the bytes in, with the leading body blocks replaced. `PsVideoDecryptor` walks the
program stream's own packets and may re-split a video PES by up to one AES block until
the NAL it belongs to completes -- its class docstring owns that detail. What both keep
is the camera's own timestamps and framing at the packet level: FFmpeg is never told
anything changed.

The camera encrypts only whole 16-byte blocks, so a body prefix that ends mid-block is
clear from there on and is passed through: the library's own decryptor leaves a partial
trailing block untouched for the same reason.
"""

# Protocol field values below stay next to the bit tests that use them, the same
# convention `mpeg_ps.py` records for its own wire-format decision tree.
# ruff: noqa: PLR2004

from __future__ import annotations

import logging

from Crypto.Cipher import AES

from .mpeg_ps import _next_system_start, _pes_payload_bounds

_LOGGER = logging.getLogger(__name__)

# The leading bytes of each NAL body that the camera encrypts. Measured on the family's
# streams: keyframes are the NALs that matter, and only their head is protected.
_NAL_ENCRYPTED_PREFIX = 4096
_AES_BLOCK = 16

# The most a legitimate hold can weigh: a partial block plus the zeros of a
# delimiter the camera has not finished sending, with margin to spare. The walk
# below only ever holds a tail whose non-zero run is shorter than a block, so
# a hold past this is a stream feeding zeros no camera framed -- and the bound
# is what keeps that stream from growing the hold without limit.
_HELD_LIMIT = 4 * _AES_BLOCK

_PACK = 0xBA
_VIDEO_MIN = 0xE0
_VIDEO_MAX = 0xEF
_PES_PACKET_LENGTH_MAX = 0xFFFF
_MAX_PENDING = 2 * 1024 * 1024

# How far into a payload the leading zeros of a start code may run before the scan
# gives up (DECRYPT-02): Annex-B allows a delimiter as many zeros as it likes, and the
# old sixteen-byte window let a legal twenty-zero run skip decryption entirely. The
# window is still bounded -- a payload of nothing but zeros decides nothing, and the
# caller re-asks with whatever the next feed brings.
_START_CODE_WINDOW = 64


def _opens_with_start_code(payload: bytes) -> bool:
    """Whether `payload` begins with an Annex-B start code: two or more zeros then 1.

    The number of leading zeros is the delimiter's own business -- Annex-B allows any
    -- so the scan counts them rather than matching a fixed prefix, over the whole
    bounded window rather than a shorter one.
    """
    zeros = 0
    for byte in payload[:_START_CODE_WINDOW]:
        if byte == 0:
            zeros += 1
        else:
            return byte == 1 and zeros >= 2
    return False


def media_aes_key(key: str) -> bytes:
    """The camera's media key as AES material: zero-padded or truncated to 16 bytes."""
    return key.encode().ljust(16, b"\0")[:16]


class NalBodyDecryptor:
    """The leading encrypted bytes of each NAL body in an elementary stream, decrypted.

    Feeds may split NAL units anywhere: the decryptor keeps the position within the
    current NAL body and a partially seen block, so a keyframe arriving in fragments is
    decrypted exactly as if it had arrived whole. Annex-B start codes delimit the NALs,
    the three-byte code the bridge's own PS reader uses; a four-byte code is the same
    delimiter with a leading zero, and those zeros are the delimiter's, never the
    body's -- a zero that rides into an AES block would come out of it as garbage. A
    start code inside an encrypted body prefix is rare (emulation prevention blocks it
    in clear streams, and the ciphertext manages it about once per NAL-thousand) but
    possible, where the split costs one corrupted NAL rather than the stream.
    """

    def __init__(self, key: str, *, nalu_header_size: int) -> None:
        if nalu_header_size not in (1, 2):
            raise ValueError(f"unsupported NAL header size: {nalu_header_size!r}")
        self._aes = AES.new(media_aes_key(key), AES.MODE_ECB)
        self._header_size = nalu_header_size
        self._start_code = b"\x00\x00\x01"
        self._decrypted = 0  # body bytes of the current NAL already handled
        self._in_nal = False
        self._header_left = 0  # clear header bytes still to swallow before the body
        self._held = b""  # bytes of the current NAL not yet passed on

    def feed(self, data: bytes) -> bytes:  # noqa: PLR0912, PLR0915 - one state machine, one method
        """Decrypt NAL body prefixes in `data`, returning the same number of bytes.

        A feed boundary is never a NAL boundary: the tail that could still turn out to
        be a start code, and a partially seen AES block, are held for the next feed --
        whatever is feeding this (a depacketized RTP stream, or PES payloads a NAL may
        straddle) delivers the rest of the NAL there.
        """
        out = bytearray()
        work = self._held + data
        self._held = b""
        while work:
            if self._header_left:
                # A NAL header split across feeds: clear bytes, counted not inspected.
                take = min(len(work), self._header_left)
                out += work[:take]
                self._header_left -= take
                work = work[take:]
                if not self._header_left:
                    self._in_nal = True
                    self._decrypted = 0
                continue
            if not self._in_nal:
                start = work.find(self._start_code)
                if start < 0:
                    # No NAL starts here. A tail shorter than the start code could still
                    # become one with the next feed, so it is held rather than emitted.
                    self._keep_tail(work, out)
                    break
                out += work[: start + len(self._start_code)]
                work = work[start + len(self._start_code) :]
                if len(work) < self._header_size:
                    # The header is split: emit its clear bytes, count the rest in.
                    out += work
                    self._header_left = self._header_size - len(work)
                    break
                out += work[: self._header_size]
                work = work[self._header_size :]
                self._in_nal = True
                self._decrypted = 0
                continue
            # Inside a NAL body. The segment is whatever the budget still allows, and it
            # never crosses a start code: the next NAL's bytes are not this NAL's prefix.
            boundary = self._nal_end(work)
            budget = _NAL_ENCRYPTED_PREFIX - self._decrypted
            if budget <= 0:
                # The rest of this NAL is clear until the next start code.
                if boundary < 0:
                    self._keep_tail(work, out)
                    break
                out += work[:boundary]
                work = work[boundary:]
                self._in_nal = False
                continue
            # No start code in what is left: the zeros at the end could still be one,
            # and as many of them as there are stay out of the cipher's reach -- the
            # hold below carries them, and a split code is reassembled, not decrypted.
            segment_end = (
                len(work) - self._trailing_zeros(work) if boundary < 0 else boundary
            )
            decrypt_end = min(segment_end, budget)
            blocks = decrypt_end // _AES_BLOCK
            if blocks:
                whole = blocks * _AES_BLOCK
                out += self._aes.decrypt(work[:whole])
                self._decrypted += whole
                work = work[whole:]
                continue
            if boundary >= 0:
                # The NAL ends here, on a block boundary or in a clear partial block:
                # either way the camera encrypted only whole blocks, so out it goes.
                out += work[:boundary]
                work = work[boundary:]
                self._in_nal = False
                continue
            # A partial block that may still grow with the next feed: hold it. The
            # hold is bounded the way every other buffer in this package is: a
            # legitimate one is a partial block plus a delimiter's zeros, and a
            # stream that keeps feeding zeros past that is one no camera framed --
            # what is held goes out as it arrived, undecrypted like the rest of
            # that garbage, and the next start code starts the walk over.
            if len(work) > _HELD_LIMIT:
                out += work
                self._in_nal = False
                self._decrypted = 0
                break
            self._held = work
            break
        return bytes(out)

    def _keep_tail(self, work: bytes, out: bytearray) -> None:
        """Hold back the bytes that could still become a start code; emit the rest.

        The only bytes a start code can still grow from are zeros, so a tail that does
        not end in one is emitted whole -- and a start code split across feeds is
        reassembled instead of emitted in pieces, or worse, fed to the cipher as body.
        """
        keep = 0
        for byte in reversed(work):
            if byte != 0 or keep == len(self._start_code) - 1:
                break
            keep += 1
        self._held = work[len(work) - keep :] if keep else b""
        out += work[: len(work) - keep]

    def _trailing_zeros(self, work: bytes) -> int:
        """How many zeros `work` ends with -- the decrypt side's held-back margin.

        Uncapped: a start code opens with as many zeros as it
        likes, and on the cipher's side of the walk every one of them is a byte that
        may not be fed to the block grid -- a delimiter zero inside a block comes out
        of the cipher as garbage, and the camera encrypted none of it.
        """
        zeros = 0
        for byte in reversed(work):
            if byte != 0:
                break
            zeros += 1
        return zeros

    def _nal_end(self, work: bytes) -> int:
        """Where the current NAL ends: the next start code, its leading zero with it.

        A four-byte code is the three-byte one with a zero in front, and that zero is
        the delimiter's, not the body's -- counting it as body would put it inside an
        AES block on the aligned side of a boundary, and the block would come out of
        the cipher as garbage. One zero is the whole extension, deliberately: a body
        whose own last ciphertext byte is zero looks on the wire exactly like padding,
        and walking further would leave one byte short of a block the camera did
        encrypt, undecrypted. The block grid is the only tie-breaker the wire offers,
        and it says that byte is body. The residual ambiguity is a three-byte code
        after such a body -- there the byte belongs to the block, and this walk hands
        it to the delimiter; one NAL in some thousands, bounded, and the same class of
        loss the ciphertext's own false start codes already cost.
        """
        boundary = work.find(self._start_code)
        if boundary > 0 and work[boundary - 1] == 0:
            boundary -= 1
        return boundary

    @property
    def in_nal(self) -> bool:
        """Whether a NAL body is open: one whose payload straddled the last packet."""
        return self._in_nal

    def wants_payload(self, payload: bytes) -> bool:
        """Whether a video PES payload is this decryptor's to decrypt.

        A real video payload either opens with an Annex-B start code or continues a
        NAL already in flight -- and a NAL in flight is three states, not one: a body
        the walk is inside, a header it is still swallowing, and the zeros of a start
        code the last payload ended inside. A payload that arrives in any of those
        states continues a NAL the decryptor has already committed to, and refusing
        it would serve that NAL's head as the ciphertext it arrived as. Anything else
        is bytes the camera did not frame this way -- the payload of a fake PES
        header that a start-code look-alike inside audio noise raised -- and feeding
        it would decrypt bytes at an alignment the camera never used.
        """
        return (
            self._in_nal
            or self._header_left > 0
            or bool(self._held)
            or _opens_with_start_code(payload)
        )

    def flush(self) -> bytes:
        """Whatever a feed held back, ended the way the stream did.

        A partial block is the tail of a body the camera never finished -- whole
        blocks are all it ever encrypts, so those bytes are the clear ones they
        already are, or the last ciphertext of a stream that stopped mid-block,
        which nobody is left to watch. A whole block still inside the prefix is
        ciphertext the stream simply stopped before the walk could reach, and it
        leaves decrypted -- zeros at its end included, which mid-stream would be
        held back as a start code that may still grow, but nothing follows a flush:
        a block the camera wrote is body by the same grid tie-breaker the walk uses
        at every NAL end, and a set whose last block happens to end in zero is
        otherwise read as a wrong key's ciphertext once per few hundred.
        """
        held, self._held = self._held, b""
        if self._in_nal and held:
            budget = _NAL_ENCRYPTED_PREFIX - self._decrypted
            blocks = min(len(held), max(budget, 0)) // _AES_BLOCK
            if blocks:
                whole = blocks * _AES_BLOCK
                held = self._aes.decrypt(held[:whole]) + held[whole:]
        self._in_nal = False
        self._decrypted = 0
        self._header_left = 0
        return held


class PsVideoDecryptor:
    """A program stream with its video NAL bodies decrypted, in place.

    An AES block may straddle a PES boundary, so a payload's tail can only be decrypted
    once the next video PES arrives. The decryptor therefore transforms payloads inside
    its own buffer and rewrites what a packet holds: the still-pending bytes leave their
    packet and come back at the head of the next video payload -- which is where the
    elementary stream expects them anyway, PES boundaries being arbitrary to a decoder --
    and a bounded PES has its packet length adjusted to match. What the pump receives
    is always a well-formed program stream, just one whose video PES sizes differ from
    the camera's by up to one AES block until the NAL they belong to completes.

    Packets are emitted as soon as their boundaries are certain; the buffer holds at
    most the packet still waiting for its end plus a partial AES block.
    """

    def __init__(self, key: str, *, nalu_header_size: int = 2) -> None:
        self._nal = NalBodyDecryptor(key, nalu_header_size=nalu_header_size)
        self._pending = bytearray()
        self._cursor = 0  # bytes of `_pending` already parsed and transformed
        self._last_video_bounded = False  # the last transformed video PES had a length
        # (length field position, payload end) of the last transformed video PES, in the
        # coordinates of the bytes that feed call returned -- valid for the one-shot
        # `decrypt_ps`, which is the only user.
        self._last_video_pes: tuple[int, int] | None = None
        # Set once the overflow path has dropped a NAL's orphaned bytes, so a stream that
        # is nothing but malformed packets cannot say so on every one of them.
        self._warned_orphans = False

    def feed(self, data: bytes) -> bytes:
        """Decrypt video PES payloads in `data`, returning a well-formed program stream."""
        self._pending += data
        self._transform_packets()
        out = bytes(self._pending[: self._cursor])
        del self._pending[: self._cursor]
        self._cursor = 0
        if len(self._pending) > _MAX_PENDING:
            # A malformed stream must not turn decryption into unbounded buffering: the
            # walker is inside a packet that never completes -- an unterminated video PES
            # that carries no length -- so what it still holds is passed through as it
            # arrived, undecrypted like the rest of that packet, and the buffer stays
            # bounded. Whatever the stream sends next is scanned for start codes afresh.
            # The NAL's held bytes are orphans: they were taken from a video payload the
            # walk already emitted into `out`, and emitting them here would place them
            # after the packets that followed them -- a reordering a demuxer can only
            # read as corruption. They are dropped instead, with the warning below
            # saying so once: the stream was already malformed enough to park the walker
            # for 2 MiB, and the walk realigns at the next packet either way.
            orphans = self._nal.flush()  # state reset either way: the walk starts over
            out += bytes(self._pending)
            self._pending.clear()
            if orphans and not self._warned_orphans:
                self._warned_orphans = True
                _LOGGER.warning(
                    "dropped %d NAL byte(s) still held when a malformed program stream "
                    "overflowed the decryptor's bound: they belonged before packets "
                    "already emitted, and re-emitting them would reorder the stream",
                    len(orphans),
                )
        return out

    def flush_pending(self) -> bytes:
        """The bytes the walker still holds once the stream has ended: the tail of a
        packet that never completed, passed through as it arrived."""
        rest = bytes(self._pending)
        self._pending.clear()
        self._cursor = 0
        return rest

    def flush_nal(self) -> bytes:
        """The bytes the NAL state was still holding: the clear tail of a stream that
        stopped inside a NAL the camera had not finished sending."""
        return self._nal.flush()

    def flush(self) -> bytes:
        """Whatever the decryptor still holds once the stream has ended.

        The NAL's held bytes precede the walker's pending tail in stream order:
        they belong to the video payload the walk was inside, not to the packet
        bytes that came after it.
        """
        return self.flush_nal() + self.flush_pending()

    def last_video_pes_is_bounded(self) -> bool:
        """Whether the last video PES the walker transformed carried a length field."""
        return self._last_video_bounded

    def last_video_pes(self) -> tuple[int, int] | None:
        """The last video PES the walker transformed, as the mend needs it.

        (length field position, payload end), in the coordinates of the bytes that the
        `feed` call which transformed it returned: `feed` only ever deletes a prefix of
        its buffer, so transformed bytes keep their offsets on the way out. None when
        no video payload has been transformed yet.
        """
        return self._last_video_pes

    def _transform_packets(self) -> None:  # noqa: PLR0911, PLR0912, PLR0915 - PS syntax is a bounded wire-format decision tree
        view = self._pending
        while True:
            start = view.find(b"\x00\x00\x01", self._cursor)
            if start < 0:
                if len(view) - self._cursor > 3:
                    # Not a start code after all, and too far in to be one: pass through.
                    self._cursor = len(view) - 3
                return
            # Bytes before the marker are not a packet: they pass through as they
            # arrived, which is also what the inspector's walker does with them.
            self._cursor = max(self._cursor, start)
            if len(view) < start + 4:
                return
            code = view[start + 3]
            if code == _PACK:
                if len(view) < start + 5:
                    return
                if view[start + 4] & 0xC0 == 0x40:  # MPEG-2 pack header
                    if len(view) < start + 14:
                        return
                    size = 14 + (view[start + 13] & 0x07)
                else:  # MPEG-1 pack header
                    size = 12
                if len(view) < start + size:
                    return
                self._cursor = start + size
                continue
            if code == 0xB9:  # program_end_code
                self._cursor = start + 4
                continue
            if code in (0xBB, 0xBC, 0xBD, 0xBE, 0xBF) or 0xC0 <= code <= 0xFF:
                if len(view) < start + 6:
                    return
                length = int.from_bytes(view[start + 4 : start + 6], "big")
                video = _VIDEO_MIN <= code <= _VIDEO_MAX
                if length == 0:
                    # An unbounded packet ends at the next system start code -- video or
                    # not. Ending a non-video one at its header instead leaves the walker
                    # scanning inside the audio payload, where a start-code look-alike in
                    # the bytes of an AAC frame parses as a PES header: a fake video PES
                    # whose length reaches into the next video packet's ciphertext then
                    # decrypts those bytes at an alignment the camera never used.
                    boundary = _next_system_start(view, start + 6)
                    if boundary < 0:
                        return  # the packet ends at a start code that has not arrived yet
                    packet_end = boundary
                    bounded = False
                else:
                    packet_end = start + 6 + length
                    bounded = True
                if len(view) < packet_end:
                    return
                if video:
                    bounds = _pes_payload_bounds(bytes(view[start:packet_end]))
                    if bounds is not None:
                        lo, hi = bounds
                        payload = bytes(view[start + lo : start + hi])
                        if self._nal.wants_payload(payload):
                            transformed = self._nal.feed(payload)
                            delta = len(transformed) - len(payload)
                            view[start + lo : start + hi] = transformed
                            if bounded and delta:
                                # The packet now carries a different number of bytes than
                                # the camera said: fewer when a partial block left with
                                # this payload, to come back with the next video one, more
                                # when that block came back here. A length that no longer
                                # fits its sixteen bits turns the packet unbounded, which
                                # MPEG allows for video and the next system start code
                                # ends anyway.
                                new_length = length + delta
                                if 0 < new_length <= _PES_PACKET_LENGTH_MAX:
                                    view[start + 4 : start + 6] = new_length.to_bytes(2, "big")
                                else:
                                    view[start + 4 : start + 6] = b"\x00\x00"
                            self._last_video_bounded = bounded
                            self._last_video_pes = (
                                start + 4,  # the length field
                                start + lo + len(transformed),  # where the payload now ends
                            )
                            self._cursor = start + lo + len(transformed)
                            continue
                self._cursor = packet_end
                continue
            # Other start codes carry no length: pass the marker on and keep scanning.
            self._cursor = start + 4


def decrypt_annexb(data: bytes, key: str, *, nalu_header_size: int) -> bytes:
    """One whole Annex-B buffer, decrypted -- for a prefix that is already in memory."""
    decryptor = NalBodyDecryptor(key, nalu_header_size=nalu_header_size)
    return decryptor.feed(data) + decryptor.flush()


def decrypt_ps(data: bytes, key: str, *, nalu_header_size: int = 2) -> bytes:
    """One whole program-stream buffer, decrypted -- for a prefix that is already in
    memory. The prefix the session classifies from is exactly such a buffer, and it can
    end inside a NAL: the bytes the NAL state held for the block that never completed
    are the clear bytes they already are, and they go back into the packet they came
    from, whose length is restored to cover them -- a set split by its own packet's
    boundary is a set no reader can name. The walker says which packet that was; a
    rescan of the output could only guess, and a payload that happens to hold a video
    start code is a convincing guess."""
    decryptor = PsVideoDecryptor(key, nalu_header_size=nalu_header_size)
    out = bytearray(decryptor.feed(data))
    held = decryptor.flush_nal()
    if held and decryptor.last_video_pes_is_bounded():
        pes = decryptor.last_video_pes()
        if pes is not None:
            field_at, payload_end = pes
            length = int.from_bytes(out[field_at : field_at + 2], "big")
            # A length of zero is the walker's own making -- the packet outgrew the
            # field -- and mending it is not possible; the tail rides after the packet.
            if length and length + len(held) <= _PES_PACKET_LENGTH_MAX:
                out[field_at : field_at + 2] = (length + len(held)).to_bytes(2, "big")
                out[payload_end:payload_end] = held
                held = b""
    return bytes(out) + decryptor.flush_pending() + held

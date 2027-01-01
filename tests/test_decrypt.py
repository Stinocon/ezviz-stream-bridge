"""Tests for decrypting a camera with Video Encryption on.

The properties that have to hold: the transform is length-preserving, it decrypts only
the leading 4096 bytes of each NAL body (whole 16-byte AES blocks), it is transparent on
a clear stream, and it survives any chunking of the input -- a NAL split across feeds, a
block split across feeds, a PES split across feeds. The reference for "what the camera
sends" is the library's own decryptor, which was measured against real streams.
"""

from __future__ import annotations

import logging

import pytest
from Crypto.Cipher import AES

from ezviz_stream_bridge import decrypt as decrypt_module
from ezviz_stream_bridge.decrypt import (
    NalBodyDecryptor,
    PsVideoDecryptor,
    decrypt_annexb,
    decrypt_ps,
    media_aes_key,
)
from ezviz_stream_bridge.mpeg_ps import (
    ProgramStreamInspector,
    _next_system_start,
    _pes_payload_bounds,
)

KEY = "ABCDEF"  # noqa: S105 - a test media key
KEY16 = media_aes_key(KEY)
START = b"\x00\x00\x00\x01"
PREFIX = 4096
BLOCK = 16

# Real parameter sets (libx265, 160x90) and filler slices of the sizes that matter: one
# NAL shorter than the encrypted prefix, one far longer, and one that ends exactly on a
# block boundary.
VPS = bytes.fromhex("40010c01ffff01600000030090000003000003001e959809")
SPS = bytes.fromhex(
    "42010101600000030090000003000003001ea0142061f265959a4932bc05a020000003002000000300a1"
)
PPS = bytes.fromhex("4401c172b46240")
SLICE_SHORT = b"\x26\x01\x80" + b"\x55" * 100
SLICE_LONG = b"\x26\x01\x80" + b"\x55" * (PREFIX * 3 // 2)
# Its body (`\x80` + filler) a multiple of the block size and inside the budget: a NAL
# that ends with no clear sub-block tail, so a payload that ends on it is emitted whole.
SLICE_ALIGNED = b"\x26\x01\x80" + b"\x66" * 4079

PACK = bytes.fromhex("000001ba2100010001c33367")
DELIM = b"\x00\x00\x01"  # Annex-B three-byte start code


def _encrypt_body(body: bytes) -> bytes:
    """What the camera does: whole AES blocks over the leading bytes of the NAL body."""
    blocks = min(len(body), PREFIX) // BLOCK
    if not blocks:
        return body
    cipher = AES.new(KEY16, AES.MODE_ECB)
    return cipher.encrypt(body[: blocks * BLOCK]) + body[blocks * BLOCK :]


def _nal(unit: bytes, header_size: int) -> bytes:
    return START + unit[:header_size] + _encrypt_body(unit[header_size:])


def _annexb(units: list[bytes], header_size: int) -> bytes:
    return b"".join(_nal(unit, header_size) for unit in units)


def _split(data: bytes, size: int) -> list[bytes]:
    return [data[i : i + size] for i in range(0, len(data), size)]


def test_a_whole_annexb_buffer_round_trips() -> None:
    for header_size in (2, 1):
        units = [VPS, SPS, PPS, SLICE_SHORT, SLICE_LONG, SLICE_ALIGNED]
        original = b"".join(START + unit for unit in units)
        encrypted = _annexb(units, header_size)

        assert decrypt_annexb(encrypted, KEY, nalu_header_size=header_size) == original


def test_annexb_survives_any_chunking_of_the_input() -> None:
    units = [VPS, SLICE_LONG, SLICE_SHORT, SLICE_ALIGNED]
    original = b"".join(START + unit for unit in units)
    encrypted = _annexb(units, 2)
    decryptor = NalBodyDecryptor(KEY, nalu_header_size=2)

    out = b""
    for size in (1, 7, 64, 4095, 4096, 8192):
        out += decryptor.feed(encrypted[:size])
        encrypted = encrypted[size:]
    out += decryptor.feed(encrypted) + decryptor.flush()

    assert out == original


def test_the_decryptor_always_transforms_engagement_is_the_sessions_decision() -> None:
    """There is no clear-stream detection here, on purpose.

    The session engages the decryptor only on evidence of encryption (the encrypted
    VTM channel, or parameter sets that read once decrypted). Given clear bytes it
    would corrupt them -- which is why the engagement gates live in `session.py`.
    """
    clear = b"".join(START + unit for unit in (VPS, SLICE_SHORT))
    decryptor = NalBodyDecryptor(KEY, nalu_header_size=2)

    transformed = decryptor.feed(clear) + decryptor.flush()

    assert len(transformed) == len(clear)
    assert transformed != clear


def test_a_wrong_key_changes_the_bytes_but_not_their_number() -> None:
    encrypted = _annexb([SLICE_LONG], 2)
    clear = START + SLICE_LONG
    decrypted = decrypt_annexb(encrypted, "NOTTHEKEY", nalu_header_size=2)  # noqa: S106

    assert len(decrypted) == len(encrypted)
    assert decrypted != encrypted  # the prefix was transformed, wrongly, but only that
    # And a wrong key is recognisable as one: the body it produced is not the clear
    # stream the right key would have. Both this and the assert above holding at once
    # is what says the fixture carries real ciphertext.
    assert decrypted != clear


def _pes(payload: bytes, *, unbounded: bool = False) -> bytes:
    length = len(payload) + 3
    encoded_length = b"\x00\x00" if unbounded else length.to_bytes(2, "big")
    return b"\x00\x00\x01\xe0" + encoded_length + b"\x80\x00\x00" + payload


def _elementary(ps: bytes) -> bytes:
    """The video elementary stream inside a program stream: what a decoder concatenates.

    The decryptor rewrites packets whose payload ends inside an AES block -- the bytes
    move to the next video PES and a bounded packet's length field is adjusted -- so
    the honest comparison is the reconstructed elementary stream, not the raw bytes.
    """
    out = b""
    rest = ps
    while True:
        start = rest.find(b"\x00\x00\x01\xe0")
        if start < 0 or len(rest) < start + 6:
            break
        length = int.from_bytes(rest[start + 4 : start + 6], "big")
        if length:
            packet_end = start + 6 + length
        else:
            boundary = _next_system_start(rest, start + 6)
            if boundary < 0:
                break
            packet_end = boundary
        bounds = _pes_payload_bounds(rest[start:packet_end])
        if bounds is not None:
            lo, hi = bounds
            out += rest[start + lo : min(start + hi, packet_end)]
        rest = rest[packet_end:]
    return out


def _encrypted_ps(units: list[bytes]) -> bytes:
    return PACK + _pes(_annexb(units, 2))


def test_a_program_stream_round_trips_whole_and_chunked() -> None:
    units = [VPS, SPS, PPS, SLICE_SHORT, SLICE_LONG]
    original = PACK + _pes(b"".join(START + unit for unit in units))
    encrypted = _encrypted_ps(units)

    assert decrypt_ps(encrypted, KEY) == original

    decryptor = PsVideoDecryptor(KEY)
    out = b""
    for chunk in _split(encrypted, 13):  # a prime size: every boundary gets crossed
        out += decryptor.feed(chunk)
    out += decryptor.flush()
    assert out == original


def test_a_nal_spanning_two_pes_packets_is_decrypted_as_one() -> None:
    annexb = START + SLICE_LONG
    cut = len(START) + 800  # well inside the encrypted prefix
    encrypted = PACK + _pes(_annexb([SLICE_LONG], 2)[:cut]) + PACK + _pes(
        _annexb([SLICE_LONG], 2)[cut:]
    )

    decrypted = decrypt_ps(encrypted, KEY)

    assert _elementary(decrypted) == annexb


def test_audio_pes_packets_are_left_alone() -> None:
    # A well-formed MPEG-2 audio PES: the length field counts every byte after it.
    audio = b"\x00\x00\x01\xc0\x00\x06\x80\x00\x00" + b"\x11" * 3
    units = [VPS, SLICE_ALIGNED]
    encrypted = PACK + _pes(_annexb(units, 2)) + audio

    decrypted = decrypt_ps(encrypted, KEY)

    assert _elementary(decrypted) == b"".join(START + unit for unit in units)
    assert audio in decrypted


def test_the_decrypted_stream_is_a_well_formed_program_stream() -> None:
    """What leaves the decryptor has to be parseable as PS, with its video intact.

    The reference reader is the bridge's own inspector: it walks packs and PES the
    same way the decryptor does, and it keeps only parameter sets that read -- so a
    stream whose sets survive the round trip decrypted is a stream a decoder can use.
    """
    units = [VPS, SPS, PPS, SLICE_SHORT, SLICE_LONG, SLICE_ALIGNED]
    annexb = b"".join(START + unit for unit in units)
    encrypted = PACK + _pes(_annexb(units, 2), unbounded=True) + PACK

    decrypted = decrypt_ps(encrypted, KEY)

    assert _elementary(decrypted) == annexb
    inspector = ProgramStreamInspector()
    sets = inspector.feed(decrypted)
    assert sets is not None
    assert sets.complete
    assert (inspector.rejected, inspector.rejection) == (0, None)


def test_pes_lengths_track_the_bytes_that_move_between_packets() -> None:
    """A block straddling two PES packets shrinks the first and grows the second.

    The camera declared a length for each packet; the decryptor moves bytes between
    them, so both length fields have to move with the bytes -- a second packet whose
    length still says what the camera said under-reports the payload that came back,
    and a walker reading by length stops the elementary stream mid-block.
    """
    units = [VPS, SLICE_LONG]
    clear = b"".join(START + unit for unit in units)
    cut = len(START) + 800  # inside the encrypted prefix, not on a block boundary
    encrypted_annexb = _annexb(units, 2)
    encrypted = PACK + _pes(encrypted_annexb[:cut]) + PACK + _pes(encrypted_annexb[cut:])

    # The first packet keeps everything up to the last whole block it holds; the second
    # opens with the bytes that came back, so its payload is longer than the camera said.
    # 770 of the slice's body arrived in the first packet: 48 whole blocks stay, 2 move.
    split = len(START) + len(VPS) + len(START) + 2 + 768
    expected = PACK + _pes(clear[:split]) + PACK + _pes(clear[split:])

    assert decrypt_ps(encrypted, KEY) == expected


def test_decrypt_ps_mends_the_last_pes_when_the_buffer_ends_mid_nal() -> None:
    """A buffer that ends inside a block must not split the NAL by its own packet.

    The prefix the session classifies from ends wherever the prefix ended -- a partial
    block the NAL state holds is clear video that belongs inside the packet it came
    from, not after it: a set split across its packet's boundary is a set no reader
    can name, and the trial would turn a working key into a refusal.
    """
    units = [VPS, SPS, PPS, SLICE_SHORT]  # the slice body ends 5 bytes into a block
    original = PACK + _pes(b"".join(START + unit for unit in units))
    encrypted = _encrypted_ps(units)

    assert decrypt_ps(encrypted, KEY) == original


def test_a_start_code_split_across_pes_payloads_is_reassembled() -> None:
    """The bytes a start code opens with are zeros, and a PES may cut inside them.

    A payload boundary that lands inside a start code must not cost the NAL its
    delimiter: the zeros ride to the next video payload like a partial block does,
    and the NAL they introduce is decrypted, not passed through as clear.
    """
    units = [SLICE_LONG, SLICE_SHORT]
    clear = b"".join(START + unit for unit in units)
    cut = len(START) + len(SLICE_LONG) + 2  # inside the next NAL's start code
    encrypted_annexb = _annexb(units, 2)
    encrypted = PACK + _pes(encrypted_annexb[:cut]) + PACK + _pes(encrypted_annexb[cut:])

    # The two zeros the first payload ends on open the second one, so they move with
    # it: the first packet carries two bytes fewer, the second two more.
    expected = PACK + _pes(clear[: cut - 2]) + PACK + _pes(clear[cut - 2 :])

    assert decrypt_ps(encrypted, KEY) == expected


def test_three_byte_start_codes_delimit_nals_the_same_way() -> None:
    """Annex-B allows both delimiter lengths; the reader the bridge already has reads
    the three-byte one, and a decryptor that only knew the four-byte code would leave
    such a stream encrypted without a word."""
    for units in ([VPS, SPS, PPS], [SLICE_SHORT, SLICE_LONG], [SLICE_LONG, SLICE_ALIGNED]):
        clear = b"".join(b"\x00\x00\x01" + unit for unit in units)
        encrypted = b"".join(
            b"\x00\x00\x01" + unit[:2] + _encrypt_body(unit[2:]) for unit in units
        )
        for chunk in (0, 1):  # whole, and one byte at a time
            decryptor = NalBodyDecryptor(KEY, nalu_header_size=2)
            out = b""
            for part in _split(encrypted, 1 if chunk else len(encrypted)):
                out += decryptor.feed(part)
            assert out + decryptor.flush() == clear


def test_mixed_start_code_lengths_stay_distinct() -> None:
    """A four-byte code's leading zero is the delimiter's, never the NAL body's.

    Counting it as body would put it inside an AES block on the aligned side of a
    boundary, and the block would come out of the cipher as garbage.
    """
    units = [SLICE_SHORT, SLICE_LONG]
    clear = START + units[0] + b"\x00\x00\x01" + units[1]
    encrypted = (
        START
        + units[0][:2]
        + _encrypt_body(units[0][2:])
        + b"\x00\x00\x01"
        + units[1][:2]
        + _encrypt_body(units[1][2:])
    )

    assert decrypt_annexb(encrypted, KEY, nalu_header_size=2) == clear


def test_a_packet_that_never_completes_cannot_grow_the_buffer_without_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The malformed-stream case the cap exists for: an unterminated video PES.

    A video PES with no length ends at the next system start code, which this stream
    never sends; the bytes it keeps holding are passed through as they arrived once
    they outgrow the cap, so a hostile input cannot turn decryption into unbounded
    buffering.
    """
    monkeypatch.setattr(decrypt_module, "_MAX_PENDING", 1000)
    decryptor = PsVideoDecryptor(KEY)
    unbounded_pes = b"\x00\x00\x01\xe0\x00\x00" + b"\x80\x00\x00" + _annexb(
        [SLICE_LONG, SLICE_LONG], 2
    )

    out = b""
    for chunk in _split(unbounded_pes, 512):
        out += decryptor.feed(chunk)
        assert len(decryptor._pending) <= 1000, "the cap must bound what is held"
    out += decryptor.flush()

    assert len(out) == len(unbounded_pes), "pass-through must not drop bytes"


def test_held_nal_bytes_are_dropped_not_reordered_when_the_buffer_overflows(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression: the overflow path used to emit the NAL's held bytes after `out`.

    Those bytes were taken from a video payload the walk had already emitted, so
    writing them back at the cap placed them behind the packets that followed
    them -- a reordering a demuxer can only read as corruption. They are dropped
    now, and the drop is said once per decryptor rather than per malformed packet.
    """
    monkeypatch.setattr(decrypt_module, "_MAX_PENDING", 1000)
    body_tail = b"\x41\x42\x43\x44\x45"  # a partial AES block the NAL state holds
    nal = START + b"\x26\x01" + _encrypt_body(b"\x55" * 16) + body_tail
    # An unterminated video PES: the walker parks inside it until the cap gives.
    garbage = b"\x00\x00\x01\xe0\x00\x00" + b"\x80\x00\x00" + b"\x5c" * 3000

    decryptor = PsVideoDecryptor(KEY)
    out = decryptor.feed(PACK + _pes(nal))
    with caplog.at_level(logging.WARNING, logger="ezviz_stream_bridge.decrypt"):
        for chunk in _split(garbage, 512):
            out += decryptor.feed(chunk)
        out += decryptor.flush()

    assert body_tail not in out, "orphaned NAL bytes must not be emitted after later data"
    assert out.endswith(garbage[2048:]), "the walker's own pending still passes through"
    assert len(caplog.records) == 1
    assert "dropped 5 NAL byte(s)" in caplog.records[0].getMessage()

    # A second malformed run: more orphans, but the warning is rate-limited to one.
    out += decryptor.feed(PACK + _pes(nal))
    with caplog.at_level(logging.WARNING, logger="ezviz_stream_bridge.decrypt"):
        for chunk in _split(garbage, 512):
            out += decryptor.feed(chunk)
        out += decryptor.flush()

    assert out.count(body_tail) == 0, "the second run's orphans are dropped as well"
    assert len(caplog.records) == 1, "the drop is warned about once, not per overflow"


def test_a_block_aligned_body_ending_in_zero_is_decrypted_to_the_end() -> None:
    """The hard case on the wire: the body's own last ciphertext byte is a zero.

    A zero before the start code is either the four-byte delimiter's own or the body's
    -- indistinguishable bytes, and the block grid is the tie-breaker: a body aligned
    to the grid whose final byte reads zero is still the camera's ciphertext, and the
    walk must not hand one byte of it to the delimiter and leave the block it closes
    undecrypted.
    """
    cipher = AES.new(KEY16, AES.MODE_ECB)
    body = None
    for tail in range(256):
        candidate = b"\x80" + b"\x41" * 30 + bytes((tail,))
        if cipher.encrypt(candidate)[-1] == 0:
            body = candidate
            break
    assert body is not None, "the fixture needs a body whose ciphertext ends in zero"
    unit = b"\x26\x01" + body
    encrypted_annexb = START + b"\x26\x01" + cipher.encrypt(body) + START + PPS
    clear = START + unit + START + PPS

    assert decrypt_annexb(encrypted_annexb, KEY, nalu_header_size=2) == clear
    decryptor = NalBodyDecryptor(KEY, nalu_header_size=2)
    out = b""
    for chunk in _split(encrypted_annexb, 7):
        out += decryptor.feed(chunk)
    assert out + decryptor.flush() == clear


def test_a_media_key_longer_than_the_block_is_used_up_to_the_block() -> None:
    """The camera's key is AES-128 material whatever its printed length: zero-padded
    when short, truncated when long -- the verification code's own rule."""
    assert media_aes_key("AB") == b"AB".ljust(16, b"\0")
    assert media_aes_key("A" * 24) == (b"A" * 24)[:16]
    assert len(media_aes_key("x")) == 16


@pytest.mark.parametrize("body_len", [13, 14, 15, 29, 30, 31])
@pytest.mark.parametrize("zeros_seen", [1, 2, 3])
def test_a_feed_boundary_inside_the_start_codes_zeros_never_reaches_the_cipher(
    body_len: int, zeros_seen: int
) -> None:
    """The camera encrypted whole blocks; a body this short ends in clear bytes.

    A chunk that stops inside the next start code's zeros leaves them looking like
    body -- and the clear tail they follow is the exact length that would complete a
    block. The zeros stay out of the cipher's reach however many of them there are,
    and the clear tail is never decrypted.
    """
    body = bytes((0x80,)) + b"\x55" * (body_len - 1)
    unit_encrypted = b"\x26\x01" + _encrypt_body(body)
    clear = START + b"\x26\x01" + body + START + PPS
    code = b"\x00\x00\x00\x01"
    encrypted_annexb = START + unit_encrypted + code + PPS
    cut = len(START) + len(unit_encrypted) + zeros_seen

    decryptor = NalBodyDecryptor(KEY, nalu_header_size=2)
    out = decryptor.feed(encrypted_annexb[:cut])
    out += decryptor.feed(encrypted_annexb[cut:])
    out += decryptor.flush()

    assert out == clear


@pytest.mark.parametrize("tail_len", [14, 15])
def test_a_held_run_that_completes_a_block_is_body_zeros_included(
    tail_len: int,
) -> None:
    """The flush decrypts a held block, and the zeros at its end go with it.

    Held bytes that complete a block end in one of two truths the wire cannot tell
    apart: a body whose last ciphertext happens to end in zero, or a clear sub-block
    tail followed by the first zeros of a start code that never finished arriving.
    The block grid is the tie-breaker the walk already uses at every NAL end, and it
    says those bytes are body -- the set whose final block ends in zero is the shape
    a prefix actually ends on, and leaving it encrypted would read as a wrong key's
    ciphertext. The clear tail is the price, and a camera's parameter sets never sit
    in it: a body shorter than a block holds with fewer than sixteen bytes and never
    completes one.
    """
    unit = b"\x26\x01" + bytes((0x80,)) + b"\x55" * (tail_len - 1)
    stream = START + unit + b"\x00\x00"  # the code's first zeros, then the stream ends
    body_and_zeros = unit[2:] + b"\x00\x00"
    whole = len(body_and_zeros) // BLOCK * BLOCK

    decryptor = NalBodyDecryptor(KEY, nalu_header_size=2)
    out = decryptor.feed(stream) + decryptor.flush()

    assert out == START + unit[:2] + AES.new(KEY16, AES.MODE_ECB).decrypt(
        body_and_zeros[:whole]
    ) + body_and_zeros[whole:]


def _unbounded_audio(payload: bytes) -> bytes:
    """An audio PES with no length: unbounded, ended by whatever start code follows."""
    return b"\x00\x00\x01\xc0\x00\x00\x80\x00\x00" + payload


def test_a_fake_pes_inside_an_unbounded_audio_packet_cannot_split_a_set() -> None:
    """The regression this file exists for.

    An unbounded audio PES used to end at its own header, leaving the walker scanning
    inside the AAC payload; there a start-code look-alike plus two noise bytes read as
    a video PES, and when its length field happened to end inside the parameter-set
    ciphertext, the decryptor decrypted those bytes at an alignment the camera never
    used -- a correct key producing a refused VPS. The unbounded packet now ends at
    the next system start code, so the audio is never scanned and the fake cannot be
    raised; and even a fake raised elsewhere is refused by the payload gate below.
    """
    units = [VPS, SPS, PPS]
    video = _pes(_annexb(units, 2))
    noise = bytearray(b"\x5c" * 300)
    # The VPS ciphertext begins past the PES header, the start code and the NAL header.
    vps_ct_at = len(PACK) + len(_unbounded_audio(bytes(noise))) + 9 + len(START) + 2
    fake_at = len(PACK) + 9 + 100  # inside the audio payload
    fake_end = vps_ct_at + 5  # inside the ciphertext's first block
    noise[100:106] = b"\x00\x00\x01\xe0" + (fake_end - fake_at - 6).to_bytes(2, "big")

    decrypted = decrypt_ps(PACK + _unbounded_audio(bytes(noise)) + video, KEY)

    # The corruption the bug allowed is gone: nothing is decrypted at a wrong
    # alignment, so the stream leaves exactly as it arrived. The price of a fake
    # whose bounds swallow the real packet is an honest miss -- the ciphertext
    # stays ciphertext, readable as such, and the next keyframe's own packets
    # say what this one's could not.
    assert decrypted == PACK + _unbounded_audio(bytes(noise)) + video


def test_a_video_pes_whose_payload_opens_with_noise_is_not_fed_to_the_decryptor() -> None:
    """A fake video PES is one thing the camera never sent; its payload is not a NAL's.

    Without the gate, a fake raised from anywhere at all consumes the bytes at its
    payload bounds as if they were a NAL continuation, decrypting them at an
    alignment the camera never used. The payload either opens with a start code or
    continues a NAL in flight; anything else passes through untouched.
    """
    units = [VPS, SPS, PPS]
    video = _pes(_annexb(units, 2))
    # A bounded fake video PES whose payload is pure noise and ends inside the VPS.
    vps_ct_at = len(PACK) + 9 + 9 + len(START) + 2
    fake_len = vps_ct_at + 5 - 9 - 6
    fake = b"\x00\x00\x01\xe0" + fake_len.to_bytes(2, "big") + b"\x80\x00\x00" + b"\x5c" * (
        fake_len - 3
    )

    decrypted = decrypt_ps(PACK + fake + video, KEY)

    # The fake passes through as it arrived, and every real set still decrypts.
    assert _elementary(decrypted) == fake[9:] + b"".join(START + unit for unit in units)


# -- a delimiter's leading zeros can run longer than one AES block ------------------------------


def test_a_legal_zero_run_longer_than_a_block_opens_a_start_code() -> None:
    """DECRYPT-02: the leading-zero scan was capped at sixteen, and a payload whose
    delimiter ran longer -- Annex-B allows as many zeros as it likes -- read as
    noise and skipped decryption entirely. The window is larger now, and still
    bounded: a payload of nothing but zeros decides nothing."""
    for zeros in (2, 15, 16, 17, 40, 63):
        assert decrypt_module._opens_with_start_code(b"\x00" * zeros + b"\x01\x67\x42")
    assert not decrypt_module._opens_with_start_code(b"\x00" * 64)
    assert not decrypt_module._opens_with_start_code(b"\x00" * 70 + b"\x01\x67")

    decryptor = NalBodyDecryptor(KEY, nalu_header_size=1)
    assert decryptor.wants_payload(b"\x00" * 40 + b"\x01" + b"\x67\x42\x00\x1e")
    assert not decryptor.wants_payload(b"\x41" * 40)


def test_a_ps_payload_opening_with_a_long_zero_run_is_decrypted() -> None:
    """The regression as the stream sees it: a camera may frame its keyframe behind a
    delimiter with more leading zeros than one AES block, and the gate used to wave
    such a payload through as if it were not the decryptor's -- serving the NAL
    behind it as the ciphertext it arrived as."""
    delimiter = b"\x00" * 20 + b"\x01"
    clear = delimiter + SLICE_LONG
    encrypted = delimiter + SLICE_LONG[:2] + _encrypt_body(SLICE_LONG[2:])

    decrypted = decrypt_ps(PACK + _pes(encrypted), KEY)

    assert _elementary(decrypted) == clear


# -- a payload that continues a NAL the state machine is already inside --------------------------


def _two_pes_ps(cut: int, units: list[bytes]) -> tuple[bytes, bytes]:
    """The units' annexb split at `cut` across two video PES packets, clear and encrypted.

    Three-byte delimiters, so the split never lands on the four-byte tie the walk
    resolves with the block grid: this test is about the gate, and the tie has its
    own.
    """
    clear = b"".join(DELIM + unit for unit in units)
    encrypted = b"".join(DELIM + unit[:2] + _encrypt_body(unit[2:]) for unit in units)
    ps_clear = PACK + _pes(clear[:cut]) + PACK + _pes(clear[cut:])
    ps_encrypted = PACK + _pes(encrypted[:cut]) + PACK + _pes(encrypted[cut:])
    return ps_clear, ps_encrypted


@pytest.mark.parametrize(
    "cut_offset,bytes_that_move",
    [
        (3, 0),  # A: the payload ends exactly at the delimiter's end
        (4, 0),  # B: the payload ends inside the two-byte NAL header
        (2, 5),  # D: the payload ends inside the delimiter's zeros
    ],
)
def test_a_pes_boundary_inside_a_nals_opening_does_not_cost_the_nal_its_head(
    cut_offset: int, bytes_that_move: int
) -> None:
    """A payload that continues a NAL the walk is committed to is the decryptor's.

    The gate used to read "a NAL in flight" as `_in_nal` alone, so a payload boundary
    that landed between a start code and the body it introduces -- in the delimiter's
    zeros, inside the two-byte header, or exactly at the delimiter's end -- left the
    state machine waiting and the payload that continued it was passed through as
    ciphertext. A camera whose PES boundaries cut there served one corrupted NAL per
    boundary, and the trial refused a correct key when the boundary cut a set.
    """
    units = [VPS, SPS, PPS]
    cut = len(DELIM) + len(VPS) + cut_offset
    ps_clear, ps_encrypted = _two_pes_ps(cut, units)

    out = decrypt_ps(ps_encrypted, KEY)

    assert out == ps_clear if bytes_that_move == 0 else (
        PACK
        + _pes(b"".join(DELIM + unit for unit in units)[: cut - bytes_that_move])
        + PACK
        + _pes(b"".join(DELIM + unit for unit in units)[cut - bytes_that_move :])
    )


def test_a_whole_final_block_that_ends_in_zero_is_decrypted_at_flush() -> None:
    """The once-per-few-hundred case: a body whose last ciphertext block ends in zero.

    Mid-stream those zeros are held back as a start code that may still grow; at the
    end of the buffer nothing follows, and the block grid says they are body. Leaving
    them encrypted served the tail of a set as ciphertext a correct key had written.
    """
    body = b"\x80" + b"\x55" * 30 + b"\x00\x00"  # 33 bytes: two blocks, then a clear zero
    unit = b"\x26\x01" + _encrypt_body(body)

    assert (
        decrypt_annexb(START + unit, KEY, nalu_header_size=2)
        == START + b"\x26\x01" + body
    )


# -- private_stream_1 is a packet with a length, not bytes to scan --------------------------------


def _private_pes(payload: bytes) -> bytes:
    return (
        b"\x00\x00\x01\xbd"
        + (len(payload) + 3).to_bytes(2, "big")
        + b"\x80\x00\x00"
        + payload
    )


def test_a_private_stream_pes_is_bounded_by_its_length_not_scanned_inside() -> None:
    """A look-alike video start code inside a private stream's payload is not a PES.

    private_stream_1 carries a PES length like the audio range does; the walker used
    to treat it as an unknown start code and keep scanning, so a `00 00 01 E0` inside
    the private payload raised a fake video PES whose length reached into whatever
    followed. Bounded by its real length, the payload passes through untouched.
    """
    noise = b"\x71\x72" + b"\x00\x00\x01\xe0\x00\x19" + b"\x81\x82\x83" + b"\x99" * 20
    units = [VPS, SPS, PPS]
    video = b"".join(START + unit for unit in units)
    ps_clear = PACK + _private_pes(noise) + PACK + _pes(video)
    ps_encrypted = PACK + _private_pes(noise) + PACK + _pes(_annexb(units, 2))

    assert decrypt_ps(ps_encrypted, KEY) == ps_clear


def test_an_endless_zero_run_inside_a_nal_cannot_grow_the_hold_without_bound() -> None:
    """Regression: a stream of zeros with no start code used to grow `_held` forever.

    The walk holds whatever may still become a start code, and a corrupt or
    hostile stream can end every feed in zeros while a NAL is open: the hold
    now carries the same kind of bound its sibling buffers have, and bytes that
    cannot be a legitimate hold go out as they arrived instead of piling up.
    """
    decryptor = NalBodyDecryptor(KEY, nalu_header_size=2)
    out = bytearray()
    out += decryptor.feed(DELIM + b"\x40\x01")  # the NAL opens
    for _ in range(100):
        out += decryptor.feed(b"\x00" * 4096)

    # The zeros were emitted, not held: the buffer stayed bounded. The flush
    # may return the two trailing zeros of a start code that never came -- it
    # must not return the stream.
    assert len(out) >= 100 * 4096
    assert len(decryptor.flush()) < 16


def test_a_partial_block_still_waits_for_its_second_half() -> None:
    """The bound must not cost the legitimate case: a short tail stays held."""
    decryptor = NalBodyDecryptor(KEY, nalu_header_size=2)
    out = decryptor.feed(DELIM + b"\x40\x01" + b"\x55" * 8)

    assert out == DELIM + b"\x40\x01"
    assert decryptor._held == b"\x55" * 8


def test_flush_emits_the_nal_tail_before_the_walkers_pending_bytes() -> None:
    """Regression: the teardown once inverted the two holds.

    The NAL's held bytes belong to the video payload the walk was inside --
    earlier in the stream than the packet bytes that came after it -- and a
    flush that returned the walker's pending first wrote them outside the
    packet they belonged to.
    """
    body_tail = b"\x41\x42\x43\x44\x45"  # a partial AES block, held by the NAL
    nal = START + b"\x26\x01" + _encrypt_body(b"\x55" * 16) + body_tail
    decryptor = PsVideoDecryptor(KEY)
    decryptor.feed(PACK + _pes(nal))
    # An unbounded PES header with no payload behind it: the walker holds it.
    decryptor.feed(b"\x00\x00\x01\xe0\x00\x00")

    tail = decryptor.flush()
    assert tail.startswith(body_tail), "the NAL's held bytes must come first"
    assert tail.endswith(b"\x00\x00\x01\xe0\x00\x00"), "the pending tail must come last"

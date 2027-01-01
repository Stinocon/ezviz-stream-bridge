from __future__ import annotations

import shutil
import subprocess

import pytest

from ezviz_stream_bridge import mpeg_ps
from ezviz_stream_bridge.mpeg_ps import (
    DEFAULT_PACK_HEADER,
    ParameterSets,
    ProgramStreamInspector,
    _next_system_start,
    make_prelude,
)

PACK = bytes.fromhex("000001ba2100010001c33367")
# Real parameter sets, out of libx265 for a 160x90 picture: the inspector keeps only units that
# read as what they claim to be, so the fixtures have to be ones a decoder would accept.
VPS = bytes.fromhex("40010c01ffff01600000030090000003000003001e959809")
SPS = bytes.fromhex(
    "42010101600000030090000003000003001ea0142061f265959a4932bc05a020000003002000000300a1"
)
PPS = bytes.fromhex("4401c172b46240")
# The same encoder at 1920x1080, and the PPS above renumbered as PPS 1: distinct units of the
# same types, each still valid.
SPS_1080 = bytes.fromhex(
    "420101016000000300900000030000030078a003c08010e596566924caf0168080000003008000000c84"
)
PPS_1 = bytes.fromhex("4401505cad1890")
START = b"\x00\x00\x01"


def _pes(payload: bytes, *, stream_id: int = 0xE0, unbounded: bool = False) -> bytes:
    length = len(payload) + 3
    encoded_length = b"\x00\x00" if unbounded else length.to_bytes(2, "big")
    return START + bytes((stream_id,)) + encoded_length + b"\x80\x00\x00" + payload


def _source() -> bytes:
    elementary = b"".join(b"\x00\x00\x01" + unit for unit in (VPS, SPS, PPS))
    return PACK + _pes(elementary)


def test_inspector_finds_hevc_parameter_sets_across_arbitrary_input_chunks() -> None:
    inspector = ProgramStreamInspector()
    source = _source()
    result = None
    for offset in range(0, len(source), 3):
        result = inspector.feed(source[offset : offset + 3]) or result

    sets = inspector.flush() or result
    assert sets is not None
    assert sets.complete
    assert sets.stream_id == 0xE0
    assert (sets.vps, sets.sps, sets.pps) == ((VPS,), (SPS,), (PPS,))
    assert sets.pack_header == PACK


def test_inspector_handles_zero_length_video_pes_ending_at_next_pack() -> None:
    inspector = ProgramStreamInspector()
    elementary = b"".join(b"\x00\x00\x01" + unit for unit in (VPS, SPS, PPS))
    next_pack = PACK
    stream = PACK + _pes(elementary, unbounded=True) + next_pack

    for offset in range(0, len(stream), 7):
        inspector.feed(stream[offset : offset + 7])
    sets = inspector.flush()

    assert sets is not None and sets.complete
    assert sets.pack_header == next_pack


def test_inspector_reads_mpeg2_pack_and_pts_bearing_pes_headers() -> None:
    pack = bytes.fromhex("000001ba4400040004018666cff8")
    elementary = b"".join(b"\x00\x00\x01" + unit for unit in (VPS, SPS, PPS, b"\x26\x01\x80"))
    pes = b"\x00\x00\x01\xe0" + (len(elementary) + 8).to_bytes(2, "big")
    pes += b"\x80\x80\x05\x21\x00\x01\x00\x01" + elementary
    inspector = ProgramStreamInspector()

    inspector.feed(pack + pes)
    sets = inspector.snapshot()

    assert sets is not None and sets.complete
    assert sets.pack_header == pack


def test_inspector_keeps_distinct_parameter_sets_of_the_same_type() -> None:
    second_sps, second_pps = SPS_1080, PPS_1
    elementary = b"".join(
        b"\x00\x00\x01" + unit
        for unit in (VPS, SPS, second_sps, PPS, second_pps, b"\x26\x01\x80")
    )
    inspector = ProgramStreamInspector()
    inspector.feed(PACK + _pes(elementary))

    sets = inspector.snapshot()

    assert sets is not None and sets.complete
    assert sets.vps == (VPS,)
    assert sets.sps == (SPS, second_sps)
    assert sets.pps == (PPS, second_pps)


def test_prelude_is_a_timestamped_video_pes_inside_a_pack() -> None:
    inspector = ProgramStreamInspector()
    inspector.feed(_source())
    sets = inspector.flush()
    assert sets is not None

    prelude = make_prelude(sets)
    assert prelude.startswith(PACK + START + b"\xe0")
    assert prelude[18:26] == b"\x80\x80\x05\x21\x00\x01\x00\x01"
    assert prelude[26:] == sets.as_annex_b()


def test_ffmpeg_decodes_a_real_hevc_program_stream_after_prelude_injection() -> None:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        pytest.skip("ffmpeg and ffprobe are needed for the program-stream integration check")
    generated = subprocess.run(  # noqa: S603 - executable is resolved from PATH; argv is fixed
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-frames:v",
            "5",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx265",
            "-x265-params",
            "log-level=error:keyint=5:repeat-headers=1",
            "-c:a",
            "mp2",
            "-ar",
            "48000",
            "-f",
            "mpeg",
            "pipe:1",
        ],
        capture_output=True,
        check=False,  # noqa: S603 - executable is resolved from PATH; argv is fixed
    )
    if generated.returncode:
        pytest.skip("this ffmpeg build cannot generate a synthetic HEVC program stream")

    inspector = ProgramStreamInspector()
    for offset in range(0, len(generated.stdout), 4096):
        inspector.feed(generated.stdout[offset : offset + 4096])
    sets = inspector.flush()
    assert sets is not None and sets.complete
    joined = subprocess.run(  # noqa: S603 - executable is resolved from PATH; argv is fixed
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-map",
            "0",
            "-c:v",
            "copy",
            "-bsf:v",
            "filter_units=remove_types=32|33|34",
            "-f",
            "mpeg",
            "pipe:1",
        ],
        input=generated.stdout,
        capture_output=True,
        check=False,  # noqa: S603 - executable is resolved from PATH; argv is fixed
    )
    if joined.returncode:
        pytest.skip("this ffmpeg build cannot strip HEVC parameter sets from MPEG-PS")
    join_inspector = ProgramStreamInspector()
    join_inspector.feed(joined.stdout)
    assert join_inspector.flush() is None, "the mid-GOP fixture still carries parameter sets"
    payload = make_prelude(sets) + joined.stdout

    decoded = subprocess.run(  # noqa: S603 - executable is resolved from PATH; argv is fixed
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "null", "-"],
        input=payload,
        capture_output=True,
        check=False,  # noqa: S603 - executable is resolved from PATH; argv is fixed
    )
    probed = subprocess.run(  # noqa: S603 - executable is resolved from PATH; argv is fixed
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,width,height",
            "-of",
            "default=nw=1",
            "pipe:0",
        ],
        input=payload,
        capture_output=True,
        check=False,  # noqa: S603 - executable is resolved from PATH; argv is fixed
    )
    assert decoded.returncode == 0, decoded.stderr.decode(errors="replace")
    assert probed.returncode == 0, probed.stderr.decode(errors="replace")
    assert b"codec_name=hevc" in probed.stdout
    assert b"codec_name=mp2" in probed.stdout
    assert b"width=160" in probed.stdout and b"height=90" in probed.stdout


# -- parameter sets that do not read -----------------------------------------------------------
#
# Issue #2: a camera with video encryption on keeps each NAL header and encrypts what follows.
# The inspector used to keep such units on their header alone, the session cached them, and
# every join was handed sets FFmpeg refuses. Now they are counted and refused.


def _scrambled(unit: bytes) -> bytes:
    """`unit` with its header kept and its body replaced, the way encryption leaves it."""
    return unit[:2] + bytes((index * 151 + 89) & 0xFF for index in range(len(unit) - 2))


def test_parameter_sets_that_do_not_read_are_refused_and_counted() -> None:
    inspector = ProgramStreamInspector()
    elementary = b"".join(START + _scrambled(unit) for unit in (VPS, SPS, PPS, b"\x26\x01\x80"))

    inspector.feed(PACK + _pes(elementary))

    assert inspector.snapshot() is None
    assert inspector.flush() is None
    assert inspector.rejected >= 1
    assert inspector.rejection is not None and "VPS" in inspector.rejection


def test_the_old_placeholder_sets_are_exactly_what_a_decoder_refuses() -> None:
    """The fixtures 0.1.17 was tested with announce the right NAL types and carry none of the
    fields, which is how a test passed against sets FFmpeg would never open."""
    placeholders = (b"\x40\x01\x0c\x01", b"\x42\x01\x01", b"\x44\x01\xc0")
    inspector = ProgramStreamInspector()

    inspector.feed(PACK + _pes(b"".join(START + unit for unit in placeholders)))

    assert inspector.flush() is None
    assert inspector.rejected == 2  # the VPS and the SPS; that PPS happens to read


def test_sets_whose_references_do_not_resolve_are_not_complete() -> None:
    """A PPS naming an SPS the stream has not sent is the `SPS 0 does not exist` of the issue:
    the set is not handed over until the SPS it names has arrived."""
    inspector = ProgramStreamInspector()
    inspector.feed(PACK + _pes(b"".join(START + unit for unit in (VPS, PPS))))
    assert inspector.snapshot() is None

    inspector.feed(PACK + _pes(START + SPS + START + b"\x26\x01\x80"))

    sets = inspector.snapshot()
    assert sets is not None and sets.complete
    assert inspector.rejected == 0


def test_a_private_stream_pes_is_bounded_by_its_length_not_scanned_inside() -> None:
    """A look-alike video start code inside a private stream's payload raises no PES.

    private_stream_1 carries a PES length like the audio range does; reading it as an
    unknown start code and scanning inside let a `00 00 01 E0` in the private payload
    raise a fake video PES, and the inspector walked its ciphertext as elementary
    video. Bounded by its real length, the payload is none of the inspector's.
    """
    noise = b"\x71\x72" + b"\x00\x00\x01\xe0\x00\x19" + b"\x81\x82\x83" + b"\x99" * 20
    private = b"\x00\x00\x01\xbd" + (len(noise) + 3).to_bytes(2, "big") + b"\x80\x00\x00" + noise

    inspector = ProgramStreamInspector()
    video = b"".join(START + u for u in (VPS, SPS, PPS))
    sets = inspector.feed(PACK + private + PACK + _pes(video)) or inspector.flush()

    assert sets is not None and sets.complete
    assert inspector.rejected == 0


def test_the_next_system_start_ends_a_packet_at_private_stream_too() -> None:
    """An unbounded packet ends at private_stream_1: it is a system-layer packet."""
    head = b"\x00\x00\x01\xe0\x00\x00\x80\x00\x00"
    payload = b"\x01\x02"
    after = b"\x00\x00\x01\xbd\x00\x05\x80\x00\x00"

    assert _next_system_start(head + payload + after, len(head)) == len(head) + len(payload)


def test_an_h264_set_is_complete_without_a_vps() -> None:
    """The VTM stream head carries H.264 SPS/PPS with no VPS; completeness is per codec."""

    h264 = ParameterSets(
        0xE0, PACK, (), (b"\x67\x42\x00\x1e\x95\xa8\xc0\x4b\x20",), (b"\x68\xee\x31\x12",),
        codec="h264",
    )
    hevc = ParameterSets(0xE0, PACK, (VPS,), (SPS,), (PPS,))

    assert h264.complete
    assert hevc.complete
    assert not ParameterSets(0xE0, PACK, (), (SPS,), (PPS,)).complete


def test_an_h264_prelude_wraps_the_sets_in_a_pack() -> None:
    sets = ParameterSets(
        0xE0, PACK, (), (b"\x67\x42\x00\x1e\x95\xa8\xc0\x4b\x20",), (b"\x68\xee\x31\x12",),
        codec="h264",
    )

    prelude = make_prelude(sets)

    assert prelude.startswith(PACK + b"\x00\x00\x01\xe0")
    assert prelude.endswith(
        b"\x00\x00\x00\x01\x67\x42\x00\x1e\x95\xa8\xc0\x4b\x20"
        b"\x00\x00\x00\x01\x68\xee\x31\x12"
    )


def test_the_inspector_exposes_its_framing_for_a_head_prelude() -> None:
    """A prelude built from the handshake's head needs the stream's own pack and stream id."""

    inspector = ProgramStreamInspector()
    inspector.feed(_source())

    assert inspector.pack_header == PACK
    assert inspector.video_stream_id == 0xE0


def test_the_default_pack_header_reads_as_a_pack() -> None:
    """A join whose prefix holds no pack header still gets one: the parser accepts the default."""

    inspector = ProgramStreamInspector()
    inspector.feed(DEFAULT_PACK_HEADER)

    assert inspector.pack_header == DEFAULT_PACK_HEADER


def test_ffmpeg_decodes_a_real_h264_program_stream_after_prelude_injection() -> None:
    """The CPD5 shape: an H.264 program stream that never repeats its sets in-band.

    The handshake's head is the join's only opening there, so the prelude has to carry
    a stream FFmpeg can open on its own -- no camera, no cache, just the sets and the
    framing this module writes around them.
    """
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        pytest.skip("ffmpeg and ffprobe are needed for the program-stream integration check")
    generated = subprocess.run(  # noqa: S603 - executable is resolved from PATH; argv is fixed
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=5",
            "-frames:v",
            "30",
            "-c:v",
            "libx264",
            "-x264-params",
            "log-level=error:keyint=25",
            "-f",
            "mpeg",
            "pipe:1",
        ],
        capture_output=True,
        check=False,  # noqa: S603 - executable is resolved from PATH; argv is fixed
    )
    if generated.returncode:
        pytest.skip("this ffmpeg build cannot generate a synthetic H.264 program stream")

    # The sets the handshake would have carried: the ones the stream opened with.
    import base64  # noqa: PLC0415 - one local import the module under test owns the twin of

    from ezviz_stream_bridge import streamhead  # noqa: PLC0415 - paired with the one above

    elementary = subprocess.run(  # noqa: S603 - executable is resolved from PATH; argv is fixed
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-f",
            "h264",
            "pipe:1",
        ],
        input=generated.stdout,
        capture_output=True,
        check=False,  # noqa: S603 - executable is resolved from PATH; argv is fixed
    )
    assert elementary.returncode == 0, elementary.stderr.decode(errors="replace")
    head = streamhead.read(base64.b64encode(elementary.stdout).decode("ascii"))
    assert head is not None and head.complete and head.codec == "h264"

    joined = subprocess.run(  # noqa: S603 - executable is resolved from PATH; argv is fixed
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-map",
            "0",
            "-c:v",
            "copy",
            "-bsf:v",
            "filter_units=remove_types=7|8",
            "-f",
            "mpeg",
            "pipe:1",
        ],
        input=generated.stdout,
        capture_output=True,
        check=False,  # noqa: S603 - executable is resolved from PATH; argv is fixed
    )
    if joined.returncode:
        pytest.skip("this ffmpeg build cannot strip H.264 parameter sets from MPEG-PS")
    join_inspector = ProgramStreamInspector()
    join_inspector.feed(joined.stdout)
    assert join_inspector.flush() is None, "the mid-GOP fixture still carries parameter sets"

    sets = ParameterSets(
        join_inspector.video_stream_id or 0xE0,
        join_inspector.pack_header or DEFAULT_PACK_HEADER,
        head.vps,
        head.sps,
        head.pps,
        codec=head.codec,
    )
    payload = make_prelude(sets) + joined.stdout

    decoded = subprocess.run(  # noqa: S603 - executable is resolved from PATH; argv is fixed
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "null", "-"],
        input=payload,
        capture_output=True,
        check=False,  # noqa: S603 - executable is resolved from PATH; argv is fixed
    )
    probed = subprocess.run(  # noqa: S603 - executable is resolved from PATH; argv is fixed
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,width,height",
            "-of",
            "default=nw=1",
            "pipe:0",
        ],
        input=payload,
        capture_output=True,
        check=False,  # noqa: S603 - executable is resolved from PATH; argv is fixed
    )
    assert decoded.returncode == 0, decoded.stderr.decode(errors="replace")
    assert probed.returncode == 0, probed.stderr.decode(errors="replace")
    assert b"codec_name=h264" in probed.stdout


# -- H.264: the sets have to read, and the bytes have to be the wire's --------------------------
#
# The H.264 findings: PS-01 (units behind four-byte delimiters carried the next
# delimiter's leading zero), PS-02 (an SPS was accepted on its header byte and the
# profile byte behind it, which one encrypted body in sixteen still clears) and PS-03
# (the pending PPS list sat outside the cache's byte accounting).

# The CPD5 doorphone's own head set, as the streamhead tests carry it: bytes a real
# camera sent, which is what the validator has to keep accepting.
H264_SPS = b"\x67\x42\x00\x1e\x95\xa8\xc0\x4b\x20"
H264_PPS = b"\x68\xee\x31\x12"


def test_units_behind_four_byte_start_codes_arrive_as_the_wire_sent_them() -> None:
    """PS-01: a four-byte delimiter is the three-byte one with a zero in front, so the
    three-byte scan found each unit's end inside the next delimiter, and every unit
    carried the next one's leading zero as its own last byte."""
    elementary = b"".join(b"\x00\x00\x00\x01" + unit for unit in (VPS, SPS, PPS))
    inspector = ProgramStreamInspector()
    sets = inspector.feed(PACK + _pes(elementary)) or inspector.flush()
    assert sets is not None and sets.complete
    assert (sets.vps, sets.sps, sets.pps) == ((VPS,), (SPS,), (PPS,))

    h264 = b"".join(b"\x00\x00\x00\x01" + unit for unit in (H264_SPS, H264_PPS))
    inspector = ProgramStreamInspector()
    sets = inspector.feed(PACK + _pes(h264)) or inspector.flush()
    assert sets is not None and sets.complete
    assert sets.codec == "h264"
    assert (sets.vps, sets.sps, sets.pps) == ((), (H264_SPS,), (H264_PPS,))


def test_h264_sets_are_read_in_band_with_the_pps_before_the_sps() -> None:
    """The PPS arrives first and waits -- 0x48 is also an HEVC filler-data unit, and
    before the codec is named a lone PPS cannot be told from one -- then moves into
    the sets when the SPS that reads arrives."""
    inspector = ProgramStreamInspector()

    inspector.feed(PACK + _pes(START + H264_PPS + START + H264_SPS + START + b"\x41\x9a\x22"))

    sets = inspector.snapshot()
    assert sets is not None and sets.complete
    assert sets.codec == "h264"
    assert (sets.sps, sets.pps) == ((H264_SPS,), (H264_PPS,))
    assert (inspector.rejected, inspector.rejection) == (0, None)


def test_an_h264_sps_that_does_not_read_is_refused_and_counted() -> None:
    """PS-02: the header byte and the profile byte behind it were the whole bar, and
    one encrypted body in sixteen still clears it. The fields behind the profile byte
    are what decide, and the refusal is counted like the HEVC ones: a stream whose
    sets are all unreadable is a camera with Video Encryption on."""
    scrambled = H264_SPS[:2] + bytes((i * 151 + 89) & 0xFF for i in range(len(H264_SPS) - 2))
    inspector = ProgramStreamInspector()

    inspector.feed(PACK + _pes(START + scrambled + START + H264_PPS))

    assert inspector.snapshot() is None and inspector.flush() is None
    assert inspector.rejected >= 1
    assert inspector.rejection is not None and "SPS" in inspector.rejection


def test_an_h264_pps_that_does_not_read_never_enters_the_pending_list() -> None:
    """The pending list is the one place a type-8 unit is held before the codec is
    known; a body that does not read is not a parameter set, so it does not wait there
    -- and before the codec is named it is not counted either, because 0x48 is also an
    HEVC filler-data unit that owes no field to this reading."""
    inspector = ProgramStreamInspector()

    inspector.feed(
        PACK + _pes(START + b"\x68\x00\x00\x00" + START + H264_SPS + START + b"\x41\x9a\x22")
    )

    assert inspector.snapshot() is None  # the unreadable PPS is not a set
    assert (inspector.rejected, inspector.rejection) == (0, None)

    inspector.feed(PACK + _pes(START + H264_PPS + START + b"\x41\x9a\x22"))
    sets = inspector.snapshot()
    assert sets is not None and sets.complete
    assert sets.pps == (H264_PPS,)


def test_pending_h264_pps_bytes_are_charged_to_the_cache_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PS-03: the pending list held up to 64 units outside the byte accounting, so a
    stream that never sent an SPS could park them there uncounted, against no budget
    at all."""
    monkeypatch.setattr(mpeg_ps, "_MAX_PARAMETER_SETS_BYTES", 32)
    inspector = ProgramStreamInspector()
    elementary = b"".join(START + H264_PPS for _ in range(64))

    inspector.feed(PACK + _pes(elementary))

    held = sum(len(unit) for unit in inspector._h264_pending_pps)
    assert held <= 32, "the pending list must draw on the same budget the cache does"
    assert len(inspector._h264_pending_pps) == 8  # 32 bytes at four a unit

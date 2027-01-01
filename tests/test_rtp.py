"""Tests for the RTP depacketizer, against the bytes a real camera sent.

The fixtures are the leading packets of the CS-C8c session reported in issue #1, copied out of
its log byte by byte: two payload-type-112 packets whose header extension consumes the whole
packet, then the H.264 stream proper -- an SPS, a PPS, and the start of a fragmented IDR. The
log only carries the first 64 bytes of each packet, so the fragment bodies below are those
bytes: enough to prove the header layouts, and the continuations are built to the same layout
because the log does not contain them.
"""

from __future__ import annotations

import time

import pytest

from ezviz_stream_bridge import rtp as rtp_module
from ezviz_stream_bridge.rtp import (
    AAC_LC_16K_MONO,
    H264,
    HEVC,
    AacHbrDepacketizer,
    RtpDepacketizer,
    adts_frame,
    carries_aac_hbr,
    describe_config,
    detect_codec,
    parameter_sets,
    parse_au_section,
    set_channels,
    stream_channels,
)

START_CODE = b"\x00\x00\x00\x01"

# The value the camera puts in its RTP SSRC field -- and, byte for byte, the IDMX sentinel
# pyezvizapi's local frame parser looks for in the same place (see 0.1.6's note).
RTP_SENTINEL = b"\x55\x66\x77\x88"

# packet[0], 64 bytes: V2 P0 X1 CC0 M1 PT112, extension profile 0x0001 and 12 words long, which
# is the whole packet. No media at all.
PT112_WITH_EXTENSION = bytes.fromhex(
    "90 f0 3f b7 7c 74 80 64 55 66 77 88 00 01 00 0c 40 0e 48 4b 00 02 1a 9b ab 23 31 c8"
    " 00 ff ff ff 45 0a 1b 0f 00 be fd b4 ff ff ff ff 41 12 48 4b 00 01 02 03 04 05 06 07"
    " 08 09 0a 0b 0c 0d 0e 0f"
)

# packet[1], 44 bytes: the same shape with a 7-word extension (0x0002).
PT112_WITH_PROFILE_2 = bytes.fromhex(
    "90 f0 3f b8 7c 74 80 64 55 66 77 88 00 02 00 07 42 0e 07 10 10 ea 0a 00 05 a0 11 1f"
    " 00 00 2e e0 43 0a 00 90 fe 00 fa 03 01 f4 03 ff"
)

# packet[2], 36 bytes: PT96, and the payload opens with 0x67 -- an H.264 SPS, H.264 Main
# (profile_idc 0x4d) at level 5.0.
H264_SPS = bytes.fromhex(
    "80 60 32 03 7c 74 80 64 55 66 77 88 67 4d 00 32 8d 8d 40 14 00 5a d3 70 10 10 14 00"
    " 00 2e e0 00 05 7e 40 10"
)

# packet[3], 16 bytes: the matching PPS.
H264_PPS = bytes.fromhex(
    "80 60 32 04 7c 74 80 64 55 66 77 88 68 ee 38 80"
)

# packet[4], the first 64 of its 1152 bytes: 0x7c is FU-A, and 0x85 is a FU header with the
# start bit set and nal_unit_type 5 -- the beginning of a fragmented IDR.
H264_IDR_START = bytes.fromhex(
    "80 60 32 05 7c 74 80 64 55 66 77 88 7c 85 88 80 00 00 03 00 ea 03 00 00 03 02 1f 72"
    " 7b 00 b3 da 1d 70 14 f6 c3 ac 07 09 f2 36 1a 89 16 80 88 c4 f8 8d 22 a4 47 9b b6 b3"
    " 18 f7 af c0 38 e5 15 ce"
)

# The fragbody the start packet above actually carries: payload minus the FU indicator and the
# FU header.
IDR_START_BODY = H264_IDR_START[14:]


def rtp_packet(  # noqa: PLR0913 - one per header field the tests vary, all keyword-only
    payload: bytes,
    *,
    payload_type: int = 96,
    padding: int = 0,
    sequence: int = 0x3205,
    timestamp: int = 0x7C748064,
    ssrc: int = 0x55667788,
) -> bytes:
    """An RTP packet in the shape this camera sends: 12-byte header, then the media.

    The sequence, timestamp and SSRC are parameters because the depacketizer enforces RTP
    continuity: the fixtures number their fragments the way the camera did -- one step per
    packet, one timestamp per NAL -- where a fixed header would have every packet claim to
    be a re-use of the same sequence number.
    """
    first = 0xA0 if padding else 0x80
    body = (
        bytes([first, payload_type])
        + sequence.to_bytes(2, "big")
        + timestamp.to_bytes(4, "big")
        + ssrc.to_bytes(4, "big")
        + payload
    )
    if padding:
        body += b"\x00" * (padding - 1) + bytes([padding])
    return body


# -- codec detection -------------------------------------------------------------------


def test_the_reported_sps_identifies_h264() -> None:
    assert detect_codec(H264_SPS[12:]) == H264


def test_a_pps_alone_does_not_identify_a_codec() -> None:
    """0x48 is both an H.264 PPS and an HEVC filler-data unit: waiting for the SPS is what
    removes the ambiguity, and one packet of waiting is the price."""
    assert detect_codec(H264_PPS[12:]) is None
    assert detect_codec(bytes([0x48, 0x01])) is None
    assert detect_codec(bytes([0x68, 0xee])) is None


def test_hevc_parameter_sets_identify_hevc() -> None:
    assert detect_codec(bytes([0x40, 0x01, 0x00, 0x00])) == HEVC  # VPS
    assert detect_codec(bytes([0x42, 0x01, 0x01, 0x60])) == HEVC  # SPS
    assert detect_codec(bytes([0x44, 0x01, 0xc0])) == HEVC  # PPS


def test_a_parameter_set_inside_an_aggregate_still_identifies_the_codec() -> None:
    """RFC 6184 lets an SPS and a PPS travel in one STAP-A and RFC 7798 sends a VPS/SPS/PPS set
    in an AP, so refusing the stream over the packaging would refuse a conforming one. The
    marker alone is ambiguous -- 0x78 reads as HEVC type 60, 0x60 as H.264 type 0 -- and it is
    the unit inside that makes the reading trustworthy."""
    h264 = bytes([0x67, 0x4D, 0x00, 0x32])
    pps = bytes([0x68, 0xEE, 0x38, 0x80])
    stap_a = b"\x78" + b"".join(len(unit).to_bytes(2, "big") + unit for unit in (h264, pps))

    vps = bytes([0x40, 0x01, 0x0C, 0x01])
    hevc_sps = bytes([0x42, 0x01, 0x01, 0x60])
    ap = bytes([0x60, 0x01]) + b"".join(
        len(unit).to_bytes(2, "big") + unit for unit in (vps, hevc_sps)
    )

    assert detect_codec(stap_a) == H264
    assert detect_codec(ap) == HEVC


def test_an_aggregate_does_not_hand_the_codec_to_the_other_one() -> None:
    """The marker commits to a codec and the unit inside only has to agree with it: a STAP-A
    carrying an HEVC-looking unit is not evidence of HEVC, and the other way round."""
    hevc_sps = bytes([0x42, 0x01, 0x01, 0x60])
    h264_sps = bytes([0x67, 0x4D, 0x00, 0x32])

    assert detect_codec(b"\x78" + len(hevc_sps).to_bytes(2, "big") + hevc_sps) is None
    assert detect_codec(bytes([0x60, 0x01]) + len(h264_sps).to_bytes(2, "big") + h264_sps) is None
    assert detect_codec(b"\x78" + (3).to_bytes(2, "big") + bytes([0x41, 0x9A, 0x00])) is None


def test_the_two_headers_do_not_claim_each_other_s_units() -> None:
    """What makes each reading plausible is an ordinary unit of the other codec, and a wrong
    codec is worse than no codec at all: the demuxer, not the stream, is then what produces
    nothing.

    The guarantee holds for single-layer streams, which is every stream a camera sends. A
    layered HEVC stream could still put a layer id of 32 or more in an access-unit delimiter
    and a profile number in its second byte, and nothing short of parsing the slice data would
    tell that apart from an H.264 SPS; nothing here tries to.
    """
    # 0x41 is an H.264 P-slice (nal_ref_idc 2, nal_unit_type 1). Read as HEVC it is a VPS whose
    # layer id is 32 or more -- a layer no camera sends, and the low bit says so.
    assert detect_codec(bytes([0x41, 0x01, 0x00, 0x00])) is None
    # 0x47 is HEVC's access-unit delimiter with that same impossible layer id, and reads as an
    # H.264 SPS; 0x27 is HEVC's IDR_W_RADL and reads the same way. The profile byte is what
    # settles both: 0x01 is no profile.
    assert detect_codec(bytes([0x47, 0x01, 0x00, 0x00])) is None
    assert detect_codec(bytes([0x27, 0x01, 0x00, 0x00])) is None
    # The same header with a profile the specification has assigned is an SPS.
    assert detect_codec(bytes([0x27, 0x4D, 0x00, 0x32])) == H264
    # An aggregate marker with that low bit set is an H.264 slice, not an HEVC AP.
    assert detect_codec(bytes([0x61, 0x01, 0x00, 0x04, 0x42, 0x01, 0x01, 0x60])) is None


def test_a_parameter_set_is_found_anywhere_inside_an_aggregate() -> None:
    """The parameter sets sit at the front of an aggregate by convention, not by rule, so
    stopping at the first unit would refuse a conforming stream over where its SPS happened
    to be bundled."""
    pps = bytes([0x68, 0xEE, 0x38, 0x80])
    sps = bytes([0x67, 0x4D, 0x00, 0x32])
    payload = b"\x78" + b"".join(len(unit).to_bytes(2, "big") + unit for unit in (pps, sps))

    assert detect_codec(payload) == H264


def test_a_fragment_open_when_the_stream_ends_is_counted() -> None:
    """A NAL whose end fragment never arrived is media that did not make it out, and this
    module's rule is that such a loss is a number rather than silence. Counting it twice would
    be its own kind of lie."""
    depacketizer = RtpDepacketizer(H264)

    assert depacketizer.feed(rtp_packet(b"\x7c\x85" + b"\xaa" * 4)) == b""
    assert depacketizer.dropped == 0, "nothing is lost while the fragment is still open"

    depacketizer.flush()
    assert depacketizer.dropped == 1
    depacketizer.flush()
    assert depacketizer.dropped == 1


def test_another_payload_type_is_not_this_elementary_stream() -> None:
    """The CS-C8c sends its metadata under payload type 112 on the same RTP session as the
    video. Once the codec has been identified from payload type 96, nothing else is this
    stream, whatever its bytes happen to look like."""
    depacketizer = RtpDepacketizer(H264, payload_type=96)

    assert depacketizer.feed(H264_SPS) == START_CODE + H264_SPS[12:]
    assert depacketizer.feed(rtp_packet(b"\x67\x4d\x00\x32", payload_type=112)) == b""
    assert depacketizer.skipped == 1
    assert depacketizer.dropped == 0, "another payload type is not an unreadable packet"


def test_the_breakdown_counts_every_type_the_unwrap_accepted() -> None:
    """The skipped count says how much of another payload type was dropped and nothing about
    what it was. These are the bytes that say: a packet whose extension consumes it is a packet
    of its type and not of the elementary stream, and the first packet that carried media is the
    one worth printing, because the ones before it are the ones that say nothing."""
    depacketizer = RtpDepacketizer(H264, payload_type=96)

    depacketizer.feed(PT112_WITH_EXTENSION)
    depacketizer.feed(rtp_packet(b"\xff\xf1\x50\x80\x00", payload_type=112))
    depacketizer.feed(rtp_packet(b"\x67\x4d\x00\x32", payload_type=96))

    stats = {stat.payload_type: stat for stat in depacketizer.payload_types}
    metadata = stats[112]
    assert (metadata.packets, metadata.media) == (2, 1), "the empty packet is counted there"
    assert (metadata.smallest, metadata.largest) == (5, 5)
    assert metadata.payload == b"\xff\xf1\x50\x80\x00"
    assert metadata.header[:2] == bytes([0x80, 112])
    video = stats[96]
    assert (video.packets, video.media) == (1, 1)
    assert video.payload == bytes.fromhex("67 4d 00 32")


def test_the_breakdown_is_ordered_by_volume() -> None:
    """The type worth looking at is the one that carried the most packets, whatever its
    number; and one type is still one entry, because "this session carried only the elementary
    stream" is the answer that rules a second stream out."""
    depacketizer = RtpDepacketizer(H264, payload_type=96)
    depacketizer.feed(H264_SPS)
    depacketizer.feed(PT112_WITH_EXTENSION)
    depacketizer.feed(PT112_WITH_PROFILE_2)

    assert [stat.payload_type for stat in depacketizer.payload_types] == [112, 96]

    single = RtpDepacketizer(H264, payload_type=96)
    single.feed(H264_SPS)
    assert [stat.payload_type for stat in single.payload_types] == [96]
    assert single.payload_types[0].header == H264_SPS[:12]


def test_without_a_payload_type_nothing_is_filtered() -> None:
    """The type is only enforced when the caller knows it; a depacketizer built without one
    must not start inventing a filter of its own."""
    depacketizer = RtpDepacketizer(H264)

    assert depacketizer.feed(rtp_packet(b"\x67\x4d\x00\x32", payload_type=112)) != b""
    assert depacketizer.skipped == 0


def test_detection_refuses_to_guess() -> None:
    """A slice or a fragment says nothing on its own: the two codecs number them differently
    and the bytes collide, which is exactly how a session would pick the wrong demuxer."""
    assert detect_codec(b"") is None
    assert detect_codec(b"\x67") is None  # one byte is not enough to read a profile
    assert detect_codec(b"\x80\x01\x00\x00") is None  # forbidden_zero_bit set
    assert detect_codec(bytes([0x65, 0x88, 0x80, 0x00])) is None  # H.264 IDR, no parameter set
    assert detect_codec(bytes([0x42, 0x00, 0x01])) is None  # HEVC type with temporal id 0


# -- the reported packets ---------------------------------------------------------------


def test_the_metadata_packets_carry_no_media() -> None:
    depacketizer = RtpDepacketizer(H264)
    assert depacketizer.feed(PT112_WITH_EXTENSION) == b""
    assert depacketizer.feed(PT112_WITH_PROFILE_2) == b""
    assert depacketizer.dropped == 0, "a packet the camera meant to send is not a drop"


def test_the_parameter_sets_become_annex_b() -> None:
    depacketizer = RtpDepacketizer(H264)
    assert depacketizer.feed(H264_SPS) == START_CODE + H264_SPS[12:]
    assert depacketizer.feed(H264_PPS) == START_CODE + H264_PPS[12:]
    assert depacketizer.dropped == 0


def test_the_reported_fragment_reassembles_into_its_idr() -> None:
    """The start packet carries 0x7c 0x85: FU-A with the start bit set and nal_unit_type 5.
    The NAL header that comes back out is the FU indicator's F and NRI plus that type, which
    is 0x65 -- an IDR."""
    depacketizer = RtpDepacketizer(H264)
    middle = rtp_packet(b"\x7c\x05" + b"\x11" * 8, sequence=0x3206)
    end = rtp_packet(b"\x7c\x45" + b"\x22" * 4, sequence=0x3207)

    assert depacketizer.feed(H264_IDR_START) == b"", "a fragment is not a NAL until it ends"
    assert depacketizer.feed(middle) == b""
    assert depacketizer.feed(end) == (
        START_CODE + b"\x65" + IDR_START_BODY + b"\x11" * 8 + b"\x22" * 4
    )
    assert depacketizer.dropped == 0


# -- fragmentation edges -----------------------------------------------------------------


def test_a_continuation_without_a_start_is_dropped() -> None:
    """RFC 6184 requires a NAL's fragments to be consecutive, so a continuation with no start
    seen has nothing to attach to. Dropping it is the only honest reading; emitting it would
    hand FFmpeg a NAL header invented from a mid-stream byte."""
    depacketizer = RtpDepacketizer(H264)

    assert depacketizer.feed(rtp_packet(b"\x7c\x05" + b"\xaa" * 4)) == b""
    assert depacketizer.dropped == 1


def test_a_new_start_abandons_the_fragment_in_progress() -> None:
    depacketizer = RtpDepacketizer(H264)
    assert depacketizer.feed(rtp_packet(b"\x7c\x85\xaa\xbb", sequence=1)) == b""
    assert depacketizer.feed(rtp_packet(b"\x7c\x85\xcc\xdd", sequence=2)) == b""
    assert depacketizer.dropped == 1, "the abandoned NAL was lost, and that is worth counting"

    assert depacketizer.feed(rtp_packet(b"\x7c\x45\xee", sequence=3)) == (
        START_CODE + b"\x65\xcc\xdd\xee"
    )


def test_a_fragment_that_never_ends_is_abandoned(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stream that never sets the end bit must not grow the buffer without limit; the size
    bound is the only thing standing between a broken camera and the process's memory."""
    monkeypatch.setattr(rtp_module, "_MAX_NAL_BYTES", 8)
    depacketizer = RtpDepacketizer(H264)

    assert depacketizer.feed(rtp_packet(b"\x7c\x85" + b"\x00" * 4)) == b""
    assert depacketizer.feed(rtp_packet(b"\x7c\x05" + b"\x00" * 8)) == b""
    assert depacketizer.dropped == 1
    # The buffer is gone, so the end of that NAL cannot resurrect it.
    assert depacketizer.feed(rtp_packet(b"\x7c\x45" + b"\x00" * 2)) == b""


# -- RTP continuity (RFC 3550 5.1) -------------------------------------------------------


def test_a_sequence_gap_discards_the_open_fragment() -> None:
    """M-6: a continuation that arrives after a gap is not the next piece of the NAL.

    RFC 6184 requires the fragments of a NAL to be consecutive, and the packets this one
    skipped carried the middle of it: appending the tail anyway is how a NAL with holes in
    it reaches FFmpeg wearing a valid header. Both losses are counted -- the fragment that
    cannot be completed, and the tail that arrives with nothing left to join -- and the
    end that follows finds no third."""
    depacketizer = RtpDepacketizer(H264)

    assert depacketizer.feed(rtp_packet(b"\x7c\x85" + b"\xaa" * 4, sequence=1)) == b""
    assert depacketizer.feed(rtp_packet(b"\x7c\x05" + b"\xbb" * 4, sequence=4)) == b""
    assert depacketizer.dropped == 2, "the holed fragment and its orphaned tail are two losses"
    assert depacketizer.feed(rtp_packet(b"\x7c\x45" + b"\xcc", sequence=5)) == b""
    assert depacketizer.dropped == 3


def test_a_timestamp_change_discards_the_open_fragment() -> None:
    """The RTP timestamp is the sampling instant of the NAL being carried, so a different
    one mid-fragment is a NAL boundary this stream never delivered: the open fragment
    belongs to the previous NAL and can no longer be completed."""
    depacketizer = RtpDepacketizer(H264)

    assert depacketizer.feed(
        rtp_packet(b"\x7c\x85" + b"\xaa" * 4, sequence=1, timestamp=90000)
    ) == b""
    assert depacketizer.feed(
        rtp_packet(b"\x7c\x85" + b"\xbb" * 4, sequence=2, timestamp=90300)
    ) == b""
    assert depacketizer.dropped == 1, "the fragment of the previous instant was lost"
    assert depacketizer.feed(
        rtp_packet(b"\x7c\x45" + b"\xcc", sequence=3, timestamp=90300)
    ) == (START_CODE + b"\x65" + b"\xbb" * 4 + b"\xcc"), "the new NAL is left intact"


def test_a_continuation_from_another_ssrc_does_not_join_the_fragment() -> None:
    """Another SSRC is another stream entirely, whatever its continuation claims: the
    fragments of two sources arriving interleaved would otherwise be spliced into a NAL
    that never existed."""
    depacketizer = RtpDepacketizer(H264)

    assert depacketizer.feed(rtp_packet(b"\x7c\x85" + b"\xaa" * 4, sequence=1, ssrc=1)) == b""
    assert depacketizer.feed(
        rtp_packet(b"\x7c\x05" + b"\xbb" * 4, sequence=2, ssrc=2)
    ) == b""
    assert depacketizer.dropped == 2, (
        "the open fragment was discarded, and the foreign continuation had nothing to join"
    )
    assert depacketizer.feed(rtp_packet(b"\x7c\x45" + b"\xcc", sequence=3, ssrc=1)) == b""
    assert depacketizer.dropped == 3


def test_a_continuation_naming_another_nal_does_not_join_the_fragment() -> None:
    """RTP-03: the FU header names the NAL its payload belongs to, and a continuation
    naming a different one is the fragment of another NAL interleaved on the same route --
    not this one's next piece. H.264 first, where the reconstructed header is one byte."""
    depacketizer = RtpDepacketizer(H264)

    assert depacketizer.feed(rtp_packet(b"\x7c\x85" + b"\xaa" * 4, sequence=1)) == b""
    # 0x05: a continuation of nal_unit_type 5. 0x01: of type 1, a different NAL entirely.
    assert depacketizer.feed(rtp_packet(b"\x7c\x01" + b"\xbb", sequence=2)) == b""
    assert depacketizer.dropped == 1, "the fragment of the abandoned type is a lost NAL"
    assert depacketizer.feed(rtp_packet(b"\x7c\x45" + b"\xcc", sequence=3)) == b""
    assert depacketizer.dropped == 2


def test_an_hevc_continuation_whose_header_bytes_differ_does_not_join_the_fragment() -> None:
    """RTP-03, HEVC side: the continuation's payload header has to match the fragment's
    reconstructed one -- F and the layer id in the first byte, the rest of the header in
    the second. pyezvizapi compares the same bytes."""
    depacketizer = RtpDepacketizer(HEVC)

    assert depacketizer.feed(rtp_packet(b"\x62\x01\x85" + b"\xaa" * 4, sequence=1)) == b""
    # A continuation of the same NAL type whose temporal id byte differs: another NAL.
    assert depacketizer.feed(rtp_packet(b"\x62\x02\x45" + b"\xbb", sequence=2)) == b""
    assert depacketizer.dropped == 1
    # The continuation of another type (FU header 0x44) is refused for the same reason.
    assert depacketizer.feed(rtp_packet(b"\x62\x01\x44" + b"\xbb", sequence=3)) == b""
    assert depacketizer.dropped == 2


def test_a_retransmission_is_read_once() -> None:
    """A packet the relay delivers twice is one NAL, not two: the second copy is ignored
    rather than emitted again, the way pyezvizapi's continuity reads it."""
    packet = rtp_packet(b"\x67\x4d\x00\x32")
    depacketizer = RtpDepacketizer(H264)

    assert depacketizer.feed(packet) == START_CODE + b"\x67\x4d\x00\x32"
    assert depacketizer.feed(packet) == b""
    assert depacketizer.dropped == 0, "a retransmission is not a loss"


def test_a_reused_sequence_with_different_bytes_is_a_conflict() -> None:
    """A sequence number re-used for different bytes is a broken stream, not a packet in
    order: whatever was being reassembled under that number cannot be completed, and the
    state is not advanced -- the packet is refused, not adopted as the new head."""
    depacketizer = RtpDepacketizer(H264)

    assert depacketizer.feed(rtp_packet(b"\x7c\x85" + b"\xaa", sequence=7)) == b""
    assert depacketizer.feed(rtp_packet(b"\x7c\x05" + b"\xbb", sequence=7)) == b""
    assert depacketizer.dropped == 1, "the fragment under the reused sequence was lost"
    assert depacketizer.feed(rtp_packet(b"\x7c\x45" + b"\xcc", sequence=8)) == b""
    assert depacketizer.dropped == 2, "the end closes a fragment that is no longer there"


def test_the_routes_are_numbered_separately_under_a_shared_ssrc() -> None:
    """The CS-C8c's metadata counts its own sequence numbers while sitting on the video's
    SSRC: the continuity state is keyed by payload type as well, or the video would read
    as reordered after any metadata burst and the SPS this module exists to catch would be
    dropped as a late packet."""
    depacketizer = RtpDepacketizer(H264, payload_type=96)

    assert depacketizer.feed(rtp_packet(b"", payload_type=112, sequence=0x3FB7)) == b""
    assert depacketizer.feed(rtp_packet(b"", payload_type=112, sequence=0x3FB8)) == b""
    assert depacketizer.feed(H264_SPS) == START_CODE + H264_SPS[12:]
    assert depacketizer.feed(H264_PPS) == START_CODE + H264_PPS[12:]
    assert depacketizer.dropped == 0
    assert depacketizer.skipped == 0, "the empty packets are not another stream's media"


def test_scrambled_fragment_streams_never_reassemble_an_invalid_nal() -> None:
    """Two thousand scrambled fragment streams, the same shape of guard as the HEVC
    validator's own false-pass test: the relay payload is untrusted, and every path the
    scrambler can reach has to end in a dropped counter or a NAL whose reconstructed
    header is one a fragment is allowed to build -- never a reserved type, and never an
    exception. A reader that trusted the FU header's type would fail this within a few
    dozen streams."""
    seed = 12345
    invalid = 0
    for _ in range(2000):
        codec = H264 if seed & 0x100 else HEVC
        depacketizer = RtpDepacketizer(codec)
        for sequence in range(1 + (seed >> 12) % 6):
            seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
            fu_type = (seed >> 16) & 0x3F
            flags = (seed >> 8) & 0xC0
            gap = (seed >> 4) & 0x03
            if codec == H264:
                payload = bytes((0x7C, flags | (fu_type & 0x1F))) + bytes((seed >> 16) & 0xFF)
            else:
                payload = bytes((0x62, 0x01, flags | fu_type)) + bytes((seed >> 16) & 0xFF)
            for unit in depacketizer.feed(
                rtp_packet(payload, sequence=sequence * (1 + gap))
            ).split(START_CODE):
                if not unit:
                    continue
                nal_type = unit[0] & 0x1F if codec == H264 else (unit[0] >> 1) & 0x3F
                if codec == H264 and not 0 < nal_type <= 23:
                    invalid += 1
                if codec == HEVC and nal_type >= 48:
                    invalid += 1
        depacketizer.flush()
    assert invalid == 0


# -- forbidden and out-of-range fragment headers (RTP-03) -------------------------------


def test_a_fu_packet_claiming_start_and_end_is_dropped() -> None:
    """RFC 6184 5.8 and RFC 7798 4.4.3 both forbid a fragment packet with the start and
    end bits together: it claims to be a whole NAL wearing a fragment header, and the
    header that would come out of it is invented from bytes that never said what the NAL
    was. Neither codec's reader may emit one."""
    h264 = RtpDepacketizer(H264)
    assert h264.feed(rtp_packet(b"\x7c\xc5" + b"\xaa" * 4)) == b""
    assert h264.dropped == 1

    hevc = RtpDepacketizer(HEVC)
    assert hevc.feed(rtp_packet(b"\x62\x01\xc5" + b"\xaa" * 4)) == b""
    assert hevc.dropped == 1


def test_a_fragment_start_naming_a_reserved_nal_type_is_dropped() -> None:
    """The NAL a fragment reassembles into is named by the FU header's type field, and
    24-31 in H.264 -- the aggregates, the FU forms and the reserved range -- are packet
    headers, not NALs. In HEVC the same holds from 48 up. A start claiming one is dropped
    before it can open a fragment whose header could never be legal."""
    h264 = RtpDepacketizer(H264)
    assert h264.feed(rtp_packet(b"\x7c\x9c" + b"\xaa" * 4, sequence=1)) == b"", "type 28"
    assert h264.feed(rtp_packet(b"\x7c\x98" + b"\xaa" * 4, sequence=2)) == b"", "type 24, STAP-A"
    assert h264.feed(rtp_packet(b"\x7c\xff" + b"\xaa" * 4, sequence=3)) == b"", "type 31, reserved"
    assert h264.dropped == 3
    # The fragment it claimed to start was never opened, so nothing can be completed.
    assert h264.feed(rtp_packet(b"\x7c\x45" + b"\xcc", sequence=4)) == b""
    assert h264.dropped == 4

    hevc = RtpDepacketizer(HEVC)
    assert hevc.feed(rtp_packet(b"\x62\x01\xb0" + b"\xaa" * 4, sequence=1)) == b""
    assert hevc.feed(rtp_packet(b"\x62\x01\xb1" + b"\xaa" * 4, sequence=2)) == b""
    assert hevc.dropped == 2, "type 48 is the AP and 49 the FU itself: neither is a NAL"


# -- the parameter-set prelude (M-7) ------------------------------------------------------


def test_the_prelude_carries_the_sets_and_not_the_slices() -> None:
    """Only the parameter sets become the prelude: the slices around them are what the
    join has to be opened ahead of, not opened with."""
    packets = (
        H264_SPS,
        H264_PPS,
        H264_IDR_START,
        rtp_packet(b"\x7c\x05" + b"\x11" * 8, sequence=0x3206),
        rtp_packet(b"\x7c\x45" + b"\x22" * 4, sequence=0x3207),
    )

    assert parameter_sets(packets, H264, 96) == (
        START_CODE + H264_SPS[12:] + START_CODE + H264_PPS[12:]
    )


def test_the_prelude_scan_survives_a_hundred_thousand_tiny_nals() -> None:
    """M-7: the prelude scan used to re-slice the remaining buffer once per unit, which
    over the 4 MiB the parameter-set wait may buffer is O(units x bytes) of copying a
    relay controls the shape of. A hundred thousand small units is the shape that used to
    take minutes; the single-pass scan has to read them in seconds, sequences wrapping at
    65536 included, and still find the sets at the end."""
    started = time.monotonic()
    packets = [
        rtp_packet(b"\x41\x9a\x00" + bytes(24), sequence=offset & 0xFFFF)
        for offset in range(100_000)
    ]
    packets.append(rtp_packet(H264_SPS[12:], sequence=100_000 & 0xFFFF))
    packets.append(rtp_packet(H264_PPS[12:], sequence=100_001 & 0xFFFF))

    prelude = parameter_sets(packets, H264, 96)

    assert prelude == START_CODE + H264_SPS[12:] + START_CODE + H264_PPS[12:]
    elapsed = time.monotonic() - started
    # Generous on purpose: the bound separates the two algorithms, not two machines --
    # the re-slicing scan copies ~200 GB where this one reads 4 MiB once.
    assert elapsed < 10.0, f"the scan took {elapsed:.1f}s over 100k units"





# -- aggregation and other packet forms --------------------------------------------------


def test_a_stap_a_is_split_into_its_nal_units() -> None:
    units = [bytes([0x67, 0x4D, 0x00, 0x32]), bytes([0x68, 0xEE, 0x38, 0x80])]
    payload = b"\x78" + b"".join(len(unit).to_bytes(2, "big") + unit for unit in units)

    assert RtpDepacketizer(H264).feed(rtp_packet(payload)) == b"".join(
        START_CODE + unit for unit in units
    )


def test_a_truncated_aggregate_keeps_the_complete_units() -> None:
    payload = b"\x78" + (3).to_bytes(2, "big") + b"\x67\x01\x02" + b"\x00\x09\x68"

    depacketizer = RtpDepacketizer(H264)
    assert depacketizer.feed(rtp_packet(payload)) == START_CODE + b"\x67\x01\x02"
    assert depacketizer.dropped == 1


def test_padding_is_stripped_before_the_nal_is_read() -> None:
    depacketizer = RtpDepacketizer(H264)
    assert depacketizer.feed(rtp_packet(b"\x67\x4d\x00\x32", padding=8)) == (
        START_CODE + b"\x67\x4d\x00\x32"
    )


def test_a_packet_that_is_not_rtp_is_dropped() -> None:
    depacketizer = RtpDepacketizer(H264)
    assert depacketizer.feed(b"\x11" * 40) == b""
    assert depacketizer.dropped == 1


def test_an_unsupported_packet_form_is_dropped() -> None:
    """FU-B and the reserved types are counted, not misread as a slice."""
    depacketizer = RtpDepacketizer(H264)
    assert depacketizer.feed(rtp_packet(b"\x7d\x85\xaa", sequence=1)) == b""  # type 29, FU-B
    assert depacketizer.feed(rtp_packet(b"\xfe\x00\x00", sequence=2)) == b""  # type 30, reserved
    assert depacketizer.dropped == 2


# -- HEVC --------------------------------------------------------------------------------


def test_an_hevc_fragment_reassembles_with_its_two_byte_header() -> None:
    """HEVC's header is F, type and the top of the layer id in one byte and the rest of the
    layer id plus the temporal id in the next; a fragment rebuilds the type and keeps the
    rest (RFC 7798 4.4.3)."""
    depacketizer = RtpDepacketizer(HEVC)

    assert depacketizer.feed(rtp_packet(b"\x62\x01\x85" + b"\xaa" * 4, sequence=1)) == b""
    assert depacketizer.feed(rtp_packet(b"\x62\x01\x45" + b"\xbb", sequence=2)) == (
        START_CODE + b"\x0a\x01" + b"\xaa" * 4 + b"\xbb"
    )
    assert depacketizer.dropped == 0


def test_an_hevc_aggregate_is_split_into_its_nal_units() -> None:
    units = [bytes([0x42, 0x01, 0x01, 0x60]), bytes([0x44, 0x01, 0xc0])]
    payload = b"\x60\x01" + b"".join(len(unit).to_bytes(2, "big") + unit for unit in units)

    assert RtpDepacketizer(HEVC).feed(rtp_packet(payload)) == b"".join(
        START_CODE + unit for unit in units
    )


def test_an_hevc_single_nal_unit_keeps_its_own_two_byte_header() -> None:
    nal = bytes([0x42, 0x01, 0x01, 0x60, 0x00])
    assert RtpDepacketizer(HEVC).feed(rtp_packet(nal)) == START_CODE + nal


# -- RFC 3640 audio (MPEG4-GENERIC, AAC-hbr) -------------------------------------------


def au_section(units: list[bytes]) -> bytes:
    """The AU header section an AAC-hbr sender puts in front of these Access Units.

    A 16-bit bit-length, then one 13-bit size beside a 3-bit index per unit, then the units.
    """
    headers = b"".join(
        ((len(unit) << 3) | index).to_bytes(2, "big") for index, unit in enumerate(units)
    )
    return (len(headers) * 8).to_bytes(2, "big") + headers + b"".join(units)


def test_the_reported_audio_payload_reads_as_one_access_unit() -> None:
    """The CS-C8c's audio, read the way the family's own SDP says to read it.

    `payload=00 10 07 20 ...`: an AU-headers-length of 16 bits, then one 13-bit size beside a
    3-bit index -- 0x0720 >> 3 is 228 bytes of Access Unit at index 0, and the media starts at
    byte 4, which is what a 232-byte payload has left after four bytes of header.
    """
    unit = bytes(range(228))
    payload = bytes.fromhex("00 10 07 20") + unit

    assert parse_au_section(payload) == [unit]
    assert len(payload) == 4 + 228


def test_an_au_section_whose_sizes_do_not_add_up_is_refused() -> None:
    """The sum is the whole reading. Anything short of an exact fit is a payload that merely
    starts with two plausible bytes, and framing it would hand FFmpeg an ADTS header describing
    a frame that is not there."""
    short = (16).to_bytes(2, "big") + (228 << 3).to_bytes(2, "big") + bytes(227)

    assert parse_au_section(short) is None
    assert parse_au_section(short + b"\x00") == [bytes(228)], "one byte more and it fits"


@pytest.mark.parametrize(
    "payload",
    [
        b"",  # nothing at all
        b"\x00",  # half a length field
        b"\x00\x08" + bytes(32),  # 8 bits of AU header is not a whole one of these
        b"\x00\x10" + bytes(4),  # the section runs past the end of the payload
        b"\x00\x10\x00\x00",  # a zero-sized Access Unit
        b"\x00\xff\xff\xff\xff",  # a section far longer than any payload
    ],
)
def test_a_payload_that_is_not_an_au_section_is_refused(payload: bytes) -> None:
    assert parse_au_section(payload) is None


def test_a_multi_au_packet_yields_its_units_in_order() -> None:
    units = [bytes([1]) * 7, bytes([2]) * 9, bytes([3]) * 11]
    assert parse_au_section(au_section(units)) == units


def test_the_adts_header_is_the_one_ffmpeg_writes() -> None:
    """Observed, not built twice: for a 512-byte Access Unit at this config, FFmpeg's own ADTS
    writer emits `ff f1 60 40 40 ff fc`. Rebuilding it has to land on those seven bytes, or the
    rebuild is a second opinion about a format that already has one."""
    unit = bytes(512)

    frame = adts_frame(unit)

    assert frame[:7] == bytes.fromhex("ff f1 60 40 40 ff fc")
    assert frame[7:] == unit


def test_an_access_unit_too_large_for_adts_is_not_framable() -> None:
    """The header's length field is thirteen bits wide. Past that there is no frame to build,
    and the difference between "not audio" and "audio this cannot describe" has to be known
    before a second FFmpeg input is started on it: an input that never delivers a frame is one
    FFmpeg blocks on, so a session primed with nothing never starts."""
    assert carries_aac_hbr(au_section([bytes(8184)])) is True
    assert carries_aac_hbr(au_section([bytes(8185)])) is False


def test_adts_frame_refuses_an_access_unit_it_cannot_describe() -> None:
    """RTP-04: the callers gate on the same bound, and this is the function that would
    otherwise silently write a length field too narrow for its own frame -- the high bits
    fall off the field and the reader reads a short frame out of a long one. The boundary
    itself is pinned by the value FFmpeg's own writer accepts."""
    assert len(adts_frame(bytes(8184))) == 8184 + 7, "the largest describable AU still frames"
    with pytest.raises(ValueError, match="13-bit frame length"):
        adts_frame(bytes(8185))


def test_adts_frame_refuses_a_config_the_profile_bits_cannot_hold() -> None:
    """RTP-04: the profile is written as `object type - 1` over two bits, so a config
    naming object type 0 would underflow the field and one naming SBR (5) would wrap it.
    The constructor refuses both; this is the same guard one layer down, where a caller
    that built a frame by hand could not bypass it."""
    with pytest.raises(ValueError, match="not an ADTS profile"):
        adts_frame(bytes(16), config=0x0408)  # object type 0: the shift would underflow
    with pytest.raises(ValueError, match="not an ADTS profile"):
        adts_frame(bytes(16), config=0x2C08)  # object type 5, SBR


def test_the_audio_depacketizer_reframes_a_packet_the_way_the_camera_sent_it() -> None:
    """One packet end to end: RTP header, AU header section, Access Unit in, ADTS frame out --
    the seven bytes FFmpeg's own writer produces for the same config, in front of the same
    bytes, with the four bytes of section removed."""
    unit = bytes(range(256)) * 2
    depacketizer = AacHbrDepacketizer(payload_type=104)

    frames = depacketizer.feed(rtp_packet(au_section([unit]), payload_type=104))

    assert frames == adts_frame(unit)
    assert frames[7:] == unit
    assert (depacketizer.packets, depacketizer.aus, depacketizer.dropped) == (1, 1, 0)


def test_the_audio_depacketizer_counts_what_it_cannot_read() -> None:
    """Two different faults and two counters: a packet of another payload type is not this
    stream at all, and a payload that is not an AU header section is this bridge reading the
    format wrong. A session reporting zero of either is the evidence that it read it right,
    which is why both are numbers rather than silence."""
    depacketizer = AacHbrDepacketizer(payload_type=104)

    assert depacketizer.feed(rtp_packet(au_section([b"\x01" * 8]), payload_type=96)) == b""
    assert depacketizer.feed(rtp_packet(b"\xff\xf1\x50\x80\x00", payload_type=104)) == b""
    assert depacketizer.feed(rtp_packet(b"", payload_type=104)) == b"", "no payload, no fault"
    assert (depacketizer.skipped, depacketizer.dropped) == (1, 1)


def test_a_video_payload_is_not_read_as_audio() -> None:
    """The reading doubles as the detection, so it has to be a reading of audio rather than of
    whatever a video payload happens to look like. These are the three leading payloads of the
    reported session, and none of them is an AU header section."""
    for packet in (H264_SPS, H264_PPS, H264_IDR_START):
        assert parse_au_section(packet[12:]) is None, packet[12:20].hex(" ")


def test_a_config_adts_cannot_describe_is_refused() -> None:
    """AOT 5 is SBR and the two profile bits cannot hold it. Refusing is the point: framing it
    anyway would describe a stream a decoder would then read as something else entirely."""
    with pytest.raises(ValueError, match="not an ADTS profile"):
        AacHbrDepacketizer(config=0x2C08)


def test_describe_config_spells_out_the_family_default() -> None:
    """The one parameter of the audio path that is not in the payload, printed so it can be
    argued with: this is the value Hikvision and EZVIZ RTSP SDPs carry, and a camera that
    differs is meant to be visible in the log rather than audible on the speaker."""
    assert describe_config() == "AAC-LC, 16000 Hz, mono"
    assert describe_config(0x1210) == "AAC-LC, 44100 Hz, 2 channels"
    assert describe_config(0x1408) == describe_config()
    assert "reserved" in describe_config(0x1688)


def test_the_element_id_is_what_says_mono_or_stereo() -> None:
    """The one part of the audio configuration the payload can answer.

    An Access Unit is a raw_data_block and opens with its element id: a single channel element
    is one channel, a channel pair element is two. Measured on FFmpeg's own AAC encoder at both
    settings -- 16 of 17 frames per stream, the other one being the primer fill element below.
    """
    assert stream_channels(bytes([0b000_00000]) + bytes(4)) == 1  # SCE
    assert stream_channels(bytes([0b001_00000]) + bytes(4)) == 2  # CPE
    assert stream_channels(bytes([0b110_00000]) + bytes(4)) is None  # FIL: no channel of its own
    assert stream_channels(bytes([0b010_00000]) + bytes(4)) is None  # CCE: a coupling channel
    assert stream_channels(b"") is None


def test_set_channels_moves_only_the_channel_bits() -> None:
    """The config is one field among several: the rate and the object type have to survive."""
    stereo = set_channels(AAC_LC_16K_MONO, 2)

    assert stereo == 0x1410
    assert describe_config(stereo) == "AAC-LC, 16000 Hz, 2 channels"
    assert set_channels(stereo, 1) == AAC_LC_16K_MONO


def test_a_primer_fill_element_does_not_become_the_channel_count() -> None:
    """FFmpeg's AAC encoder opens a stream with a fill element and nothing else, so a reading
    taken from the first Access Unit alone would say "no channels" on an ordinary stereo
    stream. The depacketizer is told the channels rather than reading them, so this is about
    the reading itself being unavailable -- the session is what scans on."""
    assert stream_channels(bytes([0b110_00000])) is None


def test_a_fragment_start_naming_nal_type_zero_is_dropped() -> None:
    """F15: type 0 is 'unspecified' -- the single-NAL path drops it, so a fragment
    must not reassemble into it either; the two paths used to disagree."""
    h264 = RtpDepacketizer(H264)
    # FU indicator 0x7c (F=0, NRI=3, type 28) with FU header 0x80 (start, type 0).
    assert h264.feed(rtp_packet(b"\x7c\x80" + b"\xaa" * 4, sequence=1)) == b""
    assert h264.dropped == 1

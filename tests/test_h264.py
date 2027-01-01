"""Tests for telling a usable H.264 parameter set from noise.

The bar these pin is PS-02's: a clear NAL header over an encrypted body still names a
real profile one time in sixteen, so each refusal here names the field a decoder would
have refused the set over -- and each acceptance is bytes a real encoder sent.
"""

from __future__ import annotations

from ezviz_stream_bridge.h264 import pps_problem, sps_problem

# libx264 at 160x90, baseline: the SPS carries VUI (real cameras' always do) and two
# emulation-prevention bytes -- the case a reader that skips the unescaping gets wrong.
SPS = bytes.fromhex("6742c00ad9028df930110000030001000003000a0f122648")
PPS = bytes.fromhex("68cb83cb20")
# The same encoder at 320x240, high profile: chroma_format_idc and the bit depths are
# the fields only the high-profile branch of the syntax carries.
SPS_HIGH = bytes.fromhex("6764000cacd94141fb0110000003001000000300a0f1429960")
PPS_HIGH = bytes.fromhex("68ebe3cb22c0")
# The CPD5 doorphone's own head set, as the streamhead tests carry it.
SPS_CPD5 = b"\x67\x42\x00\x1e\x95\xa8\xc0\x4b\x20"
PPS_CPD5 = b"\x68\xee\x31\x12"


def _pack(*fields: str) -> bytes:
    """MSB-first bytes from bit fields, zero-padded the way RBSP trailing bits pad."""
    bits = "".join(fields)
    bits += "0" * (-len(bits) % 8)
    return bytes(int(bits[i : i + 8], 2) for i in range(0, len(bits), 8))


def _sps_bits(
    *,
    log2_frame: str = "1",
    poc_type: str = "011",
    width: str = "0001010",
    vui: str = "0",
) -> bytes:
    """A baseline 160x96 SPS spelled by hand, one field at a time.

    Only the field under test varies; everything else stays what x264 would send for
    the same picture, so a refusal is the varied field's and nothing else's.
    """
    return b"\x67" + _pack(
        "01000010",  # profile_idc 66: baseline
        "00000000",  # the constraint flags, none set, the reserved bits zero
        "00011110",  # level_idc 30
        "1",  # seq_parameter_set_id 0
        log2_frame,  # log2_max_frame_num_minus4
        poc_type,  # pic_order_cnt_type
        "010",  # max_num_ref_frames 1
        "0",  # gaps_in_frame_num_value_allowed_flag
        width,  # pic_width_in_mbs_minus1
        "00110",  # pic_height_in_map_units_minus1 5: 96 lines
        "1",  # frame_mbs_only_flag
        "1",  # direct_8x8_inference_flag
        "0",  # frame_cropping_flag
        vui,  # vui_parameters_present_flag
        "1",  # rbsp_stop_one_bit, then the alignment zeros the packing added
    )


SPS_NO_VUI = _sps_bits()


def test_real_parameter_sets_read() -> None:
    for unit in (SPS, SPS_HIGH, SPS_CPD5, SPS_NO_VUI):
        assert sps_problem(unit) is None
    for unit in (PPS, PPS_HIGH, PPS_CPD5):
        assert pps_problem(unit) is None


def test_a_truncated_set_is_refused_rather_than_read_past_its_end() -> None:
    # Five bytes hold the header and the profile but stop inside the level; one holds
    # the PPS's header and not one bit of the ids it exists to carry.
    problem = sps_problem(SPS[:5])
    assert problem is not None and "ends before" in problem
    assert pps_problem(PPS_CPD5[:1]) is not None


def test_a_profile_the_specification_never_assigned_is_refused() -> None:
    """The one byte the old bar read, and all the old bar read: an encrypted body
    passes it one time in sixteen, which is what this module exists to close."""
    problem = sps_problem(b"\x67\xff" + SPS[2:])
    assert problem is not None and "profile" in problem


def test_a_level_that_does_not_exist_is_refused() -> None:
    problem = sps_problem(SPS[:3] + b"\x7f" + SPS[4:])
    assert problem is not None and "level" in problem


def test_the_constraint_reserved_bits_are_checked() -> None:
    problem = sps_problem(SPS[:2] + b"\x03" + SPS[3:])
    assert problem is not None and "reserved" in problem


def test_a_unit_of_the_wrong_nal_type_is_not_that_set() -> None:
    """The header says which set the body belongs to; it does not get to change its
    mind halfway."""
    problem = sps_problem(PPS_CPD5)
    assert problem is not None and "type 7" in problem
    problem = pps_problem(SPS_CPD5)
    assert problem is not None and "type 8" in problem


def test_a_header_with_zero_nal_ref_idc_is_refused() -> None:
    """Table 7-1 forbids a parameter set riding behind a disposable reference flag."""
    problem = sps_problem(b"\x07" + SPS[1:])
    assert problem is not None and "nal_ref_idc" in problem
    problem = pps_problem(b"\x08" + PPS_CPD5[1:])
    assert problem is not None and "nal_ref_idc" in problem


def test_a_body_of_zeros_is_refused() -> None:
    """Zeros are what a reader without a bound would loop on: ue(v) of all-zero bits
    never ends, so the cap turns the stream of them into a refusal."""
    assert sps_problem(b"\x67\x42\xc0\x0a" + b"\x00" * 8) is not None
    assert pps_problem(b"\x68" + b"\x00" * 8) is not None


def test_a_pic_order_cnt_type_that_does_not_exist_is_refused() -> None:
    # ue(3): two zeros, a one, then u(2) of zero -- the type after the last one.
    problem = sps_problem(_sps_bits(poc_type="00100"))
    assert problem is not None and "pic_order_cnt_type 3" in problem


def test_a_frame_number_wider_than_the_syntax_allows_is_refused() -> None:
    # ue(13): two zeros, a one, then u(2) of six -- a 16-bit frame number where a
    # frame number cannot have one.
    problem = sps_problem(_sps_bits(log2_frame="0001110"))
    assert problem is not None and "log2_max_frame_num" in problem


def test_a_picture_wider_than_any_camera_sends_is_refused() -> None:
    # ue(512): nine zeros, a one, then u(9) of one -- the first width past the bound.
    problem = sps_problem(_sps_bits(width="0000000001000000001"))
    assert problem is not None and "pic_width_in_mbs_minus1 512" in problem


def test_a_set_without_vui_still_has_to_end_on_its_stop_bit() -> None:
    """The fields a decoder refuses an SPS over stop at the VUI gate, but a set that
    claims no VUI has no business carrying bytes after its rbsp stop bit."""
    assert sps_problem(SPS_NO_VUI) is None
    # A set that claims a VUI is accepted at the gate, whatever the VUI holds: real
    # cameras carry one, and reading into it is not this validator's to do.
    assert sps_problem(_sps_bits(vui="1")) is None

    # Data past the stop bit is refused...
    problem = sps_problem(SPS_NO_VUI + b"\xff")
    assert problem is not None and "stop bit" in problem
    # ...but whole zero bytes of padding after it are tolerated, the way decoders
    # tolerate cabac_zero_word: refusing them false-rejected legal sets (F10).
    assert sps_problem(SPS_NO_VUI + b"\x00") is None
    assert sps_problem(SPS_NO_VUI + b"\x00\x00") is None
    # A second one bit anywhere past the stop bit is data, not padding.
    problem = sps_problem(SPS_NO_VUI + b"\x00\x80")
    assert problem is not None and "stop bit" in problem


def test_an_out_of_range_sps_id_is_refused() -> None:
    # ue(32): five zeros, a one and 00001 -- the id past the last one there is.
    problem = sps_problem(b"\x67\x42\x00\x1e\x04\x20")
    assert problem is not None and "SPS id 32" in problem


def test_an_out_of_range_pps_id_is_refused() -> None:
    """ue(256): eight zeros, a one and 00000001 -- the id past the last one there is,
    and the unit need never reach the SPS id behind it."""
    problem = pps_problem(b"\x68\x00\x80\x80")
    assert problem is not None and "PPS id 256" in problem


def test_a_pps_naming_an_sps_that_is_out_of_range_is_refused() -> None:
    # PPS id 0 (1), then ue(32): five zeros, a one and 00001: 1 000001 00001.
    problem = pps_problem(b"\x68\x82\x10")
    assert problem is not None and "SPS 32" in problem


def test_scrambled_bodies_never_pass_as_an_sps() -> None:
    """Encrypted bodies behind real headers, twenty thousand times over each: the profile
    byte cleared the old bar one time in sixteen, and the fields behind it are what
    the cache actually needed to read.

    The assertion is a bound, not zero (F6): the measured false-pass rate is about
    one draw in six thousand, so a fixed-seed 'passes == 0' pins one PRNG sequence
    and fails on most other seeds -- it would be 'fixed' by re-rolling the seed
    rather than by tightening the code. 60k draws at 1/6000 expects ~10 passes;
    the bound sits far above that and far below the old bar's ~3750.
    """
    passes = 0
    draws = 0
    for unit in (SPS, SPS_HIGH, SPS_CPD5):
        body_seed = 12345
        for _ in range(20000):
            body = bytearray()
            for _ in range(len(unit) - 1):
                body_seed = (body_seed * 1103515245 + 12345) & 0x7FFFFFFF
                body.append(body_seed >> 16 & 0xFF)
            draws += 1
            if sps_problem(unit[:1] + bytes(body)) is None:
                passes += 1
    assert passes <= draws // 1000


def test_scrambled_bodies_rarely_pass_as_a_pps() -> None:
    """The PPS twin of the SPS scramble test (F3/F6). Measured over these 60k draws
    the prefix fields pass ~33% of random bodies -- down from the ~96% the id-only
    check passed, but far from the SPS gate's ~0.02%. The PPS gate is deliberately
    prefix-only (the se(v) tail's field order false-rejected real libx264 sets when
    read in full), so the bound pins the measured rate with room for seed noise and
    catches a regression back to the old bar; the joint poisoning risk is SPS-gate
    times PPS-gate and is documented in the module docstring."""
    passes = 0
    draws = 0
    for unit in (PPS, PPS_HIGH, PPS_CPD5):
        body_seed = 999
        for _ in range(20000):
            body = bytearray()
            for _ in range(len(unit) - 1):
                body_seed = (body_seed * 1103515245 + 12345) & 0x7FFFFFFF
                body.append(body_seed >> 16 & 0xFF)
            draws += 1
            if pps_problem(unit[:1] + bytes(body)) is None:
                passes += 1
    assert passes <= draws * 0.45

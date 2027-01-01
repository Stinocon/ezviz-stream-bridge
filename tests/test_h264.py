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
# An x264 --cqm jvt encode: the PPS extension block carries
# pic_scaling_matrix_present_flag with its scaling-list flags, the layout an
# earlier full-parse attempt guessed wrong and falsely refused.
PPS_CQM = bytes.fromhex("68ebe3cb3002c0")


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


def _pps_bits(
    *,
    init_qp: str = "00111",
    chroma_qp: str = "00101",
    extension: str = "10001011",
) -> bytes:
    """The high-profile PPS of PPS_HIGH spelled by hand, one field at a time.

    The default spells reproduce PPS_HIGH byte for byte; only the field under
    test varies, so a refusal is the varied field's and nothing else's. The
    extension default is transform_8x8_mode_flag 1, pic_scaling_matrix_present
    0, second_chroma_qp_index_offset -2 ('00101'), then the stop bit.
    """
    return b"\x68" + _pack(
        "1",  # pic_parameter_set_id 0
        "1",  # seq_parameter_set_id 0
        "1",  # entropy_coding_mode_flag (cabac)
        "0",  # bottom_field_pic_order_in_frame_present_flag
        "1",  # num_slice_groups_minus1 0
        "011",  # num_ref_idx_l0_default_active_minus1 2
        "1",  # num_ref_idx_l1_default_active_minus1 0
        "1",  # weighted_pred_flag
        "10",  # weighted_bipred_idc 2
        init_qp,  # pic_init_qp_minus26, default se(-3)
        "1",  # pic_init_qs_minus26 se(0)
        chroma_qp,  # chroma_qp_index_offset, default se(-2)
        "1",  # deblocking_filter_control_present_flag
        "0",  # constrained_intra_pred_flag
        "0",  # redundant_pic_cnt_present_flag
        extension,  # the extension block and rbsp stop bit, or just the stop bit
    )


def test_real_parameter_sets_read() -> None:
    for unit in (SPS, SPS_HIGH, SPS_CPD5, SPS_NO_VUI):
        assert sps_problem(unit) is None
    for unit in (PPS, PPS_HIGH, PPS_CPD5, PPS_CQM, _pps_bits()):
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


def test_a_level_the_annex_never_assigned_is_accepted() -> None:
    """F9: level_idc is read but not checked. Annex A assigns the values a
    conformant encoder may spell, but decoders ignore the byte and real encoders
    -- hardware SDKs above all -- emit levels the annex never assigned; refusing
    one escalates into 'your key is wrong' for a stream that would have decoded."""
    assert sps_problem(SPS[:3] + b"\x7f" + SPS[4:]) is None
    assert sps_problem(SPS[:3] + b"\x00" + SPS[4:]) is None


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


def test_a_pps_tail_field_out_of_range_is_refused() -> None:
    """The se(v) fields the prefix-only gate never read, each past its bound."""
    # pic_init_qp_minus26 se(26): ue(51) -- five zeros, a one, then 110100.
    problem = pps_problem(_pps_bits(init_qp="00000110100"))
    assert problem is not None and "pic_init_qp_minus26" in problem
    # chroma_qp_index_offset se(13): ue(26) -- four zeros, a one, then 11011.
    problem = pps_problem(_pps_bits(chroma_qp="000011011"))
    assert problem is not None and "chroma_qp_index_offset" in problem
    # second_chroma_qp_index_offset se(13), inside the extension block.
    problem = pps_problem(_pps_bits(extension="10" + "000011011" + "1"))
    assert problem is not None and "second_chroma_qp_index_offset" in problem


def test_a_pps_scaling_list_delta_out_of_range_is_refused() -> None:
    """pic_scaling_matrix_present with a list whose first delta is se(-129),
    one past the [-128, 127] the semantics allow: ue(257) -- eight zeros, a
    one, then 100000010."""
    extension = "0" + "1" + "1" + "00000000100000010" + "1" + "1"
    problem = pps_problem(_pps_bits(extension=extension))
    assert problem is not None and "scaling list delta" in problem


def test_a_pps_scaling_list_with_flat_deltas_reads() -> None:
    """The same extension with a present 4x4 list of sixteen zero deltas
    (nextScale never leaves 8), the body no real sample in the corpus carries."""
    extension = "0" + "1" + "1" + "1" * 16 + "0" * 5 + "1" + "1"
    assert pps_problem(_pps_bits(extension=extension)) is None


def test_a_pps_carrying_data_past_its_stop_bit_is_refused() -> None:
    """The appended byte moves the last 1 bit past the real stop bit, so the
    gate reads an extension block out of the garbage and no chroma format
    parses it cleanly -- refused either way, with the tail's failure named."""
    problem = pps_problem(PPS + b"\xff")
    assert problem is not None and "no chroma format" in problem
    # Whole zero bytes of padding after the stop bit stay tolerated (F10).
    assert pps_problem(PPS + b"\x00") is None


def test_scrambled_bodies_never_pass_as_an_sps() -> None:
    """Encrypted bodies behind real headers, twenty thousand times over each: the profile
    byte cleared the old bar one time in sixteen, and the fields behind it are what
    the cache actually needed to read.

    The assertion is a bound, not zero (F6): a fixed-seed 'passes == 0' pins one
    PRNG sequence and fails on most other seeds -- it would be 'fixed' by
    re-rolling the seed rather than by tightening the code. Measured over these
    60k draws the gate passes ~0.19% (one in ~530), the rate after F9 stopped
    checking level_idc -- decoders ignore the byte and real encoders emit levels
    Annex A never assigned, so the check cost real streams more than it bought
    here. The bound sits far above the measured rate and far below the old
    bar's ~3750.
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
    assert passes <= draws // 200


def test_scrambled_bodies_rarely_pass_as_a_pps() -> None:
    """The PPS twin of the SPS scramble test (F3/F6). The gate now reads the
    whole unit -- se(v) tail, extension block, stop bit -- the way Rec. ITU-T
    H.264 7.3.2.2 spells it, after the prefix-only version measured ~33% on
    these draws. Measured now: ~1.6% on these short bodies (longer bodies pass
    far less often, ~0.7% over 1-8 bytes). The bound pins the measured rate
    with room for seed noise and catches a regression back towards the old
    bar; the joint poisoning risk is SPS-gate times PPS-gate, ~3e-5 per pair
    on these measurements, and is documented in the module docstring."""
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
    assert passes <= draws // 20

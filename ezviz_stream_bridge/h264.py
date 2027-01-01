"""Reading just enough of an H.264 parameter set to tell one a decoder can use from noise.

Why this exists: a camera with *Video Encryption* on keeps the NAL headers of its
stream and encrypts what follows them, and the H.264 paths that cache parameter sets
-- the program-stream inspector and the stream-head reader -- accepted an SPS on the
strength of its header byte and the profile byte behind it (finding PS-02). One
encrypted body in sixteen still opens with a profile the specification assigned, and
those false sets were cached and served to every join, where FFmpeg refused them one
keyframe at a time -- the H.264 twin of the issue #2 `hevc.py` documents. The checks
here are the fields a decoder refuses a parameter set over, and nothing more: the
bits the standard fixes, the ids and their ranges, the picture size, and the fields
each flag owns. An SPS stops at its VUI gate -- real cameras carry one
(`vui_parameters_present_flag` set), and reading past the gate would refuse the very
streams this bridge exists to serve -- while a PPS is read in full, extension block
and stop bit included, because it carries no such optional tail. The one input a
PPS borrows from its SPS, chroma_format_idc, is tried as each candidate value. The
level_idc byte is read but not checked: decoders ignore it and real encoders emit
values Annex A never assigned.
"""

# Protocol field values below stay next to the bit reads that give them meaning.
# ruff: noqa: PLR2004

from __future__ import annotations

from .hevc import UnreadableParameterSetError, _Bits

# The `profile_idc` values the H.264 specification has ever assigned, read as an SPS's
# second byte. Requiring one is what stops an HEVC IDR from claiming an H.264 SPS: 0x27
# is nal_unit_type 7 to one codec and IDR_W_RADL to the other, and there is no profile
# number that is also a plausible layer-and-temporal-id byte for a single-layer stream.
# Lives here rather than in rtp.py so the validator and the detector share it without
# an import cycle (rtp imports this module's readers).
_H264_PROFILES = frozenset(
    (44, 66, 77, 83, 86, 88, 100, 110, 118, 122, 128, 134, 135, 138, 139, 244)
)

_NAL_HEADER_BYTES = 1
_SPS_TYPE = 7
_PPS_TYPE = 8
# The profiles that spell out chroma_format_idc and the bit depths, where the rest imply
# 4:2:0 8-bit: the branch of the syntax only a high profile enters.
_CHROMA_PROFILES = frozenset((44, 83, 86, 100, 110, 118, 122, 128, 134, 135, 138, 139, 244))
_MAX_SPS_ID = 31
_MAX_PPS_ID = 255
# Zeros allowed after the rbsp stop bit: up to 7 to reach the byte boundary,
# plus whole zero bytes of padding (cabac_zero_word) up to 8 -- bounded so the
# trailing-bits walk cannot be turned into a per-bit CPU cost by a relay that
# appends megabytes of zeros to a set-shaped unit.
_MAX_TRAILING_ZEROS = 7 + 8 * 8
# The largest log2_max_frame_num_minus4 / log2_max_pic_order_cnt_lsb_minus4 the syntax
# allows: past it the value is not a frame number a picture could carry.
_MAX_LOG2_MINUS4 = 12
_MAX_POC_CYCLES = 255  # num_ref_frames_in_pic_order_cnt_cycle, the largest field it has
_MAX_REF_FRAMES = 16  # the deepest picture buffer any level allows
# No picture a camera sends reaches past 512 macroblocks (8192 samples) a side, and no
# crop offset is measured in anything larger than the samples it crops.
_MAX_MB_DIMENSION = 511
_MAX_CROP_OFFSET = 8191


def _rbsp(unit: bytes) -> bytes:
    """The payload of a NAL unit after its one-byte header, emulation prevention removed.

    `hevc.rbsp` with H.264's shorter header: every `00 00 03` in a NAL unit is an escape
    the encoder added so the payload never looks like a start code; the fields are read
    from what it escaped.
    """
    out = bytearray()
    zeros = 0
    for byte in unit[_NAL_HEADER_BYTES:]:
        if zeros >= 2 and byte == 0x03:
            zeros = 0
            continue
        out.append(byte)
        zeros = zeros + 1 if byte == 0 else 0
    return bytes(out)


def _se(bits: _Bits) -> int:
    """se(v) as its ue(v) mapping spells it: 0, +1, -1, +2, -2 ..."""
    value = bits.ue()
    return (value + 1) // 2 if value & 1 else -(value // 2)


def _skip_scaling_list(bits: _Bits, size: int) -> None:
    """One seq_scaling_list, consumed rather than kept.

    The deltas decide whether the entries after them exist at all (`nextScale`), so
    the arithmetic runs even though the list itself is thrown away -- a reader that
    only counted entries would lose its place in the bits. Once `nextScale` reaches
    zero no further bits are read (FFmpeg's decoder breaks out the same way), and a
    delta outside [-128, 127] is refused, the range the semantics allow.
    """
    last_scale = 8
    next_scale = 8
    for _ in range(size):
        if next_scale != 0:
            delta = _se(bits)
            if not -128 <= delta <= 127:
                raise UnreadableParameterSetError(
                    "scaling list delta is outside the range the semantics allow"
                )
            next_scale = (last_scale + delta + 256) % 256
        if next_scale:
            last_scale = next_scale


def _skip_scaling_lists(bits: _Bits, chroma_format_idc: int) -> None:
    """The eight (at 4:4:4, twelve) scaling lists a high-profile SPS may carry.

    Rec. ITU-T H.264 7.3.2.1.1.1: indices 0-5 are the 4x4 lists (16 entries),
    every index from 6 up is an 8x8 list (64 entries) -- including the 4:4:4
    chroma twins at 8-11. An earlier reading gave 8-9 sixteen entries and
    desynchronized every field behind them, refusing legal 4:4:4 sets.
    """
    for index in range(12 if chroma_format_idc == 3 else 8):
        if bits.u(1):  # seq_scaling_list_present_flag[i]
            _skip_scaling_list(bits, 16 if index < 6 else 64)


def _more_rbsp_data(data: bytes, position: int) -> bool:
    """The specification's more_rbsp_data() gate, decided on whole bytes.

    The rbsp stop bit is the last 1 bit a parameter set carries: after it come only
    zeros up to the byte boundary and optional cabac_zero_word padding bytes, so the
    last non-zero byte holds the stop bit in its least significant set bit. Extension
    data exists exactly when that bit sits past the fields read so far. The scan runs
    from the end of the buffer rather than bit by bit from the middle, so a relay
    that appends megabytes of padding costs one rstrip instead of a read per bit.
    """
    end = len(data.rstrip(b"\x00"))
    if end == 0:
        return False  # no stop bit anywhere; the stop-bit read refuses the unit
    lowest_set_bit = data[end - 1] & -data[end - 1]
    stop_bit = (end - 1) * 8 + (7 - (lowest_set_bit.bit_length() - 1))
    return stop_bit > position


def _check_header(unit: bytes, what: str, nal_type: int) -> None:
    """The three things the one header byte fixes, before any field is read."""
    if not unit:
        raise UnreadableParameterSetError(f"{what} is too short to be one")
    if unit[0] & 0x80:
        raise UnreadableParameterSetError(f"{what} forbidden_zero_bit is not zero")
    if unit[0] & 0x60 == 0:
        raise UnreadableParameterSetError(f"{what} has nal_ref_idc zero, which Table 7-1 forbids")
    if unit[0] & 0x1F != nal_type:
        raise UnreadableParameterSetError(f"{what} is not NAL type {nal_type}")


def _ends_on_stop_bit(bits: _Bits, what: str) -> None:
    """The rbsp_trailing_bits a parameter set without a VUI ends on.

    The stop bit is the very next bit after the last field, then zeros to the
    byte boundary, then optionally whole zero bytes of padding (cabac_zero_word),
    which decoders tolerate. The walk is bounded on purpose: a refusal fires the
    moment a second one bit appears or the zero count passes the padding bound,
    so a megabyte of trailing zeros costs a few dozen reads instead of a read
    per bit -- an unbounded per-bit walk let a 4 MiB relay payload buy ~10 s of
    CPU inside session start-up. Requiring the stop bit to be the next bit also
    refuses tails like '001', which a count-based check accepted.
    """
    if bits.u(1) != 1:
        raise UnreadableParameterSetError(f"{what} does not end on its rbsp stop bit")
    zeros = 0
    while True:
        try:
            bit = bits.u(1)
        except UnreadableParameterSetError:
            break
        if bit:
            raise UnreadableParameterSetError(f"{what} carries data past its rbsp stop bit")
        zeros += 1
        if zeros > _MAX_TRAILING_ZEROS:
            raise UnreadableParameterSetError(
                f"{what} carries more padding past its stop bit than a NAL unit may"
            )


def _read_sps(unit: bytes) -> None:  # noqa: PLR0912, PLR0915 - the SPS is one bounded wire-format decision tree
    bits = _Bits(_rbsp(unit), "SPS")
    profile_idc = bits.u(8)
    if profile_idc not in _H264_PROFILES:
        raise UnreadableParameterSetError(
            f"SPS profile {profile_idc} is one the specification never assigned"
        )
    if bits.u(8) & 0x03:
        raise UnreadableParameterSetError("SPS constraint reserved bits are not zero")
    # level_idc is read and then deliberately not checked: Annex A assigns the values
    # a conformant encoder may spell, but decoders ignore the byte (FFmpeg stores it
    # and moves on), and real encoders -- hardware SDKs above all -- emit levels the
    # annex never assigned. Refusing one escalates into "your key is wrong" downstream
    # for a stream that would have decoded, which is the failure this module exists
    # to avoid; the profile byte above and the structural fields below carry the gate.
    bits.skip(8)  # level_idc
    sps_id = bits.ue()
    if sps_id > _MAX_SPS_ID:
        raise UnreadableParameterSetError(f"SPS id {sps_id} is out of range")
    if profile_idc in _CHROMA_PROFILES:
        chroma_format_idc = bits.ue()
        if chroma_format_idc > 3:
            raise UnreadableParameterSetError(
                f"SPS chroma format {chroma_format_idc} does not exist"
            )
        if chroma_format_idc == 3:
            bits.skip(1)  # separate_colour_plane_flag
        if bits.ue() > 6:
            raise UnreadableParameterSetError("SPS luma bit depth runs past 14 bits")
        if bits.ue() > 6:
            raise UnreadableParameterSetError("SPS chroma bit depth runs past 14 bits")
        bits.skip(1)  # qpprime_y_zero_transform_bypass_flag
        if bits.u(1):  # seq_scaling_matrix_present_flag
            _skip_scaling_lists(bits, chroma_format_idc)
    if bits.ue() > _MAX_LOG2_MINUS4:
        raise UnreadableParameterSetError(
            "SPS log2_max_frame_num_minus4 is larger than the 16 bits a frame number has"
        )
    pic_order_cnt_type = bits.ue()
    if pic_order_cnt_type > 2:
        raise UnreadableParameterSetError(
            f"SPS pic_order_cnt_type {pic_order_cnt_type} does not exist"
        )
    if pic_order_cnt_type == 0:
        if bits.ue() > _MAX_LOG2_MINUS4:
            raise UnreadableParameterSetError(
                "SPS log2_max_pic_order_cnt_lsb_minus4 is larger than the syntax allows"
            )
    elif pic_order_cnt_type == 1:
        bits.skip(1)  # delta_pic_order_always_zero_flag
        _se(bits)  # offset_for_non_ref_pic
        _se(bits)  # offset_for_top_to_bottom_field
        cycles = bits.ue()
        if cycles > _MAX_POC_CYCLES:
            raise UnreadableParameterSetError(
                f"SPS pic_order_cnt cycle count {cycles} is more than the 255 allowed"
            )
        for _ in range(cycles):
            _se(bits)  # offset_for_ref_frame[i]
    if bits.ue() > _MAX_REF_FRAMES:
        raise UnreadableParameterSetError(
            "SPS declares more reference frames than any level's buffer holds"
        )
    bits.skip(1)  # gaps_in_frame_num_value_allowed_flag
    width = bits.ue()
    if width > _MAX_MB_DIMENSION:
        raise UnreadableParameterSetError(f"SPS pic_width_in_mbs_minus1 {width} is out of range")
    height = bits.ue()
    if height > _MAX_MB_DIMENSION:
        raise UnreadableParameterSetError(
            f"SPS pic_height_in_map_units_minus1 {height} is out of range"
        )
    frame_mbs_only_flag = bits.u(1)
    if not frame_mbs_only_flag:
        # The field picture codecs still use: the flag clear means the stream carries
        # field pairs, and their interlace switch is part of this SPS, not the next.
        bits.skip(1)  # mb_adaptive_frame_field_flag
    bits.skip(1)  # direct_8x8_inference_flag
    if bits.u(1):  # frame_cropping_flag
        for side in ("left", "right", "top", "bottom"):
            if bits.ue() > _MAX_CROP_OFFSET:
                raise UnreadableParameterSetError(
                    f"SPS {side} crop offset is past any picture these bounds allow"
                )
    if bits.u(1):  # vui_parameters_present_flag
        # Real cameras carry VUI; the fields past this gate are theirs to send and not
        # this reader's to refuse. Everything a decoder refuses an SPS over sits above.
        return
    _ends_on_stop_bit(bits, "SPS")


def _read_pps_tail(bits: _Bits, data: bytes, chroma_format_idc: int) -> None:
    """The PPS extension block and trailing bits, for one chroma_format_idc candidate.

    Rec. ITU-T H.264 7.3.2.2 as FFmpeg's decoder reads it: six 4x4 scaling lists,
    then the 8x8 pair `transform_8x8_mode_flag` unlocks, then the four 4:4:4 chroma
    twins at chroma_format_idc 3. An earlier guess at that count desynchronized
    every field behind the lists and falsely refused real custom-quant-matrix sets.
    """
    if _more_rbsp_data(data, bits.position):
        transform_8x8_mode = bits.u(1)
        if bits.u(1):  # pic_scaling_matrix_present_flag
            for _ in range(6):
                if bits.u(1):
                    _skip_scaling_list(bits, 16)
            if transform_8x8_mode:
                for _ in range(2 + (4 if chroma_format_idc == 3 else 0)):
                    if bits.u(1):
                        _skip_scaling_list(bits, 64)
        if not -12 <= _se(bits) <= 12:  # second_chroma_qp_index_offset
            raise UnreadableParameterSetError(
                "PPS second_chroma_qp_index_offset is out of range"
            )
    _ends_on_stop_bit(bits, "PPS")


def _read_pps(unit: bytes) -> None:
    """Every field of the PPS, each with the bound its semantics give it.

    The tail past weighted_bipred_idc was once left unread: an attempt to read it
    falsely refused real libx264 sets because the extension block's layout was
    guessed rather than taken from the specification. Read the way Rec. ITU-T H.264
    7.3.2.2 spells it, the whole unit parses cleanly on every real set tried
    (35 ffmpeg/x264 encodes, including high10, 4:4:4 and custom-quant-matrix
    streams), and the false-pass rate on scrambled bodies drops from ~33% to well
    under 1%.

    One input the PPS itself does not carry is chroma_format_idc, which owns how
    many scaling lists the extension block holds; it lives in the referenced SPS,
    which a lone PPS unit cannot see. Each candidate value is tried and the unit is
    accepted when one parses cleanly to its stop bit.
    """
    data = _rbsp(unit)
    bits = _Bits(data, "PPS")
    pps_id = bits.ue()
    if pps_id > _MAX_PPS_ID:
        raise UnreadableParameterSetError(f"PPS id {pps_id} is out of range")
    sps_id = bits.ue()
    if sps_id > _MAX_SPS_ID:
        raise UnreadableParameterSetError(f"PPS names SPS {sps_id}, which is out of range")
    bits.skip(1)  # entropy_coding_mode_flag
    bits.skip(1)  # bottom_field_pic_order_in_frame_present_flag
    if bits.ue() != 0:  # num_slice_groups_minus1
        raise UnreadableParameterSetError("PPS declares slice groups no camera uses")
    for which in ("l0", "l1"):
        if bits.ue() > 31:  # num_ref_idx_lX_default_active_minus1
            raise UnreadableParameterSetError(f"PPS {which} default ref index is out of range")
    bits.skip(1)  # weighted_pred_flag
    if bits.u(2) == 3:  # weighted_bipred_idc
        raise UnreadableParameterSetError("PPS weighted_bipred_idc is the reserved value 3")
    if not -26 <= _se(bits) <= 25:  # pic_init_qp_minus26
        raise UnreadableParameterSetError("PPS pic_init_qp_minus26 is out of range")
    if not -26 <= _se(bits) <= 25:  # pic_init_qs_minus26
        raise UnreadableParameterSetError("PPS pic_init_qs_minus26 is out of range")
    if not -12 <= _se(bits) <= 12:  # chroma_qp_index_offset
        raise UnreadableParameterSetError("PPS chroma_qp_index_offset is out of range")
    bits.skip(3)  # deblocking_filter_control_present, constrained_intra_pred,
    # redundant_pic_cnt_present -- flags a decoder stores, none it refuses over
    position = bits.position
    problems = []
    for chroma_format_idc in (0, 1, 2, 3):
        attempt = _Bits(data, "PPS")
        attempt.skip(position)
        try:
            _read_pps_tail(attempt, data, chroma_format_idc)
        except UnreadableParameterSetError as err:
            problems.append(str(err))
        else:
            return
    raise UnreadableParameterSetError(
        "PPS tail reads as no chroma format: " + "; ".join(sorted(set(problems)))
    )


def sps_problem(unit: bytes) -> str | None:
    """Why one NAL unit is not a usable H.264 SPS (NAL type 7), or None when it reads."""
    try:
        _check_header(unit, "SPS", _SPS_TYPE)
        _read_sps(unit)
    except UnreadableParameterSetError as err:
        return str(err)
    return None


def pps_problem(unit: bytes) -> str | None:
    """Why one NAL unit is not a usable H.264 PPS (NAL type 8), or None when it reads."""
    try:
        _check_header(unit, "PPS", _PPS_TYPE)
        _read_pps(unit)
    except UnreadableParameterSetError as err:
        return str(err)
    return None

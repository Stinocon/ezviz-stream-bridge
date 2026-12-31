"""Tests for the remux argv on its own, now that it is a function rather than part of a session.

The session tests already check what FFmpeg is told through a running session; these pin the
argv directly, which is the thing `tools/verify_rtp_against_addon.sh` replays on the add-on's
FFmpeg (DEC-0001).
"""

from __future__ import annotations

from ezviz_stream_bridge.payload import _PayloadPlan
from ezviz_stream_bridge.remux import remux_argv


def _plan(demuxer: str, *, audio: int | None = None) -> _PayloadPlan:
    return _PayloadPlan("RTP", demuxer, demuxer, 96, (), audio_payload_type=audio)


def test_mpeg_ps_keeps_its_own_timestamps() -> None:
    argv = remux_argv("ffmpeg", _PayloadPlan("MPEG_PS", "mpeg", None, None, ()), log_level="error")

    assert argv == [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-f", "mpeg", "-analyzeduration", "5000000", "-probesize", "67108864", "-i", "pipe:0",
        "-an", "-c", "copy", "-f", "mpegts", "pipe:1",
    ]  # fmt: skip


def test_a_container_stream_drops_its_own_audio() -> None:
    """The container's audio track is not mapped: an unresolvable one blocks the video.

    Measured on a CPD5 doorbell's MPEG-PS (2026-12-31): FFmpeg read the audio as mp2 and
    reported `Header missing` from the first second, `avformat_find_stream_info` then
    probed to its 25.45 s limit, and the muxer failed with `sample rate not set` -> exit
    234 -- with the video parameters in hand. `-an` opens the stream at once.
    """
    for demuxer in ("mpeg", "mpegts"):
        argv = remux_argv(
            "ffmpeg", _PayloadPlan(demuxer.upper(), demuxer, None, None, ()), log_level="error"
        )

        assert "-an" in argv, demuxer
        assert argv.index("-an") > argv.index("pipe:0"), demuxer


def test_the_elementary_stream_audio_keeps_using_its_second_input() -> None:
    """The RTP path's audio is a second input; `-an` must not silence it."""
    argv = remux_argv(
        "ffmpeg", _plan("h264", audio=104), log_level="error", audio_fd=7, audio_offset=0.0
    )

    assert "-an" not in argv
    assert "pipe:7" in argv


def test_a_container_stream_is_probed_for_a_keyframe() -> None:
    """FFmpeg's own probe gives up on a mid-GOP join long before the camera's next keyframe.

    A session that joins a stream already in flight holds its parameter sets until the
    next keyframe, and FFmpeg's default probe -- about five seconds -- turns that into a
    remux failure with nothing served (measured on a doorphone: four sessions, no
    keyframe within eight seconds, `FFmpeg exited with status 234`). The probe window is
    stretched to hold one keyframe interval, and the byte cap with it: analyzeduration
    is the binding limit on a slow stream and probesize on a fast one.
    """

    for demuxer, duration in (("mpeg", "5000000"), ("mpegts", "25000000")):
        argv = remux_argv(
            "ffmpeg", _PayloadPlan(demuxer.upper(), demuxer, None, None, ()), log_level="error"
        )

        # MPEG-PS waits for its sets in the session (and writes them at the head), so its
        # probe window is short again; MPEG-TS has no session-side wait and keeps the long
        # one, measured against a keyframe interval longer than FFmpeg's default.
        assert argv[argv.index("-analyzeduration") + 1] == duration, demuxer
        assert argv[argv.index("-probesize") + 1] == str(64 * 1024 * 1024), demuxer
        assert argv.index("-probesize") < argv.index("pipe:0"), demuxer


def test_an_encrypted_mpg_ps_join_keeps_the_long_probe() -> None:
    """A set-less join the session cannot wait for still relies on FFmpeg's probe.

    An encrypted (or key-refused) MPEG-PS stream reads its sets only through a decryptor,
    mid-stream, so the session-side wait is skipped for it and the old long window has to
    stay: 5 s there would fail a camera whose keyframe is further away than that.
    """
    argv = remux_argv(
        "ffmpeg",
        _PayloadPlan("MPEG_PS", "mpeg", None, None, (), long_probe=True),
        log_level="error",
    )

    assert argv[argv.index("-analyzeduration") + 1] == "25000000"


def test_an_elementary_stream_gets_no_probe_window() -> None:
    """The wallclock inputs open on parameter sets the bridge hands them, not on FFmpeg's probe."""

    for demuxer in ("h264", "hevc"):
        argv = remux_argv("ffmpeg", _plan(demuxer), log_level="error")

        assert "-analyzeduration" not in argv, demuxer
        assert "-probesize" not in argv, demuxer


def test_an_elementary_stream_is_stamped_with_the_wallclock() -> None:
    argv = remux_argv("ffmpeg", _plan("hevc"), log_level="info")

    assert argv[argv.index("-use_wallclock_as_timestamps") + 1] == "1"
    assert argv[argv.index("-f") + 1] == "hevc"
    assert argv[argv.index("-loglevel") + 1] == "info"


def test_the_audio_is_a_second_input_on_its_own_descriptor_and_clock() -> None:
    argv = remux_argv(
        "ffmpeg", _plan("h264", audio=104), log_level="error", audio_fd=7, audio_offset=-0.0625
    )

    second = argv.index("pipe:7")
    assert argv[second - 1] == "-i"
    assert argv[second - 3 : second - 1] == ["-f", "aac"]
    assert argv[argv.index("-itsoffset") + 1] == "-0.062"
    # The wallclock is the video's only: the audio keeps the clock its demuxer gives it.
    assert argv.count("-use_wallclock_as_timestamps") == 1
    assert argv.index("-use_wallclock_as_timestamps") < argv.index("pipe:0")

"""The FFmpeg command line a session remuxes with: MPEG-TS out of whatever the camera sent.

Kept as one pure function so the argv is in one place: the tests read it, and
`tools/verify_rtp_against_addon.sh` feeds what it produces to the FFmpeg the add-on image
installs (DEC-0001). Split out of `CloudSession._start_ffmpeg` in 0.1.18, unchanged; starting
the process, its pipes and its descriptors stay with the session.
"""

from __future__ import annotations

from .payload import _AAC_DEMUXER, _MPEG_PS_DEMUXER, _MPEG_TS_DEMUXER, _PayloadPlan

# The demuxers whose input carries no timeline of its own: an elementary stream
# has no container timestamps, so the arrival clock has to stand in. MPEG-PS and
# MPEG-TS both carry their own clocks -- a PS pack's SCR, a TS packet's PCR --
# and overriding them with the read time would stamp the prefix's burst-written
# head with a run of near-identical timestamps the muxer can refuse.
_TIMELINE_CARRYING_DEMUXERS = (_MPEG_PS_DEMUXER, _MPEG_TS_DEMUXER)

# How long FFmpeg may keep probing a container input for the stream parameters it opens
# with, and how many bytes that probe may read. FFmpeg's own defaults -- about five
# seconds and five MiB -- are shorter than a keyframe interval, and a session that joins
# a stream already in flight holds its parameter sets until the camera's next keyframe:
# the probe then gives up, the remux fails (`FFmpeg exited with status 234`, nothing
# served), and the session dies with the stream it was reading still healthy. The window
# here is one generous keyframe interval of a camera whose GOP is longer than the
# default (measured: a doorphone whose stream carried no keyframe within eight seconds,
# over four sessions). The first byte to the consumer is delayed by up to this much on a
# mid-GOP join, and a stream that never carries its parameters fails after this window
# instead of after five seconds. It stays under the thirty seconds go2rtc gives a source
# that has produced nothing, so a go2rtc-driven consumer is still served in time.
_PROBE_DURATION_US = 25_000_000
# A plain MPEG-PS input, though, has had its parameter sets awaited by the session itself
# since 0.5.4 (and written at the head as a prelude when it had to read on for them), so
# the probe has nothing left to wait for -- yet FFmpeg still ran its whole analyzeduration:
# measured on the CPD5 (2026-12-31, the add-on image), 21.6 s of wall time after a prelude
# that already carried the sets, 28.2 s from the consumer's connect: inside go2rtc's 30 s
# by 1.8 s. A short window keeps the first byte comfortably inside it. MPEG-TS keeps the
# long one: no session-side wait exists for it.
_PS_PROBE_DURATION_US = 5_000_000
_PROBE_SIZE = 64 * 1024 * 1024


def remux_argv(
    ffmpeg_path: str,
    plan: _PayloadPlan,
    *,
    log_level: str,
    audio_fd: int | None = None,
    audio_offset: float = 0.0,
) -> list[str]:
    """The argv that remuxes `plan`'s payload, with no re-encoding.

    Two input formats are possible. MPEG-PS is the case this was built for and FFmpeg
    demuxes it directly with `mpeg`. RTP is not, and no demuxer reads it out of a pipe --
    `rtp` wants a UDP URL and an SDP -- so by the time FFmpeg is started the session has
    depacketized to Annex-B and the demuxer names the elementary stream it is receiving,
    `h264` or `hevc`.

    `-use_wallclock_as_timestamps` is what makes that second case work at all: a raw
    elementary stream has no container to carry a timestamp, and without one the MPEG-TS
    muxer refuses the packet outright -- `first pts and dts value must be set`, zero bytes
    written, for H.264 and HEVC alike. Wallclock is the packet's arrival time, which for a
    live stream is the right reading anyway.

    `audio_fd` is the read end of the audio pipe when the plan has audio, named as
    `pipe:<fd>`: the only spelling that reads a pipe FFmpeg did not open itself.
    """
    argv = [ffmpeg_path, "-hide_banner", "-loglevel", log_level]
    if plan.demuxer not in _TIMELINE_CARRYING_DEMUXERS:
        argv += ["-use_wallclock_as_timestamps", "1"]
    argv += ["-f", plan.demuxer]
    if plan.demuxer in _TIMELINE_CARRYING_DEMUXERS:
        # A per-input option, so it belongs before `-i`: the probe reads the same pipe
        # the session feeds, and a window that spans a keyframe is what turns a mid-GOP
        # join into a served stream instead of a remux failure.
        duration = (
            _PROBE_DURATION_US
            if plan.demuxer == _MPEG_TS_DEMUXER or plan.long_probe
            else _PS_PROBE_DURATION_US
        )
        argv += ["-analyzeduration", str(duration), "-probesize", str(_PROBE_SIZE)]
    argv += ["-i", "pipe:0"]
    if audio_fd is not None:
        # The audio is the one input that keeps the clock it is given, so it is the
        # one input whose clock has to be its own: the demuxer paces an ADTS stream
        # at a frame per 1024 samples whatever the reads do, and the reads here are
        # bursts -- the pipe is read in one go after the video's probe. The
        # wallclock it was given is the read time, so a burst would stamp whole
        # seconds of audio into one instant and the muxer would play them folded;
        # the demuxer's own timeline is burst-proof. `-itsoffset` is the arrival gap
        # the session measured between its first audio packet and its first video
        # one, which is what makes the two timelines share a zero: the demuxer's
        # clock starts at the audio's first AU, the muxer's at the video's first
        # frame.
        argv += [
            "-itsoffset",
            f"{audio_offset:.3f}",
            "-f",
            _AAC_DEMUXER,
            "-i",
            f"pipe:{audio_fd}",
        ]
    if plan.demuxer in _TIMELINE_CARRYING_DEMUXERS and audio_fd is None:
        # A container's own audio track is left out. FFmpeg cannot resolve this family's
        # in-container audio (a CPD5 doorbell's MPEG-PS audio: `Header missing` from the
        # first second), and an audio stream with no codec parameters keeps
        # `avformat_find_stream_info` probing until its analyzeduration limit -- 25.45 s
        # measured, the same instant at which the whole remux then failed with `sample
        # rate not set` and exit 234, even with the video's parameters in hand from the
        # head. `-an` maps the video alone and FFmpeg opens in milliseconds; the RTP
        # path's audio is a second *input* (audio_fd), not this container track, and is
        # untouched.
        argv += ["-an"]
    argv += ["-c", "copy", "-f", "mpegts", "pipe:1"]
    return argv

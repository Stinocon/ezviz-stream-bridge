<p align="center">
  <img src="docs/brand/banner.svg" alt="EZVIZ Stream Bridge" width="860">
</p>

# EZVIZ Stream Bridge

Serves the video and audio from an EZVIZ camera as MPEG-TS over HTTP, so go2rtc, Frigate, or
anything else that speaks FFmpeg can use a camera that offers no RTSP.

Since 0.2.9 it also publishes the camera's *state* to a local MQTT broker: motion (from the
status poll since 0.2.12 -- the alarm push has yet to deliver on the account this was built
for), battery, switches, the last alarm -- as Home Assistant discovery, so the official EZVIZ
integration is no longer needed for its entities (its camera entity and PTZ buttons excepted).
The add-on README has the
[telemetry section](https://github.com/Stinocon/addons/tree/master/ezviz-stream-bridge#mqtt-telemetry-the-cameras-state-without-the-official-integration).

This is the source repository. Installed as a Home Assistant add-on from
**[Stinocon/addons](https://github.com/Stinocon/addons)**.

> **Read this first.** A personal project, published as is and with no warranty: it is not a
> finished product nor a commercial one, and it will not become either. It was written in large
> part with an AI assistant, under human guidance and review.

## The point of this, stated honestly

Some EZVIZ devices — the video door viewers and several battery models — have no local video
interface at all. Not RTSP switched off, not RTSP behind a hidden setting: never implemented.
EZVIZ's own port specification lists RTSP and ONVIF for its IP cameras and omits both for the
door viewer and doorbell category.

So this bridge gets pictures out of those devices the only way they offer, **through the EZVIZ
cloud**. That has a consequence worth knowing before you install it:

- ✅ Your camera in Home Assistant and Frigate, without the EZVIZ app.
- ❌ Video that stays on the LAN.
- ❌ Anything working when the internet is down.

If you want a doorbell that survives a dead line, no software gets you there — that needs
hardware with a native local interface. [`docs/investigation.md`](docs/investigation.md) is the
full measured account of why, so nobody has to repeat the work.

## Before it can work: two EZVIZ app settings

- **Two-step verification** can be on. A fresh login may email the account a verification
  code; put it in the `mfa_code` option, restart, and clear it once the login succeeds. Between
  logins the stored session is renewed in place, so the second factor almost never comes up.
  (Home Assistant's own EZVIZ integration requires two-step verification off, and rejects OAuth
  accounts too — this bridge works with it on.)
- **Video encryption** can stay on: `decrypt_encrypted_video` serves the camera decrypted. The
  camera encrypts each NAL body's head with its verification code, and the easiest key is that
  code itself — put it in the camera's `verification_code` option and the cloud is never even
  asked for a key. Without one, the bridge asks the cloud; that request may instead email a code
  (`resultCode 20002`), and `media_key_code` carries it on the next start. An encrypted stream
  without a key that decrypts is recognised by its parameter sets, which keep their NAL headers
  and read as noise after them: the session then says so (`hevc.py`).

The camera's six-letter verification code is **not** needed and is not the account password.

## Battery cameras, detect and record

Every connection opens a cloud session and makes the camera encode and upload, so an always-on
consumer means an always-encoding camera — hours of battery on a doorbell, not months.

That does not mean Frigate's `detect` and `record` are useless here: it means they must be
**event-gated**. Gate them with `frigate/<camera>/enabled/set`, which is the only one of
Frigate's MQTT switches that stops the stream being consumed: `detect`, `recordings` and
`snapshots` change what Frigate does with the frames, not whether FFmpeg keeps pulling them
(verified in Frigate 0.16–0.18; `enabled` does not exist before 0.16). Note also that go2rtc is
a separate process that knows nothing about that flag, so any live view — the Frigate UI, a
dashboard card — opens a consumer of its own regardless.

Measured through this bridge on a CP4, over ten sessions on 2026-09-23: the wake-up — the
camera starting to send — costs **0.8–4.8 s**, typically about one. FFmpeg then takes a fixed
**≈5.2 s** to identify the stream, so the consumer sees its first byte **6–10 s after the
request**. Keyframes arrive every 4 s, so a recording starts mid-scene by construction.

A camera whose keyframes are further apart than the CP4's 4 s does not get its first byte
that fast: FFmpeg identifies the stream at the first keyframe it sees, and a join with no
parameter sets of its own is probed for up to **25 s** before FFmpeg gives up. A stream that
carries no keyframe at all within that window fails after it, with the session's log saying
so — unless the VTM handshake carried the camera's stream head, which a mid-GOP join opens
on directly (see below).

The full account — the Frigate configuration, and a worked Home Assistant example that gates the
stream on the camera's own motion sensor — is in the
[add-on README](https://github.com/Stinocon/addons/tree/master/ezviz-stream-bridge).

## How it works

```
EZVIZ camera ─► EZVIZ cloud (VTM relay) ─► in-process proxy ─► MPEG-TS over HTTP ─► go2rtc ─► Frigate
                                              ▲   (pyezvizapi VTM; this repo's demux)
                                    this repo: session, supervision, per-connection logging
```

Consumers reach the stream at the Home Assistant host IP on the mapped port
(`http://<ha-ip>:8558/<serial>.ts`), not at an add-on hostname — see the
[add-on README](https://github.com/Stinocon/addons/tree/master/ezviz-stream-bridge).

The VTM session comes from [pyezvizapi](https://github.com/RenierM26/pyEzvizApi).
This project is the part that has to keep working for weeks unattended:

- **One supervised proxy per camera**, restarted with a growing, capped delay. A camera that
  cannot work — a serial that is not on the account — backs off instead of looping. Every 60 s
  the supervisor also GETs each running proxy's `/status` on 127.0.0.1, and three consecutive
  failures terminate the proxy so it comes back through the same backoff: a proxy that is
  alive but wedged no longer stays dark forever.
- **On-demand by construction, shared, and instrumented.** Concurrent HTTP connections for one
  camera share a VTM session and FFmpeg remux. Each connection still has its own id, source
  address and User-Agent in the log. A late join gets a bounded rolling MPEG-TS tail, then the
  live stream; a slow consumer is disconnected before it can build an unbounded queue or stall
  the other viewers. The shared session closes when its last consumer leaves. No client, no VTM,
  no camera drain; the bridge never generates a request of its own.
- **A session cannot outlive its consumer.** The request socket is watched for a peer close, so
  a consumer that disappears is noticed within half a second even when no video is flowing and
  there is nothing to write to it — which is exactly when a battery camera is asleep and the
  cloud session is most expensive. As a backstop, a session that gets no video at all within
  `--first-video-timeout` (25 s by default, under go2rtc's hardcoded 30 s) closes itself instead
  of being left behind. Before 0.1.3 both cases leaked a cloud session that the bridge's own
  keepalives then held open indefinitely.
- **A camera timeout is not a reason to wake the camera again.** When a session ends because the
  camera went offline mid-stream, the bridge withholds the next VTM session for
  `--timeout-cooldown` (30 s by default, `0` disables it). A consumer that reconnects the instant
  its response closes — FFmpeg through go2rtc does exactly this — is made to wait instead of
  waking a camera that has only just fallen asleep. The cooldown is a pause between inbound
  requests, never a request the bridge originates, and it ends early if the consumer leaves.
  The same pause follows a session that ended because the stream carried no usable parameter
  sets: a CPD5 doorbell, 2 sessions served out of 221 in 7 h (2026-12-31), was being woken
  about once a minute before this — the cooldown now doubles the wait on every failure.
- **The payload is not always MPEG-PS, so the demuxer is decided, not assumed.** The VTM
  relay hands over whatever the camera produces, and this family produces both: MPEG-PS,
  which FFmpeg demuxes directly, and RTP carrying RFC 6184 H.264 or RFC 7798 HEVC. No
  single FFmpeg input format reads both, and `rtp` is not one of them — it wants a UDP URL
  and an SDP, and the packets are already here. So every session reads the leading video
  packets first, classifies the transport from that prefix, and a payload that is RTP is
  depacketized into an Annex-B elementary stream (single NAL units, STAP-A and AP
  aggregates, FU-A and FU fragments) before FFmpeg is started with `-f h264` or `-f hevc`
  and `-use_wallclock_as_timestamps`, without which the MPEG-TS muxer refuses a stream
  that has no container to carry a timestamp. An MPEG-PS stream keeps the same demuxer and
  is forwarded byte for byte, except when a mid-GOP join needs cached HEVC parameter sets.
  The price is up to eight packets of added latency on every session, because the decision
  has to happen before FFmpeg exists.
- **A connection that joins the stream mid-GOP gets the parameter sets it arrived without.**
  A camera keeps one encoder timeline across sessions, so a second connection — the one a
  player opens beside the first — attaches between keyframes and receives slices only: the
  parameter sets belong to the keyframe the stream opened with, not to the session, and a
  battery camera's keyframe interval is longer than any client waits. Such a join used to
  open FFmpeg's `mpeg` demuxer and produce nothing at all, `bytes=0`, until the client gave
  up on it. The bridge now caches complete parameter sets per camera for RTP and for H.264
  and HEVC inside MPEG-PS. For PS, it reads video PES payloads but leaves the camera's packets
  alone;
  when a later join starts without VPS/SPS/PPS, it writes the cached sets first in a new
  timestamped video PES, inside a pack header copied from that camera's stream. FFmpeg
  then reads the original PS (video only, see the audio bullet below) and the next keyframe
  can decode. A cold
  cache is not a dead end: the bridge reads on for up to ten seconds past the eight-packet
  prefix for a parameter set the camera's next keyframe carries, and can open an RTP join on
  the parameter sets the VTM handshake carried (see below). Only a continuous RTP stream of
  real media that still yields no readable set — with nothing cached, nothing in the head and
  no key that decrypts it — ends with an explicit codec-initialisation error instead of
  holding the HTTP response open while FFmpeg produces zero bytes; the consumer can then
  reconnect with a fresh session that may open on a keyframe. So does an MPEG-PS join that
  carried no sets: the session waits for the camera's next keyframe for up to 30 s — past
  the 25.45 s at which FFmpeg's probe used to give up, the instant a CPD5's rare keyframe
  tended to arrive (two sessions served in 7 h, both at ~25.45 s; 219 ended empty) — and
  hands FFmpeg the buffered stream once the sets are in it. A prefix whose transport was
  merely read wrong keeps the old warning-and-serve behaviour. The cache keeps each camera's
  last complete sets and has no expiry; a camera that changes its encoder parameters may
  therefore need a fresh session that supplies the new complete set before later joins use it.
  It is written through to `--parameter-cache-file` (the add-on's supervisor points that at
  `ezviz_parameter_sets.json` beside the token) on every remember, so the sets a session paid
  a keyframe to learn survive a restart — a CPD5 lost them on every service restart until 0.5.4.
  The write is a read-merge-write of that file, not a rewrite: one proxy runs per camera and
  they share the file, so a camera's new sets leave every other camera's entry alone.
- **The VTM handshake's stream head is a mid-GOP join's parameter sets.** The StreamInfoRsp
  the cloud answers the session's start with carries a `streamhead` field: the codec header
  (H.264 SPS/PPS, HEVC VPS/SPS/PPS) the camera's stream opened with, out of band. A camera
  that never repeats its parameter sets in-band — measured on a CPD5 doorphone: twenty-five
  seconds of MPEG-PS packets without one readable set, FFmpeg dying with `dimensions not
  set` while the stream itself was healthy — cannot be served from the payload at all, and
  the head is the only other place the sets exist. The bridge decodes it (the cloud sends
  base64) and validates it to the same bar as everything else it hands a decoder — a bar that
  does more work than it sounds here, because some heads are not Annex-B at all: the one
  measured on that same doorphone is a structure that starts with the IMKH magic, declares
  no offsets, and carries the sets embedded at a position nothing in it names, so the units
  inside it are scanned for — a byte that reads as an H.264 SPS header naming a real profile,
  followed by one that reads as a PPS, is where they start. Either way the bridge opens a
  mid-GOP join on the head: for MPEG-PS, the sets wrapped in a pack of the camera's own
  framing; for RTP, as an Annex-B prelude ahead of the join's depacketized slices. A
  handshake that carries no head, or one that does not read, is logged with the head's own
  bytes — the head is the diagnostic ground for exactly this failure.
- **FFmpeg's probe of a container input waits out a keyframe interval.** FFmpeg's own probe
  of an `mpeg` or `mpegts` input gives up once it has read about five MiB without the stream
  parameters -- a mid-GOP join of a camera whose keyframe interval is longer than that then
  dies as a remux failure (`dimensions not set`, nothing served) while the stream itself is
  healthy. The probe window is stretched to 25 s and 64 MiB, under the thirty seconds go2rtc
  gives a source that has produced nothing: a join that catches its keyframe within the window
  is served from it, and one that never carries its parameters fails after the window with a
  log that says so. A stream whose parameters arrive early still probes early -- the window is
  a bound, not a delay. Since 0.5.4 that wait for MPEG-PS belongs to the session (above), and
  since 0.5.6 the MPEG-PS probe is back to 5 s: with the sets in hand FFmpeg still ran its
  full 25 s window (21.6 s measured on the CPD5 after a prelude that already carried them --
  28.2 s from the consumer's connect, 1.8 s inside go2rtc's 30 s). MPEG-TS keeps the long one,
  and so does an MPEG-PS join the session cannot wait for — an encrypted (or key-refused)
  stream, whose sets read only through the decryptor mid-stream.
- **A camera on the bridge's own network can be served from its own LAN stream.** The
  cloud session joins a stream the camera is already sending, and a camera that never
  repeats its parameter sets in-band — measured on a CPD5 doorphone: twenty-five
  seconds of packets without one readable set, and a stream head that turned out to be
  a forty-byte Hikvision structure with no sets in it either — serves a mid-GOP join
  nothing at all, whatever the probe waits for. The camera's own SDK stream, requested
  from the camera itself, is the other way in: it starts with a keyframe, because there
  was nothing before it. Per camera, `prefer_lan: true` trades the cloud relay for that
  stream, opened on the camera's LAN address with the same local SDK the EZVIZ app
  uses there and remuxed like any other. The cloud session remains the fallback, served
  the moment the LAN stream cannot be established, with a line that says why — the
  camera being off the network, or its LAN stream speaking the ECDH transport, which
  the live layer the bridge serves does not carry. A camera with a stored verification
  code gets one more attempt before that fallback: the port-8000 HCNetSDK preview —
  the app's other LAN dialect, logged in with that code and running the app-observed
  live-view plan, whose last step asks the camera for an I-frame. The whole LAN phase
  shares one 3.5 s budget instead of handing each candidate its own `first_video_timeout`:
  a kit serial plus two halves plus the command port at 25 s each put the cloud fallback
  29-35 s after the consumer connected — past go2rtc's 30 s, so the fallback could never
  serve the consumer whose request had paid for the LAN trial (measured on the CPD5,
  2026-12-31). Every candidate draws from that one deadline and a spent LAN phase falls
  straight back to the cloud. The command-port attempt names its endpoint and which
  credential it logs in with: the verification code from the camera's options when there
  is one, the stored media key otherwise — which is not guaranteed to be that code. Every
  attempt names itself in the log, so where a LAN path died is never a guess. A camera with Video
  Encryption on keeps the cloud stream, which is where the bridge can decrypt it. The
  on-demand rule is unchanged: no consumer, no stream — and a battery camera is woken
  by a LAN stream exactly as it is by a cloud one.
- **The audio this bridge serves is RTP's; a container's own track is left out.** A camera that
  puts its video on RTP puts its sound there as well, under a second payload type: RFC 3640
  MPEG4-GENERIC in `AAC-hbr` mode, depacketized as its own second FFmpeg input (below). What an
  MPEG-PS stream carries inside its container is not mapped: FFmpeg cannot resolve this family's
  in-container audio (a CPD5 doorbell's: read as mp2, `Header missing` from the first second), and
  a stream without codec parameters keeps FFmpeg's probe running to its analyzeduration limit --
  25.45 s measured -- after which the muxer fails the whole remux (`sample rate not set`, exit
  234) even when the video's parameters were in hand. The remux is given `-an`, which serves the
  video at once. Audio over MPEG-PS is therefore unavailable until a camera turns up whose track
  FFmpeg can actually open.
- **Of that configuration, one field is read and one is assumed, and the session says which.**
  The sample rate is not in the payload at all, so it comes from the family's SDP convention
  (AAC-LC, 16 kHz). The channel count is: an Access Unit opens with an element id that names one
  channel or a pair of them, so the session reads it and says whether it read it or fell back to
  the default. It also reports how many payloads it could not read at all, and the interval
  measured between the packets beside the sample rate that interval implies, which is the only
  cross-check the rate can have. A camera that differs is visible in the log rather than audible
  on the speaker.
- **It costs a short read-ahead, and it is paid only by cameras that have no audio.** FFmpeg has
  to be told about that second input before it starts, because an input it opens and never gets a
  frame from blocks it for good, so the session keeps reading its leading packets for up to
  `audio_window` seconds (2 by default) looking for the audio. A camera whose audio starts with
  its video pays nothing for that; one that never sends audio pays the two seconds, once per
  session. `audio_window: 0` turns the audio path off and serves video only. If the camera's audio
  then stops mid-session, that input is ended after five seconds of silence so the video keeps
  flowing, because FFmpeg stops muxing altogether on an input with no data in it. From there the
  session has no sound, and audio the sink could not hand over is counted and warned about rather
  than lost quietly. An MPEG-PS session is unaffected: it carries its own audio inside the
  container and waits for nothing.
- **The video also waits in a bounded queue, because with two inputs FFmpeg does not drain the
  video while it waits for the audio.** FFmpeg probes the video input before it opens the audio
  one, and its interleaver reads the video no further ahead than the audio's timestamps: for the
  whole session the video is read with a delay, and a blocking stdin holds less than a second
  of it. A parked video write parks the only thread that feeds the audio pipe too, and the cycle
  that follows — the pipe empty, FFmpeg waiting on it, the stdin full, the pump parked — is the
  deadlock that muted sessions whose camera was sending audio the whole time; until 0.1.14 the
  stall watchdog broke it by ending the audio, five seconds after the last packet it served.
  Now the video goes through the same kind of bounded queue as the audio: the write cannot park,
  the queue holds more than a probe's worth of a camera's stream, and a stdin that stays jammed
  past the bound drops the oldest chunks — counted, and warned about — rather than parking the
  audio with it. The audio, in turn, keeps the clock of its own demuxer rather than the read
  time: the pipe is read in bursts once the video's probe is over, and a read time would stamp
  seconds of audio into one instant. Its timeline is placed against the video's by the gap this
  session measured between its first audio packet and its first video one. A session without
  audio keeps its blocking stdin: one input has no interleaver, and backpressure that reaches
  the camera is the behaviour a single stream wants.
- **A stream that produces nothing now says which of the two it is.** A payload that is
  RTP with no H.264 or HEVC parameter set to name it, and packets the depacketizer cannot
  read, are counted and logged rather than left as a bare `bytes=0`: a continuous RTP stream
  with no set to open on ends with the packet count and the options that can help, instead of
  sitting open while FFmpeg produces nothing. One RTP session can
  carry more than one payload type — the CS-C8c sends its metadata alongside its video — and
  the count of what was skipped does not say what it was, so a session that saw a second type
  also reports what each type carried: how many packets, how many of them held media at all,
  and the size range of those payloads. Up to six types are printed, with a count of any
  beyond that. With the diagnostic on it adds the RTP header and the first bytes of each
  type's first media packet, which is what names a codec. A second payload type that is not
  audio is reported rather than dropped in silence: the line says when its media started
  against the window the session was willing to wait for it, which is the reading that fixes
  that window when it turns out to be too short.
- **A remux that produces nothing can be explained, not guessed at.** FFmpeg's stderr is
  discarded by default; with `log_ffmpeg_stderr` (or `--log-ffmpeg-stderr` on the proxy) it is run
  at `info` and its output logged, bounded to 20 lines and then a single suppression notice. It
  also reports the detected payload transport (MPEG-PS, MPEG-TS, RTP or unknown) and where its
  signature sits in the leading payload — the same reading the demuxer is chosen from, so a
  diagnostic that disagrees with the demuxer is itself the bug. When the transport is anything
  but MPEG-PS it goes further and prints the first eight packets of the session — or all of them,
  if the session ends first: the length, the RTP header fields decoded, the leading bytes, and the
  payload sliced out at the offset `pyezvizapi`'s own unwrap computes. That last line is the one
  that answers the useful question — where the video starts and what codec it is — which a
  24-byte head cannot, since an RTP header alone is 12 bytes plus up to 60 bytes of CSRC list
  plus a variable-length extension. This is the first thing to turn on when a camera sends video
  but no MPEG-TS comes out.
- **Timestamps you can line up with other logs.** Every line carries an ISO-8601 local time to
  the millisecond, and each session reports `session opened`, `first-video` (the camera starting
  to send) and `first-byte` (the consumer starting to receive), so a wake-up can be measured
  against Frigate, go2rtc and Home Assistant rather than guessed at.
- **A log that names the build it came from.** The first line of the bridge's own log is its
  version, read from the installed package's metadata — the same number the store shows, with
  one home and no way to drift. A log without it invites guessing which release it is running,
  and a wrong guess there sends the whole diagnosis down the wrong path.
- **Session handling in one place.** The token is verified before every proxy start and renewed
  when the cloud stops accepting it. It is kept on `/data`, because a fresh login on every
  start is a login EZVIZ counts and rate-limits. A proxy that finds the session refused while
  it is running — the library's own renewal turned down — ends its streams, logs
  `reason='session expired'` and exits with code 3; the supervisor reads that as "log in
  again", not as a crash, and starts it back through the same token check. Before 0.1.18 such
  a proxy kept failing every stream until the add-on was restarted by hand.
- **The password never reaches a command line.** The login happens in-process and the proxies
  receive only a token file, so the credential stays out of the process table.
- **Two-factor accounts are answered, not retried.** A login that asks for a code says so and
  stops; the `mfa_code` option carries the code EZVIZ emails, and anything the user alone can
  fix — a missing code, a refused credential, a locked account — stops rather than burning
  logins on a retry loop.

## Running it outside Home Assistant

```bash
pip install .
ezviz-stream-bridge --options ./options.json --token-file ./ezviz_token.json
```

`options.json` takes the same shape as the add-on options:

```json
{
  "username": "your@email.example",
  "password": "your-account-password",
  "region": "apiieu.ezvizlife.com",
  "cameras": [
    { "serial": "BB1234567", "port": 8558, "verification_code": "ABCDEF" },
    { "serial": "CC7654321", "port": 8559, "prefer_lan": true }
  ],
  "log_level": "info",
  "log_ffmpeg_stderr": false,
  "audio_window": 2
}
```

The second camera in the example carries the one per-camera switch besides the port:
`prefer_lan` (off by default) serves that camera from its own LAN stream first, with the
cloud stream as the fallback — for a camera that never repeats its parameter sets
in-band, which no cloud join can serve. The `verification_code` stays per camera too,
for the cameras with Video Encryption on.

Keys a two-factor or encrypted-camera setup adds are left out above too: `mfa_code` (the
verification code EZVIZ emails when a fresh login asks for one), `decrypt_encrypted_video`
and `media_key_code`. The MQTT telemetry keys (`mqtt_host` and friends, empty host = off) are
documented in the add-on README's telemetry section, which is where the feature lives. One of
them is `mqtt_tls` (boolean, default `false`): it wraps the connection to the broker in TLS
with the system's certificate authorities. Recommended for any broker that is not on the same
host — the config warns when a non-loopback `mqtt_host` is combined with credentials and no
TLS, because that sends the broker login and every camera state in cleartext. The command
topics (`ezviz/<serial>/<entity>/set`) carry no authentication of their own — the broker's ACLs
are the only thing between the LAN and the cameras, so give the broker credentials and an ACL
that separates the bridge's login from Home Assistant's (the add-on README's telemetry section
has a concrete Mosquitto example).

Three more are optional because their defaults live in the proxy: `first_video_timeout`
(seconds a session waits for the camera's first video packet, 25 by default, `0` waits
indefinitely) and `timeout_cooldown` (seconds a new session is withheld after a camera
timeout, 30 by default, `0` disables it). They are the proxy's `--first-video-timeout` and
`--timeout-cooldown`, passed through only when set. `max_stream_duration` optionally caps
the lifetime of a shared upstream and closes all its HTTP consumers at once; it defaults to `0`
(disabled), and consumers that reconnect start a fresh session.

`serial` is the device serial, **not** the six-letter verification code printed on the camera.
The easiest way to find it is to fill in the credentials, leave `serial` empty and start once:
the run fails, and the log then lists every camera on the account with its serial. It is also in
the EZVIZ app under *Settings → Device Information*, and on the device label near the QR code.
`region` is the full API host: `apiieu.ezvizlife.com` for Europe, `apius.ezvizlife.com` for the
Americas, `apiisgp.ezvizlife.com` for Singapore; the wrong one looks exactly like a wrong
password. A host outside `*.ezvizlife.com` is refused at configuration time unless the
`allow_custom_region` option is set — a typo'd region must not send you chasing the password.

A single camera's proxy can also be run on its own, which is the quickest way to watch one
connection's lifecycle: `python -m ezviz_stream_bridge.proxy --help`. `--first-video-timeout`
sets the no-video budget (`0` disables it, restoring the pre-0.1.3 behaviour of waiting
indefinitely), `--timeout-cooldown` sets how long a new session is withheld after a camera
timeout (`0` disables it), `--audio-window` sets how long the session reads ahead for the
camera's audio before starting FFmpeg (`0` serves video only), and `--max-stream-duration`
sets the optional hard lifetime for a shared stream (`0` disables it). `--parameter-cache-file`
points the per-camera parameter-set cache at a file so it survives a restart (the supervisor
passes it, and passes `--verification-code-in-use` when the media key is the camera's
verification code from the options). `--log-level debug` adds the
consumer's request headers to the log.
`--log-ffmpeg-stderr` captures FFmpeg's own diagnostics when a stream produces no output, and with
it the leading packets of any payload that is not MPEG-PS, and — for a session that carries more
than one RTP payload type — the first bytes of each type's first media packet, up to six types.

The stream's port also answers `GET /status` with a small JSON document (the camera's serial,
how many consumers are connected, how many cloud sessions are open, how many the proxy has
opened, consecutive failed wake-ups, cooldown seconds remaining, uptime) — handy to check
"is anything watching this camera", logged like any other connection. `/status` is a reserved
path: `--path /status` is refused at start-up. The stream itself stays unauthenticated — map
the port only to a trusted network. The one guarded exception on the same port is `/reboot`,
below.

The same port also answers `POST /reboot` with the one deliberate mutation on it: the
cloud is asked to restart the camera, the answer says whether it acknowledged, and the
request is logged like any other connection. It exists because a camera whose stream has
gone dry may need exactly that restart — and because the bridge's own log is where the
effect belongs, a minute later, when the camera's first LAN attempt meets it fresh.

Unlike the stream, `/reboot` requires a shared secret: it answers 403 unless the add-on's
`reboot_token` option is set, and the caller must send the token in the `X-Reboot-Token`
header. The reason is CORS. Reading the stream is a `GET`, but a `POST` is what a web page
can drive cross-origin without asking: a header-less `POST` is a *simple request*, which any
page you visit on the LAN can fire at this port with plain JavaScript and no preflight. That
is tolerable for a stream that is public on the network anyway; it is not tolerable for a
state-changing action on a physical device.

```bash
curl -X POST -H 'X-Reboot-Token: <the value of the reboot_token option>' \
    http://<ha-ip>:8558/reboot
```

`8558` here is the camera's mapped stream port, the same one the `.ts` URL uses.

## Investigation tools

The probes used to establish what this device does and does not expose. Run them against your
own equipment only.

```bash
python3 tools/probe_local_ports.py <camera-ip> 120   # TCP/UDP state, awake vs asleep
python3 tools/sadp_probe.py <camera-ip>              # SADP discovery + UDP signaling
python3 tools/analyze_l2_frames.py <capture.pcap>    # parse the proprietary 0x8d8d frames
.venv/bin/python tools/check_media_key.py <capture>  # test a verification code, offline
python3 tools/p2p_arp_analyze.py <pcap> <mac> <ip>   # live view: LAN-local or cloud relay?
python3 tools/probe_local_sdk_register.py --serial <serial> --host <ip> --token-file <file>
```

`check_media_key` — run with the project venv, it needs `pycryptodome` — tests a typed
verification code against the encrypted parameter sets in a capture, entirely offline: no
cloud request, no camera wake-up, and the code is read through `getpass` so it stays out of
shell history. `probe_local_sdk_register` is **not** read-only: it makes cloud calls that can
email a verification code to the account, and its connections wake a battery camera exactly
the way a consumer's would.

They are kept here because the negative results are the useful ones: they are what tells you
this camera has no local listener, rather than that you configured something wrong.

## Development

```bash
pip install -e '.[dev]'
pytest
ruff check .
```

GitHub Actions runs the same lint and test gates on every pull request and push to `main`. The
logs are retained in the Actions run, and a failing run comments on its pull request or opens an
issue for `main`.

The RTP and MPEG-PS paths are verified against the FFmpeg the add-on actually runs, not the one
on a development machine: the image installs Debian's, and a remux that worked on a laptop has
failed inside the container before. The script builds synthetic H.264, HEVC and AAC streams,
packetizes them the way RFC 6184, RFC 7798 and RFC 3640 say a camera does, and runs them through
the real session. It checks the prefix classification, FFmpeg arguments, remuxed streams and
decodability. The ADTS rebuilt from the AAC
Access Units has to be the ADTS FFmpeg wrote, byte for byte, and the MPEG-TS has to carry streams
that decode. The unit suite also generates a short HEVC MPEG-PS with the installed FFmpeg and
checks that a parameter-set prelude still probes and decodes when prepended to it.

```bash
tools/verify_rtp_against_addon.sh
```

## Credits

[pyezvizapi](https://github.com/RenierM26/pyEzvizApi) by RenierM26 does the entire EZVIZ
protocol implementation — cloud API, stream framing, and the MPEG-PS remux helper this project
replaced with its own interruptible one. It is also what the official Home
Assistant EZVIZ integration uses. This project used to stop at the stream; since 0.2.9 its
telemetry publishes the entities the official integration covered (motion, battery, switches,
the last alarm), so on a Frigate-only instance that integration has nothing left to hold.

## Licence

MIT. See [LICENSE](LICENSE).

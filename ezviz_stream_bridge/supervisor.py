"""Runs one instrumented proxy per camera and keeps them up.

Each proxy is a long-lived HTTP server, so under normal operation it never exits.
Every exit is therefore treated as a failure and retried with a growing delay --
capped, because the two common causes (the cloud refusing us, or a serial that does
not exist on the account) are not fixed by trying harder, and a tight restart loop
would fill the add-on log and keep waking the camera.
"""

from __future__ import annotations

import json
import logging
import signal
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from types import FrameType
from typing import Any

from pyezvizapi.client import EzvizClient

from . import __version__
from .config import BridgeConfig, CameraConfig
from .media_key import MediaKeyStore
from .token import (
    SESSION_REJECTED_EXIT,
    TokenStore,
    UserActionRequiredError,
    read_token_file,
    stored_feature_code,
    write_owner_only,
)

_LOGGER = logging.getLogger(__name__)

# Backoff between restarts of the same camera, in seconds.
FIRST_BACKOFF = 5.0
MAX_BACKOFF = 300.0

# A proxy that stayed up this long is considered healthy, so its next failure starts
# from the shortest delay again. Without this, one bad night would leave a camera on
# the five-minute delay for as long as the add-on runs.
HEALTHY_AFTER = 120.0

POLL_INTERVAL = 1.0
# How long a proxy gets to exit on its own after SIGTERM before it is killed. The
# proxy has an FFmpeg child to tear down, so this is not instant.
SHUTDOWN_GRACE = 10.0
# After SIGKILL, only long enough to reap the child. A killed process cannot refuse.
SHUTDOWN_KILL_GRACE = 2.0

# How often a running camera proxy is asked "are you still serving": a GET of its
# own /status on the loopback. A proxy that is alive but wedged -- a handler
# deadlocked on the hub, an FFmpeg that will not die -- never exits on its own,
# and process liveness alone would leave a camera dark for weeks while the log
# says "proxy up". The interval is deliberately slow: every probe is logged by
# the proxy like any other connection.
HEALTH_CHECK_INTERVAL = 60.0
# One probe's budget. A proxy mid-teardown can take a moment to answer.
HEALTH_CHECK_TIMEOUT = 5.0
# Consecutive failed probes before the proxy is terminated and comes back through
# the normal backoff: one slow answer is not a wedge.
HEALTH_CHECK_FAILURES = 3


@dataclass
class _Proxy:
    """State of one supervised process: a camera's proxy, or the telemetry.

    `camera` is None for the telemetry process, which serves every camera and is
    started only when an MQTT broker is configured. One bookkeeping type for both
    because the restart policy is the same: anything that dies comes back with a
    growing, capped delay.
    """

    camera: CameraConfig | None
    process: subprocess.Popen[bytes] | None = None
    started_at: float = 0.0
    failures: int = 0
    next_attempt_at: float = 0.0
    logged_wait: bool = field(default=False, repr=False)
    # Set when the proxy's exit said the cloud stopped accepting the session: the
    # next start's token check may not lean on a recent one, which would bless the
    # very session the cloud just refused.
    needs_login: bool = field(default=False, repr=False)
    # Consecutive failed /status probes, and when the last one ran: the health
    # check's own bookkeeping, reset by the first healthy answer.
    health_failures: int = field(default=0, repr=False)
    last_health_at: float = field(default=0.0, repr=False)

    @property
    def label(self) -> str:
        """What log lines call this process."""
        return f"Camera {self.camera.serial}" if self.camera else "Telemetry"

    @property
    def running(self) -> bool:
        """True while the process is alive."""
        return self.process is not None and self.process.poll() is None

    @property
    def backoff(self) -> float:
        """Delay before the next start attempt."""
        if self.failures <= 1:
            return FIRST_BACKOFF
        return min(FIRST_BACKOFF * 2 ** (self.failures - 1), MAX_BACKOFF)


# The per-camera media keys, the cloud-request guard and the MQTT broker
# credentials live BESIDE THE TOKEN -- wherever the token was put, not in a
# fixed /data the non-add-on deployment may not even have. The names are fixed;
# the directory is the token file's own, so a --token-file somewhere writable
# keeps the whole bridge working out of that one directory.
MEDIA_KEYS_NAME = "ezviz_media_keys.json"
MEDIA_KEY_GUARD_NAME = "ezviz_cloud_key_attempts.json"
MQTT_CREDENTIALS_NAME = "mqtt_credentials.json"
# The parameter sets each camera's stream opened with, so a proxy restart does not start
# cold: a mid-GOP join is served from them instead of waiting for a keyframe again.
PARAMETER_SETS_NAME = "ezviz_parameter_sets.json"
# The serials the telemetry last discovered, so a camera removed from the options
# has its Home Assistant entities retired on the next start.
PUBLISHED_SERIALS_NAME = "ezviz_published_serials.json"
# The shared secret POST /reboot requires, when the reboot_token option is set.
# A credential in its own right: owner-only, beside the token, off the command line.
REBOOT_TOKEN_NAME = "ezviz_reboot_token.json"  # noqa: S105 - a file name, not a secret


class Supervisor:
    """Starts the proxies and supervises them until asked to stop."""

    def __init__(  # noqa: PLR0913 - one keyword per dependency the tests inject
        self,
        config: BridgeConfig,
        token_store: TokenStore,
        *,
        executable: str = sys.executable,
        monotonic: Callable[[], float] = time.monotonic,
        media_keys: MediaKeyStore | None = None,
        urlopen: Callable[..., Any] = urllib.request.urlopen,
    ) -> None:
        self._config = config
        self._tokens = token_store
        # The proxy runs as `python -m ezviz_stream_bridge.proxy`, so the executable is
        # this interpreter. Kept injectable for tests.
        self._executable = executable
        self._now = monotonic  # injected so tests do not have to sleep
        self._urlopen = urlopen  # injected so the health probe tests answer offline
        self._proxies = [_Proxy(camera=camera) for camera in config.cameras]
        # One telemetry process when an MQTT broker is configured; None keeps the
        # add-on exactly where it was for anyone who only wants video.
        self._telemetry = _Proxy(camera=None) if config.mqtt_host else None
        self._stopping = False
        self._fatal = False
        # The satellite stores ride with the token: deriving them from its file
        # keeps every writable the bridge owns in one place, and the non-add-on
        # deployment as functional as /data.
        beside = token_store.path.parent
        self._media_keys = media_keys or MediaKeyStore(
            beside / MEDIA_KEYS_NAME, beside / MEDIA_KEY_GUARD_NAME
        )
        self._mqtt_credentials = beside / MQTT_CREDENTIALS_NAME
        self._published_serials = beside / PUBLISHED_SERIALS_NAME
        self._parameter_sets = beside / PARAMETER_SETS_NAME
        self._reboot_token = beside / REBOOT_TOKEN_NAME

    def run(self) -> int:
        """Supervise until a signal asks for shutdown. Returns a process exit code."""
        self._install_signal_handlers()

        # The version first, because a log that cannot name the build it came from sends
        # a diagnosis down the wrong path: an operator comparing a log against a release
        # ends up guessing, and the guess has been wrong once already. The package's
        # own `__version__` is the one home for the number, so this cannot drift from
        # what `--version` prints.
        _LOGGER.info("ezviz-stream-bridge %s", __version__)

        # A consumer reaches the stream at the Home Assistant host IP on the port the
        # add-on publishes in its Network tab -- NOT at an add-on hostname. An earlier
        # version advertised `local-ezviz_stream_bridge`, which does not resolve from a
        # store-installed add-on's container (go2rtc failed with "no such host"); the
        # host IP + mapped port is what actually works.
        _LOGGER.info(
            "Serving %d camera(s). Map each port in the add-on's Network tab, then use "
            "http://<home-assistant-ip>:<port>/<serial>.ts",
            len(self._proxies),
        )
        for proxy in self._proxies:
            _LOGGER.info(
                "  %s -> port %d, path %s%s",
                proxy.camera.serial,
                proxy.camera.port,
                proxy.camera.path,
                ", its own LAN stream first, the cloud as fallback"
                if proxy.camera.prefer_lan
                else "",
            )

        # Said once, at start-up, because it is the mistake that costs the user a
        # battery rather than a stream: every HTTP client opens a new cloud session
        # and wakes the camera, so a continuously-connected consumer never lets it sleep.
        _LOGGER.info(
            "These streams are on-demand. Leave Frigate's detect and record off for "
            "battery cameras: a permanent consumer keeps the camera awake and flattens it."
        )

        # A fatal login stops the add-on, and the pass that decided it must be
        # the pass that stops spending: an exception inside the loop reaches
        # this finally, so the proxies still get their teardown.
        try:
            while not self._stopping:
                self._reconcile()
                time.sleep(POLL_INTERVAL)
        finally:
            self._shutdown()
        return 1 if self._fatal else 0

    def _install_signal_handlers(self) -> None:
        """Ask for a clean shutdown on the signals s6 uses to stop the add-on."""
        for received in (signal.SIGTERM, signal.SIGINT):
            signal.signal(received, self._on_signal)

    def _on_signal(self, signum: int, _frame: FrameType | None) -> None:
        """Record the stop request; the work happens on the main loop."""
        _LOGGER.info("Signal %s received: stopping.", signal.Signals(signum).name)
        self._stopping = True

    def _reconcile(self) -> None:
        """Bring every process back to "running", one pass."""
        supervised = [*self._proxies]
        if self._telemetry is not None:
            supervised.append(self._telemetry)
        # The pass is two phases: first account for what the pass found (a
        # health check, an exit, a wait), collecting the processes this pass
        # will start; then one shared token check for all of them, then the
        # starts. One pass can start several cameras at once -- a boot, or a
        # cloud outage that took them all down -- and checking the token per
        # start spent one identical cloud call per camera (SUP-03). The token
        # store's trust window dedupes the plain checks, but a proxy that just
        # reported the session rejected forces its check past that window, and
        # several such proxies in one pass stacked one forced check each.
        to_start: list[_Proxy] = []
        for proxy in supervised:
            if self._stopping:
                # A fatal failure stops the add-on mid-pass; the cameras still
                # ahead of this one must not each spend another login on an
                # account the first one already said is unusable.
                return
            if proxy.running:
                self._health_check(proxy)
                continue

            exited = proxy.process
            if exited is not None:
                self._note_exit(proxy, exited)

            now = self._clock()
            if now < proxy.next_attempt_at:
                if not proxy.logged_wait:
                    _LOGGER.info(
                        "%s: next attempt in %.0fs.",
                        proxy.label,
                        proxy.next_attempt_at - now,
                    )
                    proxy.logged_wait = True
                continue

            to_start.append(proxy)

        # A signal may have landed mid-loop; the pass stops spending like the
        # loop above already does.
        if self._stopping:
            return
        if to_start and not self._ensure_for_pass(to_start):
            return
        for proxy in to_start:
            # Same check the collection loop makes per iteration: a signal that
            # landed during the shared check must not start the rest of the pass.
            if self._stopping:
                return
            self._start(proxy, ensured=True)

    def _ensure_for_pass(self, starting: list[_Proxy]) -> bool:
        """One token check shared by every process this pass starts.

        Forced when any of them just reported the session rejected -- the very
        case where trusting a recent check is wrong -- so the one check covers
        the strongest demand any start in the pass makes. False when nothing
        should start this pass: a login only the user can fix has stopped the
        add-on, or every start has been rescheduled onto its own backoff.
        """
        try:
            self._tokens.ensure(force=any(proxy.needs_login for proxy in starting))
        except UserActionRequiredError as err:
            # Retrying cannot help: a missing verification code, a refused
            # credential or a locked account are all the user's to fix, and
            # the shared check means this is said once for the whole pass, not
            # once per camera. Stopping makes the add-on show as failed, which
            # is the honest state and the only one that gets the user to read
            # the log.
            _LOGGER.error("%s", err)
            self._fatal = True
            self._stopping = True
            return False
        except Exception as err:  # noqa: BLE001 - the reason is logged and retried
            # The same accounting each start used to apply to itself, paid by
            # every process this pass would have started: they all missed the
            # same session, and they all come back through their own backoff.
            for proxy in starting:
                proxy.failures += 1
                proxy.logged_wait = False
                proxy.next_attempt_at = self._clock() + proxy.backoff
            _LOGGER.error(
                "Cannot get a working EZVIZ session (%s); the %d process(es) due "
                "this pass retry in their own backoff.",
                err,
                len(starting),
            )
            return False
        for proxy in starting:
            proxy.needs_login = False
        return True

    def _health_check(self, proxy: _Proxy) -> None:
        """Probe a running camera proxy's /status; terminate it after repeated failures.

        Only the camera proxies answer HTTP -- the telemetry process has no port and
        is left to its own exit codes. The probe goes to 127.0.0.1: the proxy binds
        0.0.0.0 for its consumers, and the supervisor shares its network namespace.
        A proxy that answers stays alone; one that stops answering is terminated and
        comes back through the ordinary exit accounting and backoff, so a wedge costs
        one restart instead of a dark camera for weeks.
        """
        process = proxy.process
        if proxy.camera is None or process is None or not proxy.running:
            return
        now = self._clock()
        if now - proxy.last_health_at < HEALTH_CHECK_INTERVAL:
            return
        proxy.last_health_at = now
        try:
            with self._urlopen(
                f"http://127.0.0.1:{proxy.camera.port}/status", timeout=HEALTH_CHECK_TIMEOUT
            ) as response:
                healthy = response.status == HTTPStatus.OK
        except Exception:  # noqa: BLE001 - any probe failure counts the same
            healthy = False
        if healthy:
            proxy.health_failures = 0
            return
        proxy.health_failures += 1
        if proxy.health_failures < HEALTH_CHECK_FAILURES:
            return
        _LOGGER.error(
            "%s: %d health probes of /status failed; restarting the proxy.",
            proxy.label,
            proxy.health_failures,
        )
        proxy.health_failures = 0
        process.terminate()

    def _note_exit(self, proxy: _Proxy, exited: subprocess.Popen[bytes]) -> None:
        """Account for a proxy that has stopped, and schedule the retry.

        The finished process is passed in rather than read back off `proxy`, so the
        type is known without an `assert` -- which `python -O` strips, leaving the
        attribute access unguarded in exactly the build where a mistake is hardest
        to see.
        """
        code = exited.returncode
        uptime = self._clock() - proxy.started_at

        if uptime >= HEALTHY_AFTER:
            proxy.failures = 0

        proxy.failures += 1
        proxy.process = None
        proxy.logged_wait = False
        proxy.next_attempt_at = self._clock() + proxy.backoff

        if code == SESSION_REJECTED_EXIT:
            # Not a crash: the process found the session expired and stepped aside, because the
            # login it needs is one only this process can do. The next start goes through
            # `ensure()`, which renews the token or logs in again before it is back -- forced,
            # because a check that succeeded moments ago is exactly the one that would bless
            # the session the cloud has just refused.
            # The accounting stays the same as for any other exit, and that is deliberate: a
            # process that keeps coming back with this code straight after a fresh login is the
            # one case where hurrying would spend logins, and EZVIZ rate-limits them.
            proxy.needs_login = True
            _LOGGER.warning(
                "%s: the EZVIZ cloud no longer accepts the session (after %.0fs). "
                "Renewing it and restarting in %.0fs.",
                proxy.label,
                uptime,
                proxy.backoff,
            )
            return

        _LOGGER.warning(
            "%s: exited with code %s after %.0fs (failure %d). Retrying in %.0fs.",
            proxy.label,
            code,
            uptime,
            proxy.failures,
            proxy.backoff,
        )

    def _ensure_media_key(self, camera: CameraConfig) -> None:
        """Make sure this camera's media key is where the proxy reads it.

        A verification code typed in the options wins over the cloud: the camera
        encrypts with that code, and the cloud's copy of the key can be stale -- so
        it is stored and the cloud is not asked at all, which also means no
        verification email can be triggered on this path.
        """
        if camera.verification_code:
            self._media_keys.store_local(camera.serial, camera.verification_code)
            return
        serial = camera.serial
        if self._media_keys.get(serial):
            return
        token = read_token_file(self._tokens.path)
        if token is None:
            _LOGGER.warning(
                "Camera %s: no stored EZVIZ token yet, so its media key cannot be "
                "asked for this start.",
                serial,
            )
            return
        client = EzvizClient(
            token=dict(token),
            url=self._config.region,
            feature_code=stored_feature_code(token),
        )
        try:
            self._media_keys.ensure(client, serial, code=self._config.media_key_code or None)
        finally:
            client.close_session()

    def _start(self, proxy: _Proxy, *, ensured: bool = False) -> None:
        """Refresh the token if needed, then start this process.

        `ensured` is how `_reconcile` shares one token check across the whole
        pass; a direct call (and every test that drives one start on its own)
        still does its own check.
        """
        if not ensured:
            try:
                self._tokens.ensure(force=proxy.needs_login)
                proxy.needs_login = False
            except UserActionRequiredError as err:
                # Retrying cannot help: a missing verification code, a refused
                # credential or a locked account are all the user's to fix. Stopping
                # makes the add-on show as failed, which is the honest state and the
                # only one that gets the user to read the log.
                _LOGGER.error("%s", err)
                self._fatal = True
                self._stopping = True
                return
            except Exception as err:  # noqa: BLE001 - the reason is logged and retried
                proxy.failures += 1
                proxy.logged_wait = False
                proxy.next_attempt_at = self._clock() + proxy.backoff
                _LOGGER.error(
                    "%s: cannot get a working EZVIZ session (%s). Retrying in %.0fs.",
                    proxy.label,
                    err,
                    proxy.backoff,
                )
                return

        command = self._command_for(proxy)

        try:
            # stdout/stderr are inherited so the process's own messages land in the
            # add-on log, where the user is already looking, instead of being buffered
            # here and reprinted with a second timestamp.
            process = subprocess.Popen(command)  # noqa: S603 - fixed argv, no shell
        except OSError as err:
            proxy.failures += 1
            proxy.logged_wait = False
            proxy.next_attempt_at = self._clock() + proxy.backoff
            _LOGGER.error(
                "%s: could not start it (%s). Retrying in %.0fs.",
                proxy.label,
                err,
                proxy.backoff,
            )
            return

        proxy.process = process
        proxy.started_at = self._clock()
        proxy.logged_wait = False
        if proxy.camera is not None:
            _LOGGER.info(
                "Camera %s: proxy up on port %d (pid %d).",
                proxy.camera.serial,
                proxy.camera.port,
                process.pid,
            )
        else:
            _LOGGER.info(
                "Telemetry up, publishing to %s (pid %d).", self._config.mqtt_host, process.pid
            )

    def _command_for(self, proxy: _Proxy) -> list[str]:  # noqa: PLR0912 - one branch per option
        """The command line this process is (re)started with."""
        if proxy.camera is None:
            return self._telemetry_command()

        camera = proxy.camera
        if self._config.decrypt_encrypted_video:
            # The key is fetched before the proxy starts, and its absence is not fatal:
            # the proxy runs without it and refuses an encrypted stream with a message
            # naming the option, exactly as it would with the option off. The fetch is
            # wrapped for the same reason: a camera whose key cannot be had is not a
            # reason to take the add-on down for every camera it serves.
            try:
                self._ensure_media_key(camera)
            except Exception as err:  # noqa: BLE001 - the reason is logged and survived
                _LOGGER.error(
                    "Camera %s: fetching its media key failed (%s); its stream refuses "
                    "to play encrypted video until a restart fetches one.",
                    camera.serial,
                    err,
                )

        command = [
            self._executable,
            "-m",
            "ezviz_stream_bridge.proxy",
            "--serial",
            camera.serial,
            # 0.0.0.0 because the consumer -- go2rtc in another container -- connects
            # from outside this one. Nothing is published to the LAN unless the user
            # maps the port in the add-on's Network tab.
            "--host",
            "0.0.0.0",  # noqa: S104 - cross-container by design, unmapped by default
            "--port",
            str(camera.port),
            "--token-file",
            str(self._tokens.path),
            "--region",
            self._config.region,
            # Kept beside the token, like every other writable the bridge owns; the proxy
            # loads it at start and writes it whenever a session learns the sets.
            "--parameter-cache-file",
            str(self._parameter_sets),
            # The proxy logs the whole connection lifecycle, and at debug it also logs
            # the consumer's request headers -- the only extra identity the bridge can
            # offer. Without this the configured log level stopped at the supervisor.
            "--log-level",
            self._config.log_level,
        ]

        # Passed only when set: the proxy's own default is off, and adding the flag
        # unconditionally would be a no-op that reads like it does something.
        if self._config.log_ffmpeg_stderr:
            command.append("--log-ffmpeg-stderr")

        # Same rule, and for the same reason: the proxy has the default, and passing it here
        # would turn the add-on into a second place the number lives.
        if self._config.audio_window is not None:
            command += ["--audio-window", f"{self._config.audio_window:g}"]
        if self._config.first_video_timeout is not None:
            command += ["--first-video-timeout", f"{self._config.first_video_timeout:g}"]
        if self._config.timeout_cooldown is not None:
            command += ["--timeout-cooldown", f"{self._config.timeout_cooldown:g}"]
        if self._config.max_stream_duration is not None:
            command += ["--max-stream-duration", f"{self._config.max_stream_duration:g}"]
        if self._config.decrypt_encrypted_video:
            # Handed as a file rather than a value so the key stays out of the process
            # table, the same rule the token follows.
            command += ["--media-key-file", str(self._media_keys.path)]
        if camera.prefer_lan:
            # A per-camera choice: the flag follows the camera whose entry asked for
            # it, and a camera without it never sees the flag.
            command += ["--prefer-lan"]
            if camera.verification_code:
                # Presence only -- the code stays in the media-key file, off the command
                # line like every other credential; the proxy logs that its command-port
                # login uses the verification code.
                command += ["--verification-code-in-use"]

        if self._config.reboot_token:
            # The path only, never the value: the secret stays out of the process
            # table, the same rule as the token and the media keys. Written on every
            # start, so an option change needs no separate restart to take effect.
            self._write_reboot_token()
            command += ["--reboot-token-file", str(self._reboot_token)]
        else:
            # Clearing the option must also clear what it wrote: a reboot credential
            # on disk that nothing uses is a credential waiting to be read, and the
            # proxy refuses the endpoint when no file is passed.
            self._reboot_token.unlink(missing_ok=True)
        return command

    def _write_reboot_token(self) -> None:
        """Put the reboot shared secret where the proxy reads it, owner-only.

        Not fatal when the write fails: the proxy starts without the file and
        refuses POST /reboot with a log line naming the option, which is the
        honest state -- an endpoint that accepts reboots with no secret configured
        is the failure this file exists to prevent.
        """
        try:
            write_owner_only(
                self._reboot_token, json.dumps({"token": self._config.reboot_token})
            )
        except OSError as err:
            _LOGGER.error(
                "Could not write the reboot token file (%s); POST /reboot will refuse "
                "every request until the storage is fixed.",
                err,
            )

    def _telemetry_command(self) -> list[str]:
        """The telemetry process: one per add-on, serving every configured camera."""
        command = [
            self._executable,
            "-m",
            "ezviz_stream_bridge.telemetry",
            "--token-file",
            str(self._tokens.path),
            "--region",
            self._config.region,
            "--log-level",
            self._config.log_level,
            "--mqtt-host",
            self._config.mqtt_host,
            "--mqtt-port",
            str(self._config.mqtt_port),
            "--discovery-prefix",
            self._config.mqtt_discovery_prefix,
            "--poll-interval",
            f"{self._config.telemetry_poll_interval:g}",
            "--motion-off-delay",
            f"{self._config.motion_off_delay:g}",
        ]
        for camera in self._config.cameras:
            command += ["--serial", camera.serial]
        command += ["--published-serials-file", str(self._published_serials)]
        if self._config.mqtt_tls:
            command.append("--mqtt-tls")
        # Empty credentials are the common case on a broker with no ACLs; the flag
        # appears only when there is something to authenticate with.
        if self._config.mqtt_username or self._config.mqtt_password:
            self._write_mqtt_credentials()
            command += ["--mqtt-credentials-file", str(self._mqtt_credentials)]
        else:
            # Clearing both options must also clear what they wrote: a broker
            # credential on disk that nothing uses is a credential waiting to
            # be read, and the options no longer vouch for it.
            self._mqtt_credentials.unlink(missing_ok=True)
        return command

    def _write_mqtt_credentials(self) -> None:
        """Put the broker credentials where the telemetry reads them.

        Written on every telemetry start, so an option change does not need a
        separate restart to take effect, and never read back from disk into
        anything the supervisor logs.
        """
        payload = json.dumps(
            {
                "username": self._config.mqtt_username,
                "password": self._config.mqtt_password,
            }
        )
        try:
            write_owner_only(self._mqtt_credentials, payload)
        except OSError as err:
            # Not fatal: the telemetry starts without credentials, and its own
            # error on a broker that wants them is the clearer message.
            _LOGGER.error(
                "Could not write the MQTT credentials file (%s); the telemetry will "
                "connect without them.",
                err,
            )

    def _shutdown(self) -> None:
        """Stop every proxy, escalating to SIGKILL only if one will not go."""
        # Paired up front so the type is known without an `assert` per loop, and so a
        # process replaced mid-shutdown cannot make the second loop wait on a different
        # one than the first loop signalled. The telemetry process is stopped the same
        # way as the proxies, so a clean add-on stop also publishes its last will.
        running = [
            (proxy, proxy.process)
            for proxy in (*self._proxies, self._telemetry)
            if proxy is not None and proxy.running and proxy.process is not None
        ]
        if not running:
            return

        for _, process in running:
            process.terminate()

        # One shared deadline rather than one each: SHUTDOWN_GRACE is how long the add-on
        # may take to stop in total, and s6 will not wait per-camera.
        deadline = self._clock() + SHUTDOWN_GRACE
        for proxy, process in running:
            remaining = max(0.0, deadline - self._clock())
            try:
                process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                _LOGGER.warning("%s: did not stop in time; killing it.", proxy.label)
                process.kill()
                # Reap it, or the killed child stays a zombie for as long as this
                # process lives -- which, on a failed shutdown, may be a while.
                try:
                    process.wait(timeout=SHUTDOWN_KILL_GRACE)
                except subprocess.TimeoutExpired:
                    # A killed process cannot refuse; say so rather than
                    # swallowing an unreaped child silently.
                    _LOGGER.warning("%s: even SIGKILL did not reap it in time.", proxy.label)

        _LOGGER.info("All proxies stopped.")

    def _clock(self) -> float:
        """Monotonic seconds, injectable for tests."""
        return self._now()

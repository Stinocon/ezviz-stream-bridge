"""Runs one instrumented proxy per camera and keeps them up.

Each proxy is a long-lived HTTP server, so under normal operation it never exits.
Every exit is therefore treated as a failure and retried with a growing delay --
capped, because the two common causes (the cloud refusing us, or a serial that does
not exist on the account) are not fixed by trying harder, and a tight restart loop
would fill the add-on log and keep waking the camera.
"""

from __future__ import annotations

import contextlib
import logging
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from types import FrameType

from pyezvizapi.client import EzvizClient

from .config import BridgeConfig, CameraConfig
from .media_key import MediaKeyStore
from .token import (
    SESSION_REJECTED_EXIT,
    TokenStore,
    UserActionRequiredError,
    read_token_file,
)

_LOGGER = logging.getLogger(__name__)


def version() -> str:
    """The version of the running package, read from the metadata it was installed with.

    One home for the number -- pyproject, through the built wheel -- and a log that says
    it first thing, because a log that cannot name its build sends a diagnosis down the
    wrong path. A source checkout without the package installed gets `unknown`, which is
    still an answer.
    """
    try:
        return metadata.version("ezviz-stream-bridge")
    except metadata.PackageNotFoundError:  # pragma: no cover - the add-on image installs it
        return "unknown"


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


@dataclass
class _Proxy:
    """State of one camera's proxy process."""

    camera: CameraConfig
    process: subprocess.Popen[bytes] | None = None
    started_at: float = 0.0
    failures: int = 0
    next_attempt_at: float = 0.0
    logged_wait: bool = field(default=False, repr=False)
    # Set when the proxy's exit said the cloud stopped accepting the session: the
    # next start's token check may not lean on a recent one, which would bless the
    # very session the cloud just refused.
    needs_login: bool = field(default=False, repr=False)

    @property
    def running(self) -> bool:
        """True while the proxy process is alive."""
        return self.process is not None and self.process.poll() is None

    @property
    def backoff(self) -> float:
        """Delay before the next start attempt."""
        if self.failures <= 1:
            return FIRST_BACKOFF
        return min(FIRST_BACKOFF * 2 ** (self.failures - 1), MAX_BACKOFF)


# Where the per-camera media keys and the cloud-request guard live, beside the token.
DEFAULT_MEDIA_KEYS = Path("/data/ezviz_media_keys.json")
DEFAULT_MEDIA_KEY_GUARD = Path("/data/ezviz_cloud_key_attempts.json")


class Supervisor:
    """Starts the proxies and supervises them until asked to stop."""

    def __init__(
        self,
        config: BridgeConfig,
        token_store: TokenStore,
        *,
        executable: str = sys.executable,
        monotonic: Callable[[], float] = time.monotonic,
        media_keys: MediaKeyStore | None = None,
    ) -> None:
        self._config = config
        self._tokens = token_store
        # The proxy runs as `python -m ezviz_stream_bridge.proxy`, so the executable is
        # this interpreter. Kept injectable for tests.
        self._executable = executable
        self._now = monotonic  # injected so tests do not have to sleep
        self._proxies = [_Proxy(camera=camera) for camera in config.cameras]
        self._stopping = False
        self._fatal = False
        self._media_keys = media_keys or MediaKeyStore(DEFAULT_MEDIA_KEYS, DEFAULT_MEDIA_KEY_GUARD)

    def run(self) -> int:
        """Supervise until a signal asks for shutdown. Returns a process exit code."""
        self._install_signal_handlers()

        # The version first, because a log that cannot name the build it came from sends
        # a diagnosis down the wrong path: an operator comparing a log against a release
        # ends up guessing, and the guess has been wrong once already. It is read from the
        # installed package's metadata, so the number has one home and this cannot drift.
        _LOGGER.info("ezviz-stream-bridge %s", version())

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
                "  %s -> port %d, path %s",
                proxy.camera.serial,
                proxy.camera.port,
                proxy.camera.path,
            )

        # Said once, at start-up, because it is the mistake that costs the user a
        # battery rather than a stream: every HTTP client opens a new cloud session
        # and wakes the camera, so a continuously-connected consumer never lets it sleep.
        _LOGGER.info(
            "These streams are on-demand. Leave Frigate's detect and record off for "
            "battery cameras: a permanent consumer keeps the camera awake and flattens it."
        )

        while not self._stopping:
            self._reconcile()
            time.sleep(POLL_INTERVAL)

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
        """Bring every camera back to "a proxy is running", one pass."""
        for proxy in self._proxies:
            if proxy.running:
                continue

            exited = proxy.process
            if exited is not None:
                self._note_exit(proxy, exited)

            now = self._clock()
            if now < proxy.next_attempt_at:
                if not proxy.logged_wait:
                    _LOGGER.info(
                        "Camera %s: next attempt in %.0fs.",
                        proxy.camera.serial,
                        proxy.next_attempt_at - now,
                    )
                    proxy.logged_wait = True
                continue

            self._start(proxy)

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
            # Not a crash: the proxy found the session expired and stepped aside, because the
            # login it needs is one only this process can do. The next start goes through
            # `ensure()`, which renews the token or logs in again before the proxy is back --
            # forced, because a check that succeeded moments ago is exactly the one that
            # would bless the session the cloud has just refused.
            # The accounting stays the same as for any other exit, and that is deliberate: a
            # proxy that keeps coming back with this code straight after a fresh login is the
            # one case where hurrying would spend logins, and EZVIZ rate-limits them.
            proxy.needs_login = True
            _LOGGER.warning(
                "Camera %s: the EZVIZ cloud no longer accepts the session (after %.0fs). "
                "Renewing it and restarting the proxy in %.0fs.",
                proxy.camera.serial,
                uptime,
                proxy.backoff,
            )
            return

        _LOGGER.warning(
            "Camera %s: proxy exited with code %s after %.0fs (failure %d). "
            "Retrying in %.0fs.",
            proxy.camera.serial,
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
        client = EzvizClient(token=dict(token), url=self._config.region)
        try:
            self._media_keys.ensure(client, serial, code=self._config.media_key_code or None)
        finally:
            client.close_session()

    def _start(self, proxy: _Proxy) -> None:
        """Refresh the token if needed, then start this camera's proxy."""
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
                "Camera %s: cannot get a working EZVIZ session (%s). Retrying in %.0fs.",
                proxy.camera.serial,
                err,
                proxy.backoff,
            )
            return

        if self._config.decrypt_encrypted_video:
            # The key is fetched before the proxy starts, and its absence is not fatal:
            # the proxy runs without it and refuses an encrypted stream with a message
            # naming the option, exactly as it would with the option off. The fetch is
            # wrapped for the same reason: a camera whose key cannot be had is not a
            # reason to take the add-on down for every camera it serves.
            try:
                self._ensure_media_key(proxy.camera)
            except Exception as err:  # noqa: BLE001 - the reason is logged and survived
                _LOGGER.error(
                    "Camera %s: fetching its media key failed (%s); its stream refuses "
                    "to play encrypted video until a restart fetches one.",
                    proxy.camera.serial,
                    err,
                )

        command = [
            self._executable,
            "-m",
            "ezviz_stream_bridge.proxy",
            "--serial",
            proxy.camera.serial,
            # 0.0.0.0 because the consumer -- go2rtc in another container -- connects
            # from outside this one. Nothing is published to the LAN unless the user
            # maps the port in the add-on's Network tab.
            "--host",
            "0.0.0.0",  # noqa: S104 - cross-container by design, unmapped by default
            "--port",
            str(proxy.camera.port),
            "--token-file",
            str(self._tokens.path),
            "--region",
            self._config.region,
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

        try:
            # stdout/stderr are inherited so the proxy's own messages land in the
            # add-on log, where the user is already looking, instead of being buffered
            # here and reprinted with a second timestamp.
            process = subprocess.Popen(command)  # noqa: S603 - fixed argv, no shell
        except OSError as err:
            proxy.failures += 1
            proxy.logged_wait = False
            proxy.next_attempt_at = self._clock() + proxy.backoff
            _LOGGER.error(
                "Camera %s: could not start the proxy (%s). Retrying in %.0fs.",
                proxy.camera.serial,
                err,
                proxy.backoff,
            )
            return

        proxy.process = process
        proxy.started_at = self._clock()
        proxy.logged_wait = False
        _LOGGER.info(
            "Camera %s: proxy up on port %d (pid %d).",
            proxy.camera.serial,
            proxy.camera.port,
            process.pid,
        )

    def _shutdown(self) -> None:
        """Stop every proxy, escalating to SIGKILL only if one will not go."""
        # Paired up front so the type is known without an `assert` per loop, and so a
        # process replaced mid-shutdown cannot make the second loop wait on a different
        # one than the first loop signalled.
        running = [
            (proxy, proxy.process)
            for proxy in self._proxies
            if proxy.running and proxy.process is not None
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
                _LOGGER.warning(
                    "Camera %s: proxy did not stop in time; killing it.",
                    proxy.camera.serial,
                )
                process.kill()
                # Reap it, or the killed child stays a zombie for as long as this
                # process lives -- which, on a failed shutdown, may be a while.
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=SHUTDOWN_KILL_GRACE)

        _LOGGER.info("All proxies stopped.")

    def _clock(self) -> float:
        """Monotonic seconds, injectable for tests."""
        return self._now()

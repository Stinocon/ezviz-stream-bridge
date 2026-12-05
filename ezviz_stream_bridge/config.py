"""Configuration for the bridge, read from the Home Assistant add-on options.

The add-on writes its options to `/data/options.json`. Parsing them here, in one
typed place, keeps the supervisor free of dictionary lookups and gives the user a
single error message per mistake instead of a `KeyError` traceback several
seconds after start-up.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .log import KNOWN_LEVELS

_LOGGER = logging.getLogger(__name__)

# The add-on declares these ports in `config.yaml`, and Home Assistant only allows
# ports that are declared there. Validating the choice against the same range means
# a typo is reported at start-up, instead of turning into a stream that nothing can
# reach because the port was never mapped.
FIRST_PORT = 8558
LAST_PORT = 8562

DEFAULT_REGION = "apiieu.ezvizlife.com"


class ConfigError(Exception):
    """The add-on options cannot be turned into a usable configuration."""


class CameraConfigError(ConfigError):
    """A configuration problem that is about which cameras are listed.

    Raised as its own type because the start-up hint -- the account's camera list,
    logged to answer "which serial?" -- only helps here. Any other problem, a typo in
    a duration or an unreadable options file, is fixed without the account's help,
    and running a real login for it would spend one of the logins EZVIZ rate-limits,
    and email the owner a verification code on a two-factor account.
    """


@dataclass(frozen=True)
class CameraConfig:
    """One camera to serve, and the port its MPEG-TS stream is served on."""

    serial: str
    port: int
    # The verification code printed on the device (or set in the EZVIZ app), for a
    # camera with Video Encryption on. The camera encrypts with this code padded to
    # 16 bytes, while the cloud's copy of the key can be stale -- so when this is
    # set it is used as the media key and the cloud is never asked for one.
    verification_code: str = ""

    @property
    def path(self) -> str:
        """HTTP path `pyezvizapi stream proxy` serves for this camera."""
        return f"/{self.serial}.ts"


@dataclass(frozen=True)
class BridgeConfig:
    """Everything the supervisor needs for a run."""

    username: str
    password: str
    region: str
    cameras: tuple[CameraConfig, ...]
    log_level: str
    log_ffmpeg_stderr: bool = False
    # Serve a camera with Video Encryption on: its NAL bodies are AES-encrypted with the
    # camera's media key, which the supervisor fetches from the cloud and keeps on /data.
    # None means the option was not set at all; the add-on always writes it.
    decrypt_encrypted_video: bool | None = None
    # The verification code from EZVIZ's email, when the cloud asks for one before
    # releasing a media key. Left empty normally; the log says when it is needed.
    media_key_code: str = ""
    # The verification code from EZVIZ's email, when the account is protected by
    # two-factor authentication and a fresh login is needed. Left empty normally --
    # and cleared after use, so an old code is never tried by a later login.
    mfa_code: str = ""
    # Seconds the bridge reads ahead for the camera's audio before it starts FFmpeg. None means
    # the option was not set at all, and the proxy's own default applies: the add-on always
    # writes it because `config.yaml` declares it, but a hand-written options.json need not.
    audio_window: float | None = None
    # Optional session-duration overrides. None means the proxy's own default applies; each
    # add-on key remains optional so the defaults have one home.
    first_video_timeout: float | None = None
    timeout_cooldown: float | None = None
    max_stream_duration: float | None = None

    @classmethod
    def from_options(cls, options: dict[str, Any]) -> BridgeConfig:
        """Build a configuration from parsed add-on options."""
        username = str(options.get("username") or "").strip()
        password = str(options.get("password") or "")
        if not username or not password:
            raise ConfigError(
                "username and password are required: the EZVIZ cloud is what hands "
                "out the stream tokens, so the bridge cannot start without an account."
            )

        region = str(options.get("region") or "").strip() or DEFAULT_REGION
        if not region.endswith(".ezvizlife.com"):
            # A typo here fails later as a login error nobody can place, which is
            # exactly how a wrong password reads. Not fatal: a custom region that
            # really exists is nobody's business to forbid.
            _LOGGER.warning(
                "region %r does not look like an EZVIZ API host (expected something "
                "like apiieu.ezvizlife.com, apius, apiisgp): a login against it may "
                "fail for a reason that reads as wrong credentials.",
                region,
            )

        raw_cameras = options.get("cameras")
        if not isinstance(raw_cameras, list) or not raw_cameras:
            raise CameraConfigError(
                "at least one camera is required. Add one under `cameras` with its "
                "serial, which is printed on the device label and shown in the EZVIZ app."
            )

        cameras = tuple(cls._camera(entry, index) for index, entry in enumerate(raw_cameras))

        serials = [camera.serial for camera in cameras]
        if len(set(serials)) != len(serials):
            raise CameraConfigError(f"the same serial is listed more than once: {serials}")

        ports = [camera.port for camera in cameras]
        if len(set(ports)) != len(ports):
            raise CameraConfigError(
                f"two cameras are configured on the same port: {ports}. Each camera "
                "needs its own, because each one is served by its own process."
            )

        # Same normalization level_for applies, so the two never disagree about a name.
        log_level = str(options.get("log_level") or "info").strip().lower()
        if log_level not in KNOWN_LEVELS:
            # level_for would fall back to info anyway; saying so is the difference between
            # a configured level that works and one that silently does not.
            _LOGGER.warning("Unknown log_level %r: using 'info'.", log_level)
            log_level = "info"

        return cls(
            username=username,
            password=password,
            region=region,
            cameras=cameras,
            log_level=log_level,
            log_ffmpeg_stderr=cls._as_bool(options.get("log_ffmpeg_stderr")),
            decrypt_encrypted_video=cls._as_optional_bool(
                options.get("decrypt_encrypted_video")
            ),
            media_key_code=str(options.get("media_key_code") or "").strip(),
            mfa_code=str(options.get("mfa_code") or "").strip(),
            audio_window=cls._as_seconds(options.get("audio_window"), "audio_window"),
            first_video_timeout=cls._as_seconds(
                options.get("first_video_timeout"), "first_video_timeout"
            ),
            timeout_cooldown=cls._as_seconds(options.get("timeout_cooldown"), "timeout_cooldown"),
            max_stream_duration=cls._as_seconds(
                options.get("max_stream_duration"), "max_stream_duration"
            ),
        )

    @staticmethod
    def _as_seconds(value: Any, option: str) -> float | None:
        """Read a duration option, which may arrive as a number or as its text form.

        None and the empty string both mean "not set", and the caller's own default then
        applies. A negative value is refused here rather than silently clamped, because the
        only honest reading of a negative window is that the option was misunderstood.
        """
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        try:
            seconds = float(value)
        except (TypeError, ValueError) as err:
            raise ConfigError(f"{option} is not a number of seconds: {value!r}") from err
        if not math.isfinite(seconds) or seconds < 0:
            # `nan` and `inf` parse as floats and then disarm every comparison they are used in,
            # which here would turn a bounded wait into an unbounded one -- silently, and from
            # a value no operator meant to write.
            raise ConfigError(f"{option} is not a finite number of seconds: {value!r}")
        return seconds

    @staticmethod
    def _as_bool(value: Any) -> bool:
        """Read a boolean option that may arrive as a bool or as its text form.

        Home Assistant's JSON gives a real boolean, but the option is also documented
        for hand-written `options.json`, where `"false"` is the mistake that would
        otherwise read as true.
        """
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    @staticmethod
    def _as_optional_bool(value: Any) -> bool | None:
        """Read a boolean option that is genuinely optional, so its default has one home.

        None and the empty string mean "not set": the proxy's own default then applies,
        which is off. Written as its own rule rather than reusing `_as_bool` so a
        hand-written options.json cannot silently turn a missing option into on.
        """
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return BridgeConfig._as_bool(value)

    @staticmethod
    def _camera(entry: Any, index: int) -> CameraConfig:
        """Validate one entry of the `cameras` list."""
        if not isinstance(entry, dict):
            raise CameraConfigError(f"camera #{index + 1} is not a mapping: {entry!r}")

        serial = str(entry.get("serial") or "").strip().upper()
        if not serial:
            raise CameraConfigError(f"camera #{index + 1} has no serial.")

        # Serials are uppercase letters and digits. Rejecting the rest here catches the
        # common mistake of pasting the verification code (or a whole URL) into the
        # field, which would otherwise surface as an opaque cloud error per camera.
        if not serial.isalnum():
            raise CameraConfigError(
                f"{serial!r} does not look like a serial: expected letters and digits "
                "only. The serial is on the device label, not the 6-letter verification code."
            )

        # None is how the Home Assistant UI writes an optional field left empty,
        # and the default-by-position is what an absent port means.
        raw_port = entry.get("port")
        if raw_port is None:
            raw_port = FIRST_PORT + index
        try:
            port = int(raw_port)
        except (TypeError, ValueError) as err:
            raise CameraConfigError(
                f"camera {serial}: port {raw_port!r} is not a number."
            ) from err

        if not FIRST_PORT <= port <= LAST_PORT:
            raise CameraConfigError(
                f"camera {serial}: port {port} is outside {FIRST_PORT}-{LAST_PORT}. "
                "Home Assistant only routes the ports the add-on declares, so a port "
                "outside that range would serve a stream nothing could reach."
            )

        # Left as typed, spaces stripped: the code is case-sensitive key material, so
        # upper-casing it here would silently turn a correct code into a wrong one.
        verification_code = str(entry.get("verification_code") or "").strip()

        return CameraConfig(serial=serial, port=port, verification_code=verification_code)


def load_options(path: Path) -> dict[str, Any]:
    """Read and parse the add-on options file."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as err:
        raise ConfigError(f"options file {path} does not exist.") from err
    except OSError as err:
        raise ConfigError(f"cannot read options file {path}: {err}") from err

    try:
        options = json.loads(text)
    except json.JSONDecodeError as err:
        raise ConfigError(f"options file {path} is not valid JSON: {err}") from err

    if not isinstance(options, dict):
        raise ConfigError(f"options file {path} does not contain an object.")
    return options

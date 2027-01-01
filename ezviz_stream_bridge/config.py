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
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from .log import KNOWN_LEVELS

_LOGGER = logging.getLogger(__name__)

# The add-on declares these ports in `config.yaml`, and Home Assistant only allows
# ports that are declared there. Validating the choice against the same range means
# a typo is reported at start-up, instead of turning into a stream that nothing can
# reach because the port was never mapped.
FIRST_PORT = 8558
LAST_PORT = 8562

# The highest TCP port number. A magic 65535 in a comparison reads as a mystery
# constant; the name says it is the protocol's ceiling, not a choice.
LAST_TCP_PORT = 65535

DEFAULT_REGION = "apiieu.ezvizlife.com"

# Hosts whose traffic never leaves the machine: the cleartext-MQTT warning below
# stays silent for them, because the wire is the host's own loopback.
_LOOPBACK_HOSTS = frozenset({"localhost", "localhost.localdomain", "::1"})

# The telemetry timing defaults, named once and shared by the dataclass, the
# option parser and the telemetry CLI: a bare 300.0 or 60.0 in each of the three
# is three copies that drift apart on the first edit.
# Thirty seconds, not the sixty that was here before: `Motion_Trigger` is only
# true while an alarm is inside its sixty-second window, and a poll at exactly
# the window's length only catches an alarm when the pass's own latency -- the
# request's duration, the tick's quantisation -- happens to be zero. Thirty
# keeps the poll clearly inside the window with the motion's latency unchanged.
TELEMETRY_POLL_INTERVAL_DEFAULT = 30.0
MOTION_OFF_DELAY_DEFAULT = 60.0


class ConfigError(Exception):
    """The add-on options cannot be turned into a usable configuration."""


def valid_discovery_prefix(value: Any) -> str:
    """The MQTT discovery prefix, refused when it cannot ever match a subscription.

    Shared by the configuration and the telemetry's command line, so the two
    doors cannot disagree about what a prefix is. A prefix with a space, a
    wildcard or a stray slash produces discovery topics that are invalid or
    never match Home Assistant's subscription: every entity silently fails to
    appear, which reads as "telemetry broken" rather than "prefix typo'd" --
    so it is a configuration error at load, not a runtime mystery.
    Multi-level prefixes stay legal: Home Assistant's own prefix is
    configurable, and a deeper topic is a legitimate choice.
    """
    prefix = str(value or "").strip() or "homeassistant"
    if (
        any(char in prefix for char in (" ", "#", "+"))
        or prefix.startswith("$")
        or prefix.startswith("/")
        or prefix.endswith("/")
        or any(not char.isprintable() for char in prefix)
    ):
        raise ConfigError(
            f"mqtt_discovery_prefix {prefix!r} is not a legal MQTT topic level: "
            "spaces, wildcards and leading/trailing slashes produce topics "
            "Home Assistant's discovery never matches. Multi-level prefixes "
            "like 'home/assistant' are fine."
        )
    return prefix


def valid_serial(value: Any) -> str:
    """One camera serial, normalized and validated, or a ConfigError.

    Shared by the configuration and every other door a serial enters through -- the
    telemetry's published-serials file and its `--serial` argument -- so the doors
    cannot disagree about what a serial is. Uppercased ASCII letters and digits plus
    the doorbell kit's hyphen, with at least one digit: that keeps the six-letter
    verification code out of the field, and keeps the MQTT topic metacharacters
    (`/`, `+`, `#`, spaces) out of every topic built from a serial.
    """
    serial = str(value or "").strip().upper()
    if not serial:
        raise ConfigError("the serial is empty.")
    # isalnum() alone would accept the non-ASCII look-alikes Python counts as letters.
    if not serial.isascii() or not all(
        character.isalnum() or character == "-" for character in serial
    ):
        raise ConfigError(
            f"{serial!r} does not look like a serial: expected letters and digits "
            "(a doorbell kit's serial keeps its hyphen). The serial is on the "
            "device label, not the 6-letter verification code."
        )
    if not any(character.isdigit() for character in serial):
        raise ConfigError(
            f"{serial!r} does not look like a serial: a serial carries digits, and "
            "the 6-letter verification code does not. The serial is on the device "
            "label, not the verification code."
        )
    return serial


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
    # repr=False: it is the media decryption key, the same class of secret as the
    # account password, and a repr is one debug log line away from a paste-me log.
    verification_code: str = field(default="", repr=False)
    # Serve this camera from its own LAN stream first, when the camera is on the
    # same network as the bridge. The camera's SDK stream opens with a keyframe,
    # which a cloud join of a camera that never repeats its parameter sets in-band
    # can wait for indefinitely; the cloud stream remains the fallback, served when
    # the LAN one cannot be established.
    prefer_lan: bool = False

    @property
    def path(self) -> str:
        """HTTP path `pyezvizapi stream proxy` serves for this camera."""
        return f"/{self.serial}.ts"


def checked_region(options: Mapping[str, Any]) -> str:
    """The region out of the options, behind the custom-region gate (CFG-03).

    Shared by the add-on configuration and the camera-listing hint, so the two
    doors cannot disagree about what a region is. A host outside EZVIZ's own
    domain fails later as a login error that reads exactly like wrong
    credentials, which sends the user chasing the password instead of the
    region -- so a custom host is now an explicit opt-in (allow_custom_region)
    rather than a warning nobody may have read. The suffix check itself stays
    a heuristic: EZVIZ's regions are per-account, and a hard list would refuse
    a real one.
    """
    region = str(options.get("region") or "").strip() or DEFAULT_REGION
    if region.endswith(".ezvizlife.com"):
        return region
    if options.get("allow_custom_region"):
        _LOGGER.warning(
            "region %r is a custom host, accepted because allow_custom_region is "
            "set: a login against it may fail for a reason that reads as wrong "
            "credentials.",
            region,
        )
        return region
    raise ConfigError(
        f"region {region!r} is not an EZVIZ API host (expected something like "
        "apiieu.ezvizlife.com, apius.ezvizlife.com, apiisgp.ezvizlife.com): a typo "
        "here fails later as a login error that reads like wrong credentials. If you "
        "really run against a custom host, set the allow_custom_region option."
    )


@dataclass(frozen=True)
class BridgeConfig:
    """Everything the supervisor needs for a run."""

    _DEFAULTS: ClassVar[dict[str, float]] = {
        "telemetry_poll_interval": TELEMETRY_POLL_INTERVAL_DEFAULT,
        "motion_off_delay": MOTION_OFF_DELAY_DEFAULT,
    }

    # The account password and the broker password are the two credentials this
    # dataclass carries; neither may appear in a repr, and a repr is only ever
    # one debug log line away from the file users are asked to paste.
    username: str
    password: str = field(repr=False)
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
    # repr=False: authentication material, same rule as the password above.
    media_key_code: str = field(default="", repr=False)
    # The verification code from EZVIZ's email, when the account is protected by
    # two-factor authentication and a fresh login is needed. Left empty normally --
    # and cleared after use, so an old code is never tried by a later login.
    mfa_code: str = field(default="", repr=False)
    # Seconds the bridge reads ahead for the camera's audio before it starts FFmpeg. None means
    # the option was not set at all, and the proxy's own default applies: the add-on always
    # writes it because `config.yaml` declares it, but a hand-written options.json need not.
    audio_window: float | None = None
    # MQTT telemetry. An empty mqtt_host leaves the telemetry off entirely -- the
    # add-on then only serves video, exactly as before the feature existed. The
    # broker itself is not this add-on's to run: point it at the Mosquitto add-on
    # (`core-mosquitto`) or any broker the Home Assistant host can reach.
    mqtt_host: str = ""
    mqtt_port: int = 1883
    mqtt_username: str = field(default="", repr=False)
    mqtt_password: str = field(default="", repr=False)
    # TLS toward the broker. Off by default: the documented deployment is the
    # Mosquitto add-on on the same host, where the wire never leaves the machine.
    # Turn it on for any broker reached over the network -- without it the broker
    # credentials and every camera state travel in cleartext.
    mqtt_tls: bool = False
    mqtt_discovery_prefix: str = "homeassistant"
    # Seconds between two status polls of every camera. The poll carries the
    # motion too -- `Motion_Trigger` in the status is only true for the sixty
    # seconds after an alarm, so an interval past sixty means most alarms are
    # missed and the motion entity barely works; thirty trades one more call a
    # minute for the latency the official integration's sensor had. Zero is
    # refused: without a poll there is no availability either, and a dead
    # telemetry would look alive.
    telemetry_poll_interval: float = TELEMETRY_POLL_INTERVAL_DEFAULT
    # Seconds after the last alarm that the motion entity stays on. Sixty matches
    # the official integration's window, which the door automation's timing is
    # written against. Zero is refused: a motion sensor that never reads on is not
    # a configuration, it is a missing one.
    motion_off_delay: float = MOTION_OFF_DELAY_DEFAULT
    # Optional session-duration overrides. None means the proxy's own default applies; each
    # add-on key remains optional so the defaults have one home.
    first_video_timeout: float | None = None
    timeout_cooldown: float | None = None
    max_stream_duration: float | None = None
    # The shared secret the proxy requires on POST /reboot, compared in constant time
    # against the X-Reboot-Token header. Empty means the endpoint refuses every request
    # (403) and says so in the log: the port is unauthenticated by design for the
    # stream, but a reboot is a state-changing action on a physical device, and a
    # browser on the LAN can drive it by simply visiting a web page. repr=False: it
    # is a credential, and it travels to the proxy as an owner-only file, never argv.
    reboot_token: str = field(default="", repr=False)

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

        region = checked_region(options)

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

        mqtt_host = str(options.get("mqtt_host") or "").strip()
        mqtt_username = str(options.get("mqtt_username") or "").strip()
        mqtt_password = str(options.get("mqtt_password") or "")
        mqtt_tls = cls._as_bool(options.get("mqtt_tls"))
        if mqtt_password and not mqtt_username:
            # The telemetry only authenticates when a username is present, so a
            # password alone would be written to disk, never used, and the broker
            # would refuse the connection with a message that points at credentials
            # that look correct. Refuse the combination here instead.
            raise ConfigError(
                "mqtt_password is set but mqtt_username is empty: the broker login "
                "needs both. Set the username too, or clear the password."
            )
        if (
            mqtt_host
            and (mqtt_username or mqtt_password)
            and not mqtt_tls
            and mqtt_host.lower() not in _LOOPBACK_HOSTS
            and not mqtt_host.startswith("127.")
        ):
            _LOGGER.warning(
                "mqtt_host %r is not a loopback address and mqtt_tls is off: the "
                "broker credentials and every camera state will travel in "
                "cleartext. Set mqtt_tls, or use a broker on this host.",
                mqtt_host,
            )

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
            mqtt_host=mqtt_host,
            mqtt_port=cls._as_port(options.get("mqtt_port"), "mqtt_port"),
            mqtt_username=mqtt_username,
            mqtt_password=mqtt_password,
            mqtt_tls=mqtt_tls,
            mqtt_discovery_prefix=cls._discovery_prefix(options.get("mqtt_discovery_prefix")),
            telemetry_poll_interval=cls._as_positive_seconds(
                options.get("telemetry_poll_interval"), "telemetry_poll_interval"
            ),
            motion_off_delay=cls._as_positive_seconds(
                options.get("motion_off_delay"), "motion_off_delay"
            ),
            reboot_token=str(options.get("reboot_token") or "").strip(),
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

    @classmethod
    def _as_positive_seconds(cls, value: Any, option: str) -> float:
        """Read a duration option that must be greater than zero to mean anything.

        Both uses are windows the telemetry is timed against: a poll interval of
        zero would hammer the cloud, and a motion window of zero would turn the
        sensor off in the same breath it turns on. An unset option keeps its
        documented default rather than failing, so an add-on update that adds a
        knob does not break configurations written before it.
        """
        if value is None or (isinstance(value, str) and not value.strip()):
            return cls._DEFAULTS[option]
        try:
            seconds = float(value)
        except (TypeError, ValueError) as err:
            raise ConfigError(f"{option} is not a number of seconds: {value!r}") from err
        if not math.isfinite(seconds) or seconds <= 0:
            raise ConfigError(
                f"{option} must be a number of seconds greater than zero: {value!r}"
            )
        return seconds

    @classmethod
    def _discovery_prefix(cls, value: Any) -> str:
        return valid_discovery_prefix(value)

    @classmethod
    def _as_port(cls, value: Any, option: str) -> int:
        """Read a TCP port, refusing anything outside 1-65535.

        An empty value keeps the default, so only the host needs to be set to turn
        the telemetry on.
        """
        if value is None or (isinstance(value, str) and not value.strip()):
            return 1883
        if isinstance(value, bool):
            # int(True) == 1: a JSON true would silently become port 1.
            raise ConfigError(f"{option} is not a port number: {value!r}")
        try:
            port = int(value)
        except (TypeError, ValueError) as err:
            raise ConfigError(f"{option} is not a port number: {value!r}") from err
        if isinstance(value, float) and not value.is_integer():
            # int(1883.9) == 1883: a truncating float is a typo, not a port.
            raise ConfigError(f"{option} is not a whole port number: {value!r}")
        if isinstance(value, str) and not value.strip().lstrip("+-").isdigit():
            raise ConfigError(f"{option} is not a port number: {value!r}")
        if not 1 <= port <= LAST_TCP_PORT:
            raise ConfigError(f"{option} is outside 1-{LAST_TCP_PORT}: {port}")
        return port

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

        # The one rule for what a serial is lives in valid_serial, shared with every
        # other door a serial enters through (the telemetry's file and CLI). The
        # camera-list hint only runs for camera problems, so the ConfigError is
        # re-typed here with the entry's position attached.
        try:
            serial = valid_serial(entry.get("serial"))
        except ConfigError as err:
            raise CameraConfigError(f"camera #{index + 1}: {err}") from err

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

        # Off unless asked for: the cloud stream is the path every camera has always
        # served, and `_as_bool` reads the add-on UI's null for an untouched optional
        # field as false, not as a mistake.
        prefer_lan = BridgeConfig._as_bool(entry.get("prefer_lan"))

        return CameraConfig(
            serial=serial,
            port=port,
            verification_code=verification_code,
            prefer_lan=prefer_lan,
        )


def load_options(path: Path) -> dict[str, Any]:
    """Read and parse the add-on options file."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as err:
        raise ConfigError(f"options file {path} does not exist.") from err
    except OSError as err:
        raise ConfigError(f"cannot read options file {path}: {err}") from err
    except ValueError as err:
        # Bytes that are not UTF-8 raise UnicodeDecodeError, a ValueError: the
        # file is documented as hand-editable, and a non-UTF-8 editor save is a
        # configuration mistake to be named, not a stack trace.
        raise ConfigError(f"options file {path} is not valid UTF-8: {err}") from err

    try:
        options = json.loads(text)
    except json.JSONDecodeError as err:
        raise ConfigError(f"options file {path} is not valid JSON: {err}") from err

    if not isinstance(options, dict):
        raise ConfigError(f"options file {path} does not contain an object.")
    return options

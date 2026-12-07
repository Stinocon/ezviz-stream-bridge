"""What the telemetry process publishes on MQTT, derived from camera status.

Everything here is pure: a decoded push payload or a `Camera.status()` mapping goes
in, MQTT messages come out. The network wiring lives in `telemetry.py`; keeping the
message shapes here means they are pinned by tests against captured payloads, not
rediscovered by trial and error against a live broker.

The entity set mirrors what the official EZVIZ integration exposes for a camera,
minus the camera entity itself (Frigate and go2rtc own the video) and the PTZ
buttons: motion, battery, the alarm fields, the switches the camera reports, the
sound mode, and the diagnostics. A field the camera does not report is simply not
published -- an absent sensor is honest, an "unknown" one is not.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from pyezvizapi.constants import DeviceSwitchType, SoundMode

BRIDGE_AVAILABILITY_TOPIC = "ezviz/bridge/availability"
DEFAULT_DISCOVERY_PREFIX = "homeassistant"

# Payloads are the words HA's MQTT integration compares against; spelling them out
# keeps the discovery payloads and the state payloads honest about each other.
ON = "ON"
OFF = "OFF"
ONLINE = "online"
OFFLINE = "offline"


@dataclass(frozen=True)
class Published:
    """One MQTT message the telemetry wants on the wire."""

    topic: str
    payload: str
    retain: bool = False


@dataclass(frozen=True)
class _Entity:
    """One discovered entity, before the per-camera topics are filled in.

    `status_key` is the field this entity reads in `Camera.status()`, which does
    not always carry the name the entity publishes under: the cloud calls it
    `upgrade_available` while the entity is `update_available`, `PIR_Status` in
    the API's own casing, `version` for what reads better as the firmware.
    Empty means the two names are the same.
    """

    key: str
    domain: str
    name: str
    extra: Mapping[str, Any] = field(default_factory=dict)
    status_key: str = ""

    @property
    def source(self) -> str:
        """The `Camera.status()` key this entity reads."""
        return self.status_key or self.key


# The fixed entity set, in discovery order. Every entry reads one key out of
# `Camera.status()`; the switches and the sound-mode select are appended at
# runtime because their existence depends on what the camera reports.
_ENTITIES = (
    _Entity("motion", "binary_sensor", "Motion", {"device_class": "motion"}),
    _Entity("encrypted", "binary_sensor", "Encrypted"),
    _Entity("alarm_schedules_enabled", "binary_sensor", "Alarm schedules enabled"),
    _Entity(
        "update_available",
        "binary_sensor",
        "Update available",
        status_key="upgrade_available",
    ),
    _Entity(
        "battery_level",
        "sensor",
        "Battery level",
        {"device_class": "battery", "state_class": "measurement", "unit_of_measurement": "%"},
    ),
    _Entity("pir_status", "sensor", "PIR status", status_key="PIR_Status"),
    _Entity("last_alarm_type_code", "sensor", "Last alarm type code"),
    _Entity("last_alarm_type_name", "sensor", "Last alarm type name"),
    _Entity("last_alarm_time", "sensor", "Last alarm time"),
    # An image, not a sensor: the picture is a signed URL of 300+ characters, and a
    # sensor state stops at Home Assistant's 255-character limit -- the entity sat
    # on "unknown" and logged two warnings per poll. As an image entity the URL is
    # a pointer HA fetches itself, and the payload never becomes a state.
    _Entity("last_alarm_pic", "image", "Last alarm picture"),
    _Entity("local_ip", "sensor", "Local IP"),
    _Entity("wan_ip", "sensor", "WAN IP"),
    _Entity("supported_channels", "sensor", "Supported channels"),
    _Entity("firmware_version", "sensor", "Firmware version", status_key="version"),
)

# The switches worth exposing: the ones the official integration exposes too, and
# that make sense to toggle from Home Assistant. Sleep mode and privacy mode are
# here because a doorbell's chime, light and privacy are exactly what one wants to
# reach without the vendor app.
_SWITCH_BY_KEY = {
    "light": DeviceSwitchType.LIGHT,
    "sound": DeviceSwitchType.SOUND,
    "infrared": DeviceSwitchType.INFRARED_LIGHT,
    "sleep": DeviceSwitchType.SLEEP,
    "privacy": DeviceSwitchType.PRIVACY,
}

# The sound modes a camera can be set to; UNKNOWN (-1) is a reading, not a choice.
_SOUND_MODES = {mode.name: mode.value for mode in SoundMode if mode.value >= 0}


def alert_serial(decoded: Mapping[str, Any], serials: set[str]) -> str | None:
    """The serial this push message is about, if it is one of ours.

    The push connection is account-wide, so every device on the account talks on
    it and a message for some other camera must not wake ours. Any alert code
    counts: the official integration's motion sensor is "an alarm within the last
    60 s", whatever kind, and this keeps the two comparable.
    """
    ext = decoded.get("ext")
    if not isinstance(ext, Mapping):
        return None
    serial = ext.get("device_serial")
    if serial in serials and ext.get("alert_type_code") is not None:
        return str(serial)
    return None


def motion_should_be_off(last_alert_at: float, now: float, off_delay: float) -> bool:
    """True when the last alarm is older than the off delay.

    The boundary is inclusive so a re-arm that lands exactly on the delay counts as
    expired -- matches the official sensor's "within the window" reading, which is
    false the instant the window ends.
    """
    return now - last_alert_at >= off_delay


def availability_message(serial: str, *, online: bool) -> Published:
    """The per-camera availability, retained so a restart does not strand sensors."""
    return Published(f"ezviz/{serial}/availability", ONLINE if online else OFFLINE, retain=True)


def retired_discovery_messages(
    serial: str, discovery_prefix: str = DEFAULT_DISCOVERY_PREFIX
) -> list[Published]:
    """Empty retained payloads that delete discovery configs this bridge no longer owns.

    A discovery config survives on the broker after the version that published it
    is gone: it is retained, and nothing retracts it. Until 0.2.13 the alarm
    picture was discovered as a sensor whose state could not fit in Home
    Assistant -- clearing that config is what retires the broken entity for good.
    Published once per camera at startup; on a broker that never saw the old
    config, an empty retained payload is a no-op.
    """
    return [
        Published(
            f"{discovery_prefix}/sensor/ezviz_{serial}_last_alarm_pic/config",
            "",
            retain=True,
        )
    ]


def switch_command(key: str, payload: str) -> tuple[DeviceSwitchType, bool] | None:
    """Turn an MQTT command into the switch it sets and the state it asks for."""
    switch = _SWITCH_BY_KEY.get(key)
    if switch is None:
        return None
    if payload == ON:
        return switch, True
    if payload == OFF:
        return switch, False
    return None


def sound_mode_command(payload: str) -> int | None:
    """Turn a select command into the sound-mode code the camera API wants."""
    return _SOUND_MODES.get(payload)


def discovery_messages(
    status: Mapping[str, Any], discovery_prefix: str = DEFAULT_DISCOVERY_PREFIX
) -> list[Published]:
    """The retained discovery messages for one camera, one per entity.

    Published on every poll: idempotent on the broker, and a camera whose feature
    set changes (a firmware update that adds a switch) is then discovered without
    a restart or a manual re-arm of anything.
    """
    serial = str(status["serial"])
    device = _device_block(status)
    entities: list[_Entity] = []

    for entity in _ENTITIES:
        # Motion is always discovered: it is timing-driven, not a status field, so
        # there is no "does this camera report it" to ask. A sensor for any other
        # field the camera does not report would sit on "unknown" forever;
        # discovering only what exists keeps the device page truthful.
        if entity.key == "motion" or entity.source in status:
            entities.append(entity)

    for key, switch in _SWITCH_BY_KEY.items():
        if switch.value in (status.get("switches") or {}):
            entities.append(_Entity(key, "switch", key.capitalize()))

    if "alarm_sound_mod" in status:
        entities.append(_Entity("alarm_sound_mod", "select", "Alarm sound mode"))

    messages = []
    for entity in entities:
        config: dict[str, Any] = {
            "name": entity.name,
            "unique_id": f"ezviz_{serial}_{entity.key}",
            # Two availabilities: the bridge's LWT covers a hard kill, the per-camera
            # topic covers the cloud losing just this one camera.
            "availability": [
                {"topic": BRIDGE_AVAILABILITY_TOPIC},
                {"topic": f"ezviz/{serial}/availability"},
            ],
            "device": device,
            **dict(entity.extra),
        }
        if entity.domain == "image":
            # The image does not read the topic as a state: the URL is extracted by
            # `url_template` and fetched. `value` is the raw payload -- the bridge
            # publishes the URL as plain text, not JSON.
            config["url_topic"] = f"ezviz/{serial}/{entity.key}"
            config["url_template"] = "{{ value }}"
        else:
            config["state_topic"] = f"ezviz/{serial}/{entity.key}"
        if entity.domain in {"binary_sensor", "switch"}:
            config["payload_on"] = ON
            config["payload_off"] = OFF
        if entity.domain in {"switch", "select"}:
            config["command_topic"] = f"ezviz/{serial}/{entity.key}/set"
        if entity.domain == "select":
            config["options"] = list(_SOUND_MODES)
        messages.append(
            Published(
                f"{discovery_prefix}/{entity.domain}/ezviz_{serial}_{entity.key}/config",
                json.dumps(config, sort_keys=True),
                retain=True,
            )
        )
    return messages


def state_messages(
    status: Mapping[str, Any], *, motion_active: bool, alarm_pic_new: bool = True
) -> list[Published]:
    """The state messages for one camera, published after a poll or a push.

    Motion is passed separately because it is timing-driven, not a status field:
    a poll that sees the alarm already old would otherwise read "off" while the
    push-driven window is still open. The alarm picture is the same kind of
    timing question: the cloud re-signs its URL on every read, so "the URL
    changed" is always true and never means anything -- the caller decides
    whether the alarm it belongs to is new, and only then is it published.
    """
    serial = str(status["serial"])
    topics: dict[str, str] = {"motion": ON if motion_active else OFF}

    for entity in _ENTITIES:
        if entity.key == "motion" or entity.source not in status:
            continue
        if entity.key == "last_alarm_pic" and not alarm_pic_new:
            continue
        value = status[entity.source]
        if value is None or value == "":
            continue
        topics[entity.key] = _payload(value)
    if "alarm_sound_mod" in status:
        topics["alarm_sound_mod"] = str(status["alarm_sound_mod"])

    switches = status.get("switches") or {}
    for key, switch in _SWITCH_BY_KEY.items():
        if switch.value in switches:
            topics[key] = ON if switches[switch.value] else OFF

    return [Published(f"ezviz/{serial}/{topic}", payload) for topic, payload in topics.items()]


def _payload(value: Any) -> str:
    """One status value as the payload HA expects: ON/OFF for booleans, text else."""
    if value is True:
        return ON
    if value is False:
        return OFF
    return str(value)


def _device_block(status: Mapping[str, Any]) -> dict[str, Any]:
    """The MQTT discovery device block: one device per camera serial, all entities in it."""
    infos = status.get("deviceInfos")
    infos = infos if isinstance(infos, Mapping) else {}
    return {
        "identifiers": ["ezviz_stream_bridge", str(status["serial"])],
        "name": str(infos.get("name") or status.get("name") or status["serial"]),
        "manufacturer": "EZVIZ",
        "model": str(infos.get("deviceType") or ""),
    }

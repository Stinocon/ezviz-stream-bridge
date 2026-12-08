"""Tests for the MQTT telemetry model: push decoding, discovery and state mapping.

Everything here is pure: a decoded push payload and a `Camera.status()` mapping go
in, published MQTT messages come out. The process wiring lives in `telemetry.py`
and is exercised on a real broker, so these tests pin the messages themselves --
the exact thing Home Assistant will consume.
"""

from __future__ import annotations

import json
from typing import Any

from pyezvizapi.constants import DeviceSwitchType

from ezviz_stream_bridge import __version__
from ezviz_stream_bridge.telemetry_model import (
    BRIDGE_AVAILABILITY_TOPIC,
    BRIDGE_PUSH_TOPIC,
    Published,
    alert_serial,
    availability_message,
    discovery_messages,
    motion_should_be_off,
    push_discovery_message,
    push_state_message,
    retired_camera_messages,
    retired_discovery_messages,
    sound_mode_command,
    state_messages,
    switch_command,
)


def _status(**overrides: Any) -> dict[str, Any]:
    """A CP4-shaped `Camera.status()` mapping, with the fields the model reads."""
    status: dict[str, Any] = {
        "serial": "BE9999999",
        "name": "Door viewer",
        "version": "V1.4.6",
        "upgrade_available": False,
        "alarm_schedules_enabled": False,
        "alarm_sound_mod": "SILENT",
        "encrypted": True,
        "local_ip": "192.0.2.34",
        "wan_ip": "203.0.113.7",
        "supported_channels": 1,
        "battery_level": 96,
        "PIR_Status": 0,
        "Motion_Trigger": False,
        "last_alarm_time": "2026-01-02 03:04:05",
        "last_alarm_pic": "https://example.test/pic.jpg",
        "last_alarm_type_code": "10000",
        "last_alarm_type_name": "PIR Alarm",
        # int codes as in `Camera.status()["switches"]`: LIGHT on, SOUND off,
        # and nothing else -- this camera has no infrared or sleep switch.
        "switches": {3: True, 22: False},
        "deviceInfos": {
            "name": "Door viewer",
            "deviceType": "CS-CP4",
            "deviceCategory": "BatteryCamera",
        },
    }
    status.update(overrides)
    return status


def _by_topic(messages: list[Published]) -> dict[str, Published]:
    return {message.topic: message for message in messages}


def _discovered(messages: list[Published], suffix: str) -> dict[str, Any]:
    """The parsed discovery payload of one entity, looked up by its config topic."""
    found = [json.loads(message.payload) for message in messages if message.topic.endswith(suffix)]
    assert len(found) == 1, f"expected exactly one {suffix} discovery message"
    return found[0]


def test_alert_serial_matches_a_configured_camera() -> None:
    decoded = {"ext": {"device_serial": "BE9999999", "alert_type_code": 10000}}

    assert alert_serial(decoded, {"BE9999999"}) == "BE9999999"


def test_alert_serial_ignores_devices_the_bridge_does_not_serve() -> None:
    # The push connection is account-wide: every device on the account talks on it,
    # so a message for some other camera must not light up ours.
    decoded = {"ext": {"device_serial": "OTHER123", "alert_type_code": 10000}}

    assert alert_serial(decoded, {"BE9999999"}) is None


def test_alert_serial_tolerates_missing_or_malformed_fields() -> None:
    assert alert_serial({}, {"BE9999999"}) is None
    assert alert_serial({"ext": None}, {"BE9999999"}) is None
    assert alert_serial({"ext": {"device_serial": "BE9999999"}}, {"BE9999999"}) is None


def test_motion_expires_after_the_off_delay() -> None:
    assert motion_should_be_off(last_alert_at=100.0, now=100.0 + 59.0, off_delay=60.0) is False
    assert motion_should_be_off(last_alert_at=100.0, now=100.0 + 60.0, off_delay=60.0) is True


def test_discovery_motion_is_a_retained_binary_sensor_with_two_availabilities() -> None:
    messages = discovery_messages(_status())

    motion = _discovered(messages, "binary_sensor/ezviz_BE9999999_motion/config")
    assert motion["name"] == "Motion"
    assert motion["unique_id"] == "ezviz_BE9999999_motion"
    assert motion["state_topic"] == "ezviz/BE9999999/motion"
    assert motion["device_class"] == "motion"
    assert motion["payload_on"] == "ON"
    assert motion["payload_off"] == "OFF"
    # Two availabilities: the bridge's LWT (covers a hard kill) and the per-camera
    # poll result (covers the cloud losing just this camera).
    assert [a["topic"] for a in motion["availability"]] == [
        "ezviz/bridge/availability",
        "ezviz/BE9999999/availability",
    ]
    assert _by_topic(messages)["homeassistant/binary_sensor/ezviz_BE9999999_motion/config"].retain


def test_discovery_groups_all_entities_under_one_device() -> None:
    messages = discovery_messages(_status())

    for payload in (json.loads(m.payload) for m in messages if m.retain):
        assert payload["device"]["identifiers"] == ["BE9999999"]
        assert payload["device"]["name"] == "Door viewer"
        assert payload["device"]["manufacturer"] == "EZVIZ"
        assert payload["device"]["model"] == "CS-CP4"


def test_discovery_gives_each_camera_a_device_of_its_own() -> None:
    """No identifier may be shared between cameras: HA merges on ANY match.

    A bridge-wide identifier carried by every camera folded the whole account
    into one device -- its name, model and entity list whichever camera the
    registry happened to process first. One identifier, the serial, and each
    camera stays a device of its own.
    """
    other = _status(serial="BF8888888")
    other["deviceInfos"] = {"name": "Garden", "deviceType": "CS-C8c"}

    this_ids = {
        identifier
        for m in discovery_messages(_status())
        if m.retain
        for identifier in json.loads(m.payload)["device"]["identifiers"]
    }
    other_ids = {
        identifier
        for m in discovery_messages(other)
        if m.retain
        for identifier in json.loads(m.payload)["device"]["identifiers"]
    }

    assert this_ids == {"BE9999999"}
    assert other_ids == {"BF8888888"}


def test_discovery_battery_is_a_battery_sensor() -> None:
    messages = discovery_messages(_status())

    battery = _discovered(messages, "sensor/ezviz_BE9999999_battery_level/config")
    assert battery["device_class"] == "battery"
    assert battery["state_class"] == "measurement"
    assert battery["unit_of_measurement"] == "%"
    assert battery["state_topic"] == "ezviz/BE9999999/battery_level"


def test_discovery_publishes_switches_the_camera_actually_has() -> None:
    messages = discovery_messages(_status())

    light = _discovered(messages, "switch/ezviz_BE9999999_light/config")
    assert light["command_topic"] == "ezviz/BE9999999/light/set"
    assert light["state_topic"] == "ezviz/BE9999999/light"
    sound = _discovered(messages, "switch/ezviz_BE9999999_sound/config")
    assert sound["command_topic"] == "ezviz/BE9999999/sound/set"
    # This camera reports no infrared, sleep or privacy switch, so none may appear.
    assert not [m for m in messages if "/ezviz_BE9999999_infrared" in m.topic]
    assert not [m for m in messages if "/ezviz_BE9999999_sleep" in m.topic]
    assert not [m for m in messages if "/ezviz_BE9999999_privacy" in m.topic]


def test_discovery_sound_mode_is_a_select() -> None:
    messages = discovery_messages(_status())

    select = _discovered(messages, "select/ezviz_BE9999999_alarm_sound_mod/config")
    # Only the three the cloud's alarm_sound endpoint accepts: offering the
    # inventory's CUSTOM or PLAN would be offering commands it always refuses.
    assert select["options"] == ["SILENT", "SOFT", "INTENSE"]
    assert select["command_topic"] == "ezviz/BE9999999/alarm_sound_mod/set"
    assert select["state_topic"] == "ezviz/BE9999999/alarm_sound_mod"


def test_discovery_honours_a_custom_prefix() -> None:
    messages = discovery_messages(_status(), discovery_prefix="hassistant")

    assert any(
        m.topic == "hassistant/binary_sensor/ezviz_BE9999999_motion/config" for m in messages
    )


def test_state_messages_map_the_status_fields() -> None:
    messages = state_messages(_status(), motion_active=True)

    by_topic = {m.topic: m.payload for m in messages}
    assert by_topic["ezviz/BE9999999/battery_level"] == "96"
    assert by_topic["ezviz/BE9999999/motion"] == "ON"
    assert by_topic["ezviz/BE9999999/local_ip"] == "192.0.2.34"
    assert by_topic["ezviz/BE9999999/last_alarm_type_name"] == "PIR Alarm"
    assert by_topic["ezviz/BE9999999/last_alarm_time"] == "2026-01-02 03:04:05"
    assert by_topic["ezviz/BE9999999/light"] == "ON"
    assert by_topic["ezviz/BE9999999/sound"] == "OFF"
    assert by_topic["ezviz/BE9999999/alarm_sound_mod"] == "SILENT"
    assert by_topic["ezviz/BE9999999/firmware_version"] == "V1.4.6"


def test_state_motion_is_off_when_not_active() -> None:
    messages = state_messages(_status(), motion_active=False)

    assert {m.topic: m.payload for m in messages}["ezviz/BE9999999/motion"] == "OFF"


def test_state_messages_skip_fields_the_camera_did_not_report() -> None:
    # A mains camera has no battery: the field is absent, and an MQTT sensor that
    # publishes nothing for it is honest, unlike one publishing "unknown".
    status = _status()
    del status["battery_level"]

    messages = state_messages(status, motion_active=False)

    assert not [m for m in messages if m.topic.endswith("battery_level")]


def test_switch_command_parses_the_payload() -> None:
    assert switch_command("light", "ON") == (DeviceSwitchType.LIGHT, True)
    assert switch_command("sound", "OFF") == (DeviceSwitchType.SOUND, False)
    assert switch_command("whatever", "ON") is None
    assert switch_command("light", "banana") is None


def test_sound_mode_command_maps_the_name_to_its_code() -> None:
    assert sound_mode_command("SILENT") == 2
    assert sound_mode_command("SOFT") == 0
    assert sound_mode_command("INTENSE") == 1
    assert sound_mode_command("NOPE") is None


def test_availability_message_is_retained() -> None:
    message = availability_message("BE9999999", online=False)

    assert message.topic == "ezviz/BE9999999/availability"
    assert message.payload == "offline"
    assert message.retain


def test_entities_whose_status_key_differs_from_their_name_are_discovered() -> None:
    """`Camera.status()` names do not match the entity names one to one: the cloud
    says `upgrade_available`, `PIR_Status` and `version`. A fixture that invented
    its own key names passed every other test and skipped these three entities --
    the Docker smoke test caught it, and this pins it."""
    messages = discovery_messages(_status())

    _discovered(messages, "binary_sensor/ezviz_BE9999999_update_available/config")
    _discovered(messages, "sensor/ezviz_BE9999999_pir_status/config")
    _discovered(messages, "sensor/ezviz_BE9999999_firmware_version/config")


def test_states_publish_renamed_entities_under_their_entity_names() -> None:
    by_topic = {m.topic: m.payload for m in state_messages(_status(), motion_active=False)}

    assert by_topic["ezviz/BE9999999/update_available"] == "OFF"
    assert by_topic["ezviz/BE9999999/pir_status"] == "0"
    assert by_topic["ezviz/BE9999999/firmware_version"] == "V1.4.6"


def test_the_alarm_picture_is_never_published_or_discovered() -> None:
    """`Camera.status()` carries a last-alarm picture URL, and the bridge is honest
    about what it can do with it: nothing. The cloud hands it out Hik-encrypted
    (`hikencodepicture`, a key only the device's verification code opens) with a
    content type no Home Assistant entity accepts, so neither a sensor (state
    over the 255-character limit) nor an image (unrenderable bytes) can show it.
    An absent entity beats a permanently broken one; the alarm's type, name and
    time remain."""
    status = _status()

    messages = state_messages(status, motion_active=False)

    assert not [m for m in messages if m.topic.endswith("last_alarm_pic")]
    assert not [
        m
        for m in discovery_messages(status)
        if "last_alarm_pic" in m.topic
    ]


def test_retired_alarm_picture_discovery_is_cleared_with_empty_retained_messages() -> None:
    # The broker keeps a retained discovery config after the version that
    # published it is gone, and a config nobody owns anymore keeps a broken
    # entity alive in Home Assistant. Two generations have to be cleared: the
    # sensor every version up to 0.2.13 discovered, and the image 0.2.14 did.
    messages = retired_discovery_messages("BE9999999")

    assert [(m.topic, m.payload, m.retain) for m in messages] == [
        (
            "homeassistant/sensor/ezviz_BE9999999_last_alarm_pic/config",
            "",
            True,
        ),
        (
            "homeassistant/image/ezviz_BE9999999_last_alarm_pic/config",
            "",
            True,
        ),
    ]


def test_push_discovery_is_a_diagnostic_sensor_on_the_bridge_device() -> None:
    """The push connection is account-wide, so its health belongs to no camera:
    one sensor on the bridge's own device, availability on the bridge's LWT
    alone -- when the telemetry dies the sensor reads unavailable, whatever
    its retained state says. The entity id is NAMED, not left for HA to
    compose from the device and entity names: docs and automations promise
    `sensor.ezviz_bridge_push`, and the identifiers are the bridge's own --
    HA matches a device by any identifier, and the cameras already carry
    `ezviz_stream_bridge` among theirs."""
    message = push_discovery_message()

    assert message.retain is True
    assert message.topic == "homeassistant/sensor/ezviz_bridge_push/config"
    config = json.loads(message.payload)
    assert config["unique_id"] == "ezviz_bridge_push"
    assert config["state_topic"] == BRIDGE_PUSH_TOPIC
    assert config["availability"] == [{"topic": BRIDGE_AVAILABILITY_TOPIC}]
    assert config["entity_category"] == "diagnostic"
    assert config["default_entity_id"] == "sensor.ezviz_bridge_push"
    assert config["device"]["identifiers"] == ["ezviz_bridge"]
    assert config["device"]["name"] == "EZVIZ Stream Bridge"
    assert config["device"]["manufacturer"] == "Stinocon"
    assert config["device"]["sw_version"] == __version__


def test_push_discovery_honours_a_custom_prefix() -> None:
    message = push_discovery_message("custom")

    assert message.topic == "custom/sensor/ezviz_bridge_push/config"


def test_push_state_is_retained_and_verbatim() -> None:
    """Retained so a Home Assistant restart still reads it; verbatim so an
    automation can trigger on the exact word."""
    message = push_state_message("connected")

    assert message.topic == BRIDGE_PUSH_TOPIC
    assert message.payload == "connected"
    assert message.retain is True


def test_a_sound_mode_reading_the_select_cannot_show_is_not_published() -> None:
    """Regression: an out-of-options state made Home Assistant warn every poll.

    The library's UNKNOWN (-1) is a reading, not a choice, and an inventory mode
    the cloud's whitelist refuses is a state the select cannot represent. An
    absent state says "unknown" honestly; a wrong one makes noise.
    """
    status = _status()
    status["alarm_sound_mod"] = -1
    messages = state_messages(status, motion_active=False)

    assert not [m for m in messages if "alarm_sound_mod" in m.topic]


def test_retired_camera_messages_cover_every_entity_and_availability() -> None:
    """The retirement for a removed camera reaches everything ever discovered for it.

    A camera deleted from the options leaves retained discovery configs and a
    retained `online` availability on the broker. The retirement has to cover
    the whole fixed entity set, the switches, the sound mode and both
    generations of the alarm picture -- a superset, because an empty retained
    payload on a topic nobody owns is a no-op.
    """
    messages = retired_camera_messages("GONE12345")
    topics = {message.topic for message in messages}

    assert topics >= {
        "homeassistant/binary_sensor/ezviz_GONE12345_motion/config",
        "homeassistant/binary_sensor/ezviz_GONE12345_encrypted/config",
        "homeassistant/sensor/ezviz_GONE12345_battery_level/config",
        "homeassistant/sensor/ezviz_GONE12345_firmware_version/config",
        "homeassistant/switch/ezviz_GONE12345_light/config",
        "homeassistant/switch/ezviz_GONE12345_privacy/config",
        "homeassistant/select/ezviz_GONE12345_alarm_sound_mod/config",
        "homeassistant/sensor/ezviz_GONE12345_last_alarm_pic/config",
        "homeassistant/image/ezviz_GONE12345_last_alarm_pic/config",
    }
    configs = [message for message in messages if message.topic != "ezviz/GONE12345/availability"]
    assert all(message.payload == "" and message.retain for message in configs)


def test_retired_camera_messages_mark_the_camera_offline() -> None:
    messages = retired_camera_messages("GONE12345")
    availability = [m for m in messages if m.topic == "ezviz/GONE12345/availability"]

    assert availability and availability[0].payload == "offline" and availability[0].retain

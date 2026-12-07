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

from ezviz_stream_bridge.telemetry_model import (
    Published,
    alert_serial,
    availability_message,
    discovery_messages,
    motion_should_be_off,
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
        assert payload["device"]["identifiers"] == ["ezviz_stream_bridge", "BE9999999"]
        assert payload["device"]["name"] == "Door viewer"
        assert payload["device"]["manufacturer"] == "EZVIZ"
        assert payload["device"]["model"] == "CS-CP4"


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
    assert select["options"] == ["SILENT", "SOFT", "INTENSE", "CUSTOM", "PLAN"]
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


def test_discovery_last_alarm_pic_is_an_image_entity_pointing_at_the_url() -> None:
    """The alarm picture URL is 300+ signed characters: as a sensor state it exceeds
    HA's 255-character limit and the entity sits on "unknown" forever, logging two
    warnings per poll. As an image entity the URL is a pointer HA fetches itself,
    and the payload never becomes a state."""
    messages = discovery_messages(_status())

    pic = _discovered(messages, "image/ezviz_BE9999999_last_alarm_pic/config")
    assert pic["name"] == "Last alarm picture"
    assert pic["unique_id"] == "ezviz_BE9999999_last_alarm_pic"
    assert pic["url_topic"] == "ezviz/BE9999999/last_alarm_pic"
    assert pic["url_template"] == "{{ value }}"
    assert [a["topic"] for a in pic["availability"]] == [
        "ezviz/bridge/availability",
        "ezviz/BE9999999/availability",
    ]
    assert "state_topic" not in pic
    assert _by_topic(messages)["homeassistant/image/ezviz_BE9999999_last_alarm_pic/config"].retain
    # The sensor this replaces must not be discovered alongside the image.
    assert not [
        m for m in messages if m.topic.endswith("sensor/ezviz_BE9999999_last_alarm_pic/config")
    ]


def test_state_publishes_the_alarm_picture_url_when_the_alarm_is_new() -> None:
    by_topic = {
        m.topic: m.payload
        for m in state_messages(_status(), motion_active=False, alarm_pic_new=True)
    }

    assert by_topic["ezviz/BE9999999/last_alarm_pic"] == "https://example.test/pic.jpg"


def test_state_skips_the_alarm_picture_when_the_alarm_is_unchanged() -> None:
    # The cloud re-signs the URL on every read -- the picture is the same, the URL
    # never is. Republishing it per poll would have the image entity re-download
    # the same picture every thirty seconds.
    messages = state_messages(_status(), motion_active=False, alarm_pic_new=False)

    assert not [m for m in messages if m.topic.endswith("last_alarm_pic")]


def test_retired_sensor_discovery_is_cleared_with_an_empty_retained_message() -> None:
    messages = retired_discovery_messages("BE9999999")

    assert len(messages) == 1
    assert messages[0].topic == "homeassistant/sensor/ezviz_BE9999999_last_alarm_pic/config"
    assert messages[0].payload == ""
    assert messages[0].retain

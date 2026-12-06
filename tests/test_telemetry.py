"""Tests for the telemetry process's core loop, with the network faked out.

The `Telemetry` class is the whole decision-making: what a push means, when motion
expires, what a poll publishes, what a command does. Everything around it -- paho,
the EZVIZ cloud client, the CLI -- is wiring, and the wiring is what the Docker
smoke test exercises against a real broker.
"""

from __future__ import annotations

from typing import Any

import pytest
from pyezvizapi.constants import DeviceSwitchType
from pyezvizapi.exceptions import EzvizAuthTokenExpired

from ezviz_stream_bridge.telemetry import (
    PUSH_DOWN_EXIT_AFTER,
    Telemetry,
    _push_connected,
    _push_health,
    parse_command_topic,
)
from ezviz_stream_bridge.telemetry_model import Published


class FakeCameraClient:
    """The thin protocol `Telemetry` needs from the cloud side."""

    def __init__(self, statuses: dict[str, dict[str, Any] | None]) -> None:
        self.statuses = statuses
        self.switch_calls: list[tuple[str, DeviceSwitchType, bool]] = []
        self.sound_calls: list[tuple[str, int]] = []
        self.status_all_calls = 0

    def status(self, serial: str) -> dict[str, Any] | None:
        return self.statuses.get(serial)

    def status_all(self, serials: set[str]) -> dict[str, dict[str, Any] | None]:
        """One account fetch for every camera, as the real adapter does."""
        self.status_all_calls += 1
        return {serial: self.statuses.get(serial) for serial in serials}

    def set_switch(self, serial: str, switch: DeviceSwitchType, enable: bool) -> bool:
        self.switch_calls.append((serial, switch, enable))
        return True

    def set_sound_mode(self, serial: str, code: int) -> bool:
        self.sound_calls.append((serial, code))
        return True


class Recorder:
    """Collects what the telemetry would put on the wire."""

    def __init__(self) -> None:
        self.messages: list[Published] = []

    def __call__(self, messages: list[Published]) -> None:
        self.messages.extend(messages)

    def topics(self) -> dict[str, str]:
        return {message.topic: message.payload for message in self.messages}


class Clock:
    """A clock the tests advance by hand: no test sleeps for a real interval."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _status() -> dict[str, Any]:
    return {
        "serial": "BE9999999",
        "name": "Door viewer",
        "battery_level": 96,
        "switches": {3: True, 22: False},
        "deviceInfos": {"name": "Door viewer", "deviceType": "CS-CP4"},
    }


def _telemetry(
    *,
    statuses: dict[str, dict[str, Any] | None] | None = None,
    serials: set[str] | None = None,
    poll_interval: float = 300.0,
    motion_off_delay: float = 60.0,
) -> tuple[Telemetry, Recorder, FakeCameraClient, Clock]:
    clock = Clock()
    client = FakeCameraClient(statuses or {"BE9999999": _status()})
    recorder = Recorder()
    telemetry = Telemetry(
        client=client,  # type: ignore[arg-type]
        publish=recorder,
        serials=serials or {"BE9999999"},
        poll_interval=poll_interval,
        motion_off_delay=motion_off_delay,
        now=lambda: clock.now,
    )
    return telemetry, recorder, client, clock


def _push(serial: str = "BE9999999", code: int = 10000) -> dict[str, Any]:
    return {"ext": {"device_serial": serial, "alert_type_code": code}}


def test_command_topics_are_parsed_and_foreign_ones_rejected() -> None:
    assert parse_command_topic("ezviz/BE9999999/light/set") == ("BE9999999", "light")
    assert parse_command_topic("ezviz/BE9999999/alarm_sound_mod/set") == (
        "BE9999999",
        "alarm_sound_mod",
    )
    assert parse_command_topic("ezviz/BE9999999/motion") is None
    assert parse_command_topic("some/other/topic") is None


def test_start_polls_and_publishes_discovery_states_and_availability() -> None:
    telemetry, recorder, _, _ = _telemetry()

    telemetry.start()

    topics = recorder.topics()
    assert topics["ezviz/BE9999999/availability"] == "online"
    assert topics["ezviz/BE9999999/battery_level"] == "96"
    assert topics["ezviz/BE9999999/light"] == "ON"
    assert topics["ezviz/BE9999999/motion"] == "OFF"
    assert any(
        message.retain and message.topic.endswith("switch/ezviz_BE9999999_light/config")
        for message in recorder.messages
    )


def test_a_push_lights_motion_immediately() -> None:
    telemetry, recorder, _, _ = _telemetry()
    telemetry.start()
    recorder.messages.clear()

    telemetry.on_push(_push())

    assert recorder.topics()["ezviz/BE9999999/motion"] == "ON"


def test_a_push_for_another_camera_is_ignored() -> None:
    telemetry, recorder, _, _ = _telemetry()
    telemetry.start()
    recorder.messages.clear()

    telemetry.on_push(_push(serial="OTHER123"))

    assert recorder.messages == []


def test_motion_stays_on_until_the_delay_then_goes_off() -> None:
    telemetry, recorder, _, clock = _telemetry(motion_off_delay=60.0)
    telemetry.start()
    telemetry.on_push(_push())
    recorder.messages.clear()

    clock.advance(30)
    telemetry.tick()
    assert recorder.topics().get("ezviz/BE9999999/motion") != "OFF"

    recorder.messages.clear()
    clock.advance(29)
    telemetry.tick()
    assert recorder.topics().get("ezviz/BE9999999/motion") != "OFF"

    recorder.messages.clear()
    clock.advance(1)
    telemetry.tick()
    assert recorder.topics()["ezviz/BE9999999/motion"] == "OFF"


def test_a_push_during_the_window_rearms_it() -> None:
    telemetry, recorder, _, clock = _telemetry(motion_off_delay=60.0)
    telemetry.start()
    telemetry.on_push(_push())
    clock.advance(50)
    telemetry.tick()
    recorder.messages.clear()

    telemetry.on_push(_push())
    clock.advance(50)
    recorder.messages.clear()
    telemetry.tick()

    assert recorder.topics().get("ezviz/BE9999999/motion") != "OFF"


def test_a_poll_failure_publishes_offline_without_stale_state() -> None:
    telemetry, recorder, _, _ = _telemetry(
        statuses={"BE9999999": None},
        serials={"BE9999999", "OTHERCAM"},
    )
    telemetry.start()

    topics = recorder.topics()
    assert topics["ezviz/BE9999999/availability"] == "offline"
    assert topics["ezviz/OTHERCAM/availability"] == "offline"
    # A camera that cannot be read gets no stale state published.
    assert "ezviz/BE9999999/battery_level" not in topics


def test_a_switch_command_is_applied_on_the_next_tick() -> None:
    """The command arrives on the broker's network thread; the cloud roundtrip it
    triggers takes seconds and must not run there, or one slow command stalls the
    broker connection."""
    telemetry, recorder, client, _ = _telemetry()
    telemetry.start()
    recorder.messages.clear()

    telemetry.on_message("ezviz/BE9999999/sound/set", "ON")
    assert client.switch_calls == []

    telemetry.tick()
    assert client.switch_calls == [("BE9999999", DeviceSwitchType.SOUND, True)]
    # The repoll publishes the state the camera reports, not the one asked for.
    assert recorder.topics()["ezviz/BE9999999/sound"] == "OFF"


def test_a_sound_mode_command_is_applied_on_the_next_tick() -> None:
    telemetry, recorder, client, _ = _telemetry()
    telemetry.start()
    recorder.messages.clear()

    telemetry.on_message("ezviz/BE9999999/alarm_sound_mod/set", "INTENSE")
    assert client.sound_calls == []

    telemetry.tick()
    assert client.sound_calls == [("BE9999999", 1)]


def test_an_unusable_command_is_ignored_without_raising() -> None:
    telemetry, recorder, client, _ = _telemetry()
    telemetry.start()
    recorder.messages.clear()

    telemetry.on_message("ezviz/BE9999999/light/set", "banana")
    telemetry.on_message("ezviz/BE9999999/unknown_thing/set", "ON")
    telemetry.tick()

    assert client.switch_calls == []
    assert client.sound_calls == []


def test_a_command_for_another_camera_is_ignored() -> None:
    telemetry, _, client, _ = _telemetry()
    telemetry.start()

    telemetry.on_message("ezviz/OTHER123/light/set", "ON")
    telemetry.tick()

    assert client.switch_calls == []


def test_a_poll_pass_reads_the_account_once_regardless_of_cameras() -> None:
    """`get_device_infos` covers every camera in one request; polling per camera
    would spend one full account fetch each and hammer the cloud."""
    telemetry, _, client, _ = _telemetry(serials={"BE9999999", "OTHERCAM"})
    telemetry.start()

    assert client.status_all_calls == 1


def test_a_session_rejected_poll_bubbles_up_for_the_process_to_exit() -> None:
    """A poll that the cloud refuses with an expired session must not be swallowed
    like an ordinary camera failure: the process exits with the session-rejected
    code, and the supervisor renews the token. Swallowing it here would publish
    every camera offline forever."""
    failing = FakeCameraClient({"BE9999999": None})

    def reject(serial: str) -> dict[str, Any] | None:
        raise EzvizAuthTokenExpired("session expired")

    def reject_all(serials: set[str]) -> dict[str, dict[str, Any] | None]:
        raise EzvizAuthTokenExpired("session expired")

    failing.status = reject  # type: ignore[method-assign]
    failing.status_all = reject_all  # type: ignore[method-assign]
    clock = Clock()
    telemetry = Telemetry(
        client=failing,  # type: ignore[arg-type]
        publish=lambda messages: None,
        serials={"BE9999999"},
        poll_interval=300.0,
        motion_off_delay=60.0,
        now=lambda: clock.now,
    )

    with pytest.raises(EzvizAuthTokenExpired):
        telemetry.start()


def test_a_push_does_not_retrigger_a_cloud_pass_every_second() -> None:
    """An alarm burst arrives as many pushes seconds apart; repolling the whole
    account per push would hammer the cloud once per second. The repoll is
    debounced: the first push asks for one, the rest only keep the window open."""
    telemetry, recorder, client, clock = _telemetry()
    telemetry.start()
    assert client.status_all_calls == 1

    telemetry.on_push(_push())
    telemetry.tick()
    assert client.status_all_calls == 2

    clock.advance(1)
    telemetry.on_push(_push())
    clock.advance(1)
    telemetry.tick()
    assert client.status_all_calls == 2


def test_the_poll_returns_on_its_interval() -> None:
    telemetry, recorder, _, clock = _telemetry(poll_interval=300.0)
    telemetry.start()
    recorder.messages.clear()

    clock.advance(299)
    telemetry.tick()
    assert recorder.messages == []

    recorder.messages.clear()
    clock.advance(1)
    telemetry.tick()
    assert any(
        message.topic == "ezviz/BE9999999/battery_level" for message in recorder.messages
    )


def test_push_health_check_reads_the_underlying_paho_client() -> None:
    """pyezvizapi's MQTTClient has no `is_connected` of its own: the live connection
    is its `mqtt_client` attribute, which is None until `connect()` builds it. The
    health check must read through both, or the loop's first pass crashes."""
    class _Live:
        mqtt_client = type("Paho", (), {"is_connected": staticmethod(lambda: True)})

    class _Dead:
        mqtt_client = type("Paho", (), {"is_connected": staticmethod(lambda: False)})

    class _NotBuilt:
        mqtt_client = None

    assert _push_connected(_Live()) is True
    assert _push_connected(_Dead()) is False
    assert _push_connected(_NotBuilt()) is False
    assert _push_connected(object()) is False


def test_push_health_tolerates_the_servers_60s_cut() -> None:
    """The EZVIZ push server closes the connection about every keepalive (60 s) and
    paho reconnects on its own; the official integration ran on that rhythm for
    years. A health check that exits on the first `is_connected() == False`
    restarts the process every minute and, worse, every exit unregisters the
    push on the way out. The decision is therefore: a drop starts a clock, and
    only a drop that STAYS down past the grace window is a death."""
    # Healthy: no clock, no exit.
    assert _push_health(connected=True, down_since=None, now=1000.0) == (None, False)
    assert _push_health(connected=True, down_since=900.0, now=1000.0) == (None, False)

    # First sight of a drop: the clock starts, but no exit -- the reconnect is
    # usually a second away.
    assert _push_health(connected=False, down_since=None, now=1000.0) == (1000.0, False)

    # Still down inside the window: the clock keeps running, no exit.
    down_since, exit_now = _push_health(connected=False, down_since=1000.0, now=1000.0 + 119.0)
    assert down_since == 1000.0
    assert exit_now is False

    # Down past the window: exit, so the supervisor restarts a process whose
    # registration or socket is genuinely gone (the library's own stop() on a
    # malformed payload never reconnects).
    _, exit_now = _push_health(
        connected=False, down_since=1000.0, now=1000.0 + PUSH_DOWN_EXIT_AFTER
    )
    assert exit_now is True

    # A reconnect inside the window resets the clock.
    assert _push_health(connected=True, down_since=1000.0, now=1000.0 + 30.0) == (None, False)

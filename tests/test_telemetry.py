"""Tests for the telemetry process's core loop, with the network faked out.

The `Telemetry` class is the whole decision-making: what a push means, when motion
expires, what a poll publishes, what a command does. Everything around it -- paho,
the EZVIZ cloud client, the CLI -- is wiring, and the wiring is what the Docker
smoke test exercises against a real broker.
"""

from __future__ import annotations

import signal
from typing import Any

import pytest
from pyezvizapi.constants import DeviceSwitchType
from pyezvizapi.exceptions import EzvizAuthTokenExpired

import ezviz_stream_bridge.telemetry as telemetry_module
from ezviz_stream_bridge.telemetry import (
    PUSH_DOWN_EXIT_AFTER,
    PUSH_REREGISTER_SETTLE,
    Telemetry,
    _push_connected,
    _push_health,
    _push_recovery,
    _reregister_push,
    parse_command_topic,
)
from ezviz_stream_bridge.telemetry_model import (
    BRIDGE_AVAILABILITY_TOPIC,
    OFF,
    OFFLINE,
    ON,
    Published,
)
from ezviz_stream_bridge.token import SESSION_REJECTED_EXIT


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
        "Motion_Trigger": False,
        "Seconds_Last_Trigger": 0.0,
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


def test_start_clears_the_retired_sensor_discovery() -> None:
    # 0.2.14 replaces the last-alarm-picture sensor with an image entity. The old
    # discovery config is retained on the broker, and a retained config that
    # nothing owns anymore keeps a broken sensor alive in Home Assistant.
    telemetry, recorder, _, _ = _telemetry()

    telemetry.start()

    retired = [
        message
        for message in recorder.messages
        if message.topic == "homeassistant/sensor/ezviz_BE9999999_last_alarm_pic/config"
    ]
    assert len(retired) == 1
    assert retired[0].payload == ""
    assert retired[0].retain


def test_the_alarm_picture_is_published_only_when_the_alarm_changes() -> None:
    """The cloud re-signs the alarm picture URL on every read, so the URL is never
    twice the same even when the picture is. Publishing it per poll would have the
    image entity re-download the same picture every interval; the alarm time is
    the identity of the picture, so that is what decides a new publication."""
    status = _status()
    status["last_alarm_time"] = "2026-01-02 03:04:05"
    status["last_alarm_pic"] = "https://example.test/signed-1.jpg"
    telemetry, recorder, client, clock = _telemetry(statuses={"BE9999999": status})

    telemetry.start()
    first = [
        message
        for message in recorder.messages
        if message.topic == "ezviz/BE9999999/last_alarm_pic"
    ]
    assert [message.payload for message in first] == ["https://example.test/signed-1.jpg"]

    # Same alarm, freshly signed URL: the picture is not new, nothing is published.
    recorder.messages.clear()
    client.statuses["BE9999999"]["last_alarm_pic"] = "https://example.test/signed-2.jpg"
    clock.advance(300.0)
    telemetry.tick()
    assert not [
        message
        for message in recorder.messages
        if message.topic == "ezviz/BE9999999/last_alarm_pic"
    ]

    # A new alarm time: the new picture is published once.
    client.statuses["BE9999999"]["last_alarm_time"] = "2026-01-02 05:06:07"
    client.statuses["BE9999999"]["last_alarm_pic"] = "https://example.test/signed-3.jpg"
    recorder.messages.clear()
    clock.advance(300.0)
    telemetry.tick()
    published = [
        message.payload
        for message in recorder.messages
        if message.topic == "ezviz/BE9999999/last_alarm_pic"
    ]
    assert published == ["https://example.test/signed-3.jpg"]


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
    assert any(message.topic == "ezviz/BE9999999/battery_level" for message in recorder.messages)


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
    """The EZVIZ push server closes the connection about every keepalive (60 s),
    and the loop re-registers at every cut -- a reconnected session does not
    deliver. The health decision stays separate from the recovery: a drop
    starts a clock, a recovery anywhere resets it, and only a drop that STAYS
    down past the grace window -- every re-registration attempt failing -- is a
    death worth a process restart for."""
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


class FakePush:
    """The thin protocol the loop needs from pyezvizapi's push client."""

    def __init__(
        self,
        *,
        stop_error: Exception | None = None,
        connect_error: Exception | None = None,
    ) -> None:
        self.calls: list[str] = []
        self._stop_error = stop_error
        self._connect_error = connect_error

    def stop(self) -> None:
        self.calls.append("stop")
        if self._stop_error is not None:
            raise self._stop_error

    def connect(self) -> None:
        self.calls.append("connect")
        if self._connect_error is not None:
            raise self._connect_error


def test_reregister_push_renews_the_registration() -> None:
    """A cut session is recovered with a full stop-and-register cycle, not a
    wait for paho's reconnect: the channel has not delivered on this account in
    any state tried (Finding 13), but the session is kept freshly registered
    and healthy for the day it does, and only a fresh registration recovers
    the library's own stop() on a payload it cannot decode."""
    push = FakePush()

    _reregister_push(push)

    assert push.calls == ["stop", "connect"]


def test_reregister_push_tolerates_a_stop_that_hangs_up() -> None:
    """The server has usually already cut the session when the loop notices, and
    its stop endpoint hangs up mid-request. The stop must still run -- it joins
    the old paho loop thread and unregisters the old registration server-side --
    but its failure cannot block the re-registration."""
    push = FakePush(stop_error=RuntimeError("Remote end closed connection without response"))

    _reregister_push(push)

    assert push.calls == ["stop", "connect"]


def test_reregister_push_lets_connect_failures_reach_the_loop() -> None:
    """A failed re-registration is the loop's decision (retry inside the grace
    window, exit past it, fresh login on a rejected session), so the exception
    travels up untouched. pyezvizapi 1.0.5 itself raises the auth errors from
    the status poll rather than the push calls; the recovery treats both the
    same, and this pins the contract it answers to."""
    push = FakePush(connect_error=ValueError("Could not register to EZVIZ mqtt server"))

    with pytest.raises(ValueError, match="Could not register"):
        _reregister_push(push)

    assert push.calls == ["stop", "connect"]


def test_push_recovery_waits_out_a_fresh_attempts_settle_window() -> None:
    """A re-registration attempt's connection comes up asynchronously; a second
    attempt inside the settle window would tear down the very session the first
    one is still building."""
    push = FakePush()

    settle, exit_code = _push_recovery(push, now=1000.0, settle_until=1005.0)

    assert push.calls == []
    assert settle == 1005.0
    assert exit_code is None


def test_push_recovery_reregisters_once_per_settle_window() -> None:
    push = FakePush()

    settle, exit_code = _push_recovery(push, now=1000.0, settle_until=0.0)

    assert push.calls == ["stop", "connect"]
    assert settle == 1000.0 + PUSH_REREGISTER_SETTLE
    assert exit_code is None


def test_push_recovery_retries_a_failed_attempt_on_the_same_rhythm() -> None:
    push = FakePush(connect_error=RuntimeError("push server unreachable"))

    settle, exit_code = _push_recovery(push, now=1000.0, settle_until=0.0)

    assert push.calls == ["stop", "connect"]
    assert settle == 1000.0 + PUSH_REREGISTER_SETTLE
    assert exit_code is None


def test_push_recovery_demands_a_fresh_login_on_a_rejected_session() -> None:
    push = FakePush(connect_error=EzvizAuthTokenExpired())

    settle, exit_code = _push_recovery(push, now=1000.0, settle_until=0.0)

    assert push.calls == ["stop", "connect"]
    assert exit_code == SESSION_REJECTED_EXIT


class _PahoView:
    """What `_push_connected` reads through: the scripted answer, one per look."""

    def __init__(self, owner: ScriptedPush) -> None:
        self._owner = owner

    def is_connected(self) -> bool:
        return self._owner._answer()


class ScriptedPush:
    """A push whose connection answers from a script, one answer per read; an
    answer already popped is sticky until the script or a connect() overrides
    it. `signal_after_reads` raises SIGTERM on that read, so the loop's own
    signal handling is what stops it -- no test reaches around the loop."""

    def __init__(
        self,
        script: list[bool],
        *,
        connect_error: Exception | None = None,
        signal_after_reads: int | None = None,
    ) -> None:
        self._script = list(script)
        self._up = False
        self._reads = 0
        self._connect_error = connect_error
        self._signal_after_reads = signal_after_reads
        self.calls: list[str] = []
        self.mqtt_client = _PahoView(self)

    def _answer(self) -> bool:
        if self._script:
            self._up = self._script.pop(0)
        self._reads += 1
        if self._signal_after_reads is not None and self._reads >= self._signal_after_reads:
            signal.raise_signal(signal.SIGTERM)
        return self._up

    def stop(self) -> None:
        self.calls.append("stop")

    def connect(self) -> None:
        self.calls.append("connect")
        if self._connect_error is not None:
            raise self._connect_error
        self._up = True


class FakeBroker:
    """The loop's needs from the local broker: alive, recording, stoppable."""

    def __init__(self) -> None:
        self.published: dict[str, str] = {}
        self.stopped = False

    def is_connected(self) -> bool:
        return True

    def publish(self, topic: str, payload: str, retain: bool = False) -> None:  # noqa: ARG002
        self.published[topic] = payload

    def loop_stop(self) -> None:
        self.stopped = True

    def disconnect(self) -> None:
        pass


class FakeTime:
    """The loop's needs from the clock: reads and one second per sleep."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:  # noqa: ARG002
        self.now += 1.0


def _loop(push: ScriptedPush, monkeypatch: pytest.MonkeyPatch) -> tuple[int, FakeBroker]:
    telemetry, _, _, _ = _telemetry()
    broker = FakeBroker()
    monkeypatch.setattr(telemetry_module, "time", FakeTime())
    exit_code = telemetry_module._run_until_stopped(telemetry, broker, push)
    return exit_code, broker


def test_the_loop_reregisters_at_every_cut_and_survives_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The behavior the whole change exists for, at the loop level: a cut is
    answered with a stop-and-register, and a fresh registration is served."""
    push = ScriptedPush(script=[True, False], signal_after_reads=4)

    exit_code, broker = _loop(push, monkeypatch)

    # The recovery pair, then the shutdown goodbye the loop owes the server.
    assert push.calls == ["stop", "connect", "stop"]
    assert exit_code == 0
    assert broker.stopped is True
    assert broker.published["ezviz/BE9999999/availability"] == OFFLINE
    assert broker.published[BRIDGE_AVAILABILITY_TOPIC] == OFFLINE


def test_the_loop_keps_reregistering_until_the_grace_window_runs_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A push that reconnects at the MQTT level but never carries alarms again
    is a death: the loop keeps retrying on the settle rhythm and then asks the
    supervisor for a restart, rather than running silent forever."""
    push = ScriptedPush(script=[False] * 400)

    exit_code, _ = _loop(push, monkeypatch)

    assert exit_code == 1
    # Twelve attempts on the settle rhythm (a cut every 10 s inside the 120 s
    # window), then the shutdown goodbye.
    assert push.calls == ["stop", "connect"] * 12 + ["stop"]


def test_the_loop_exits_for_a_fresh_login_when_the_session_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejected session is not retryable: the re-registration hands the loop
    the exit code that makes the supervisor renew the token."""
    push = ScriptedPush(script=[False], connect_error=EzvizAuthTokenExpired())

    exit_code, _ = _loop(push, monkeypatch)

    assert exit_code == SESSION_REJECTED_EXIT
    assert push.calls == ["stop", "connect", "stop"]


def test_the_loop_stops_launching_attempts_once_a_stop_is_asked_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stop signal during an outage must not buy another blocking round of
    cloud calls: the shutdown path outranks the recovery."""
    push = ScriptedPush(script=[False] * 400, signal_after_reads=3)

    exit_code, _ = _loop(push, monkeypatch)

    assert exit_code == 0
    # One attempt before the signal, none after it, then the shutdown goodbye.
    assert push.calls == ["stop", "connect", "stop"]


def test_a_push_stop_that_hangs_up_on_shutdown_does_not_eat_the_exit_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exit code is the supervisor's contract; the goodbye to the push
    server is not -- it has usually already cut us off."""
    push = ScriptedPush(script=[False], connect_error=EzvizAuthTokenExpired())
    push.stop = None  # type: ignore[method-assign]
    hung_up = push
    hung_up.stop = lambda: (_ for _ in ()).throw(RuntimeError("Remote end closed"))  # type: ignore[method-assign]

    exit_code, _ = _loop(hung_up, monkeypatch)

    assert exit_code == SESSION_REJECTED_EXIT
    # Only the connect was recorded: every stop raised, and neither the
    # recovery nor the shutdown let that change the exit code.
    assert hung_up.calls == ["connect"]


def test_the_poll_arms_motion_on_the_alarm_anchored_window() -> None:
    """The status's `Motion_Trigger` is the same signal the official integration
    ran its motion on for years -- the library computes it against the camera's
    own timezone, fresh for sixty seconds. This account's alarms only ever
    surface through the status (the push channel has not delivered yet,
    Finding 13), so the poll arming the window is what makes the motion entity
    work at all. The window is the shared one: armed here, it expires on the
    same clock the push path uses -- and, pinned below, without another poll
    to blame the OFF on."""
    telemetry, recorder, client, clock = _telemetry(poll_interval=90.0)
    telemetry.start()
    assert client.status_all_calls == 1

    client.statuses["BE9999999"]["Motion_Trigger"] = True
    client.statuses["BE9999999"]["Seconds_Last_Trigger"] = 5.0
    clock.advance(90)
    telemetry.tick()  # the poll sees the alarm five seconds old: armed, ON
    assert recorder.topics()["ezviz/BE9999999/motion"] == ON
    assert client.status_all_calls == 2

    # The alarm flag is gone from the status, but no poll is due yet: the ON
    # that survives here lives on the shared window alone.
    client.statuses["BE9999999"]["Motion_Trigger"] = False
    clock.advance(30)
    telemetry.tick()
    assert recorder.topics()["ezviz/BE9999999/motion"] == ON
    assert client.status_all_calls == 2

    # The window closes on the expiry clock, still without a poll: the OFF is
    # the expiry's, not a stale status's.
    clock.advance(31)
    telemetry.tick()
    assert recorder.topics()["ezviz/BE9999999/motion"] == OFF
    assert client.status_all_calls == 2


def test_the_polls_window_is_anchored_to_the_alarm_not_the_poll() -> None:
    """An alarm seen late -- fifty-nine seconds old, still inside the library's
    sixty-second freshness window -- must open a window that closes sixty
    seconds after the ALARM, not sixty seconds after the poll that happened to
    see it: `Seconds_Last_Trigger` is the anchor, and the door automation's
    timings are written against the alarm's sixty seconds."""
    telemetry, recorder, client, clock = _telemetry(poll_interval=90.0)
    telemetry.start()
    client.statuses["BE9999999"]["Motion_Trigger"] = True
    client.statuses["BE9999999"]["Seconds_Last_Trigger"] = 59.0
    clock.advance(90)
    telemetry.tick()  # armed and ON, the alarm almost a minute old already
    assert recorder.topics()["ezviz/BE9999999/motion"] == ON
    assert client.status_all_calls == 2

    # Five seconds later the window must be closed -- a poll-time anchor would
    # have kept it open for another fifty-five -- and no poll ran to say so.
    client.statuses["BE9999999"]["Motion_Trigger"] = False
    clock.advance(5)
    telemetry.tick()
    assert recorder.topics()["ezviz/BE9999999/motion"] == OFF
    assert client.status_all_calls == 2


def test_an_alarm_older_than_the_off_delay_is_not_armed_by_the_poll() -> None:
    """`Motion_Trigger` is sixty-second-fresh, but the off delay is configurable:
    with a delay of thirty, an alarm forty-five seconds old is inside the
    library's freshness window yet past the window this instance is configured
    to publish. The poll must not arm it as fresh -- the fallback anchor exists
    for a camera that does not report the age, not for an age this
    configuration considers over."""
    telemetry, recorder, client, clock = _telemetry(poll_interval=90.0, motion_off_delay=30.0)
    telemetry.start()
    client.statuses["BE9999999"]["Motion_Trigger"] = True
    client.statuses["BE9999999"]["Seconds_Last_Trigger"] = 45.0
    clock.advance(90)
    telemetry.tick()

    assert recorder.topics()["ezviz/BE9999999/motion"] == OFF

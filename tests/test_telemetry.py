"""Tests for the telemetry process's core loop, with the network faked out.

The `Telemetry` class is the whole decision-making: what a push means, when motion
expires, what a poll publishes, what a command does. Everything around it -- paho,
the EZVIZ cloud client, the CLI -- is wiring, and the wiring is what the Docker
smoke test exercises against a real broker.
"""

from __future__ import annotations

import json
import logging
import signal
import stat
import threading
from pathlib import Path
from typing import Any

import pytest
from pyezvizapi.constants import DeviceSwitchType
from pyezvizapi.exceptions import (
    EzvizAuthTokenExpired,
    EzvizPushFatalError,
    PyEzvizError,
)

import ezviz_stream_bridge.telemetry as telemetry_module
from ezviz_stream_bridge import device_adapter
from ezviz_stream_bridge.device_adapter import CloudCameras
from ezviz_stream_bridge.telemetry import (
    PUSH_DOWN_EXIT_AFTER,
    Telemetry,
    _connect_push,
    _push_connected,
    _push_health,
    _read_credentials,
    _read_published_serials,
    _TokenSaver,
    _write_published_serials,
    parse_command_topic,
)
from ezviz_stream_bridge.telemetry_model import (
    BRIDGE_AVAILABILITY_TOPIC,
    BRIDGE_PUSH_TOPIC,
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


def test_a_push_lights_motion_on_the_next_loop_pass() -> None:
    """Motion ON publishes from the loop's thread, one pass after the push.

    The push thread only marks and asks for a pass; every `ezviz/<serial>/motion`
    publish happens on the loop thread. Before 0.3.5 the push published ON
    directly and a state publish that snapshotted motion a moment earlier could
    land its stale OFF after the ON -- an inverted pair no re-check could close.
    The loop runs a pass a second, so the cost of the ordering is that second.
    """
    telemetry, recorder, _, _ = _telemetry()
    telemetry.start()
    recorder.messages.clear()

    telemetry.on_push(_push())
    assert recorder.topics().get("ezviz/BE9999999/motion") is None, (
        "the push thread does not publish motion; the loop does"
    )

    telemetry.tick()
    assert recorder.topics()["ezviz/BE9999999/motion"] == "ON"


def test_start_clears_the_retired_alarm_picture_discovery() -> None:
    # The sensor up to 0.2.13 and the image of 0.2.14: both discovery configs are
    # retained on the broker, and a retained config nobody owns anymore keeps a
    # broken entity alive in Home Assistant.
    telemetry, recorder, _, _ = _telemetry()

    telemetry.start()

    retired = sorted(
        message.topic
        for message in recorder.messages
        if "last_alarm_pic/config" in message.topic
    )
    assert retired == [
        "homeassistant/image/ezviz_BE9999999_last_alarm_pic/config",
        "homeassistant/sensor/ezviz_BE9999999_last_alarm_pic/config",
    ]
    assert all(
        message.payload == "" and message.retain
        for message in recorder.messages
        if "last_alarm_pic/config" in message.topic
    )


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


def test_push_health_reads_the_worker_diagnostics() -> None:
    """pyezvizapi 2.x exposes no socket handle: the channel-99 worker owns the
    connection, and its `get_push_diagnostics()` is the one health source. The
    "connected" state is synthesized -- true only while a negotiated session is
    ready -- so a worker still negotiating answers "connecting", which is
    presence, not an outage. Reading anything else (an attribute, a paho
    client) is what 1.0.5 did; 2.x has neither."""

    assert _push_connected({"state": "connected"}) is True
    assert _push_connected({"state": "connecting"}) is False
    assert _push_connected({"state": "retry_wait"}) is False
    assert _push_connected({"state": "idle"}) is False
    assert _push_connected({}) is False


def test_push_health_tolerates_the_workers_own_retry_rhythm() -> None:
    """The channel-99 worker reconnects cuts by itself, one attempt every 30
    seconds. The health decision stays a clock: a drop starts it, a recovery
    anywhere resets it, and only a drop that STAYS down past the grace window
    -- every one of the worker's own attempts failing -- is a death worth a
    process restart for."""
    # Healthy: no clock, no exit.
    assert _push_health(connected=True, down_since=None, now=1000.0) == (None, False)
    assert _push_health(connected=True, down_since=900.0, now=1000.0) == (None, False)

    # First sight of a drop: the clock starts, but no exit -- the worker is
    # already retrying on its own.
    assert _push_health(connected=False, down_since=None, now=1000.0) == (1000.0, False)

    # Still down inside the window: the clock keeps running, no exit.
    down_since, exit_now = _push_health(connected=False, down_since=1000.0, now=1000.0 + 119.0)
    assert down_since == 1000.0
    assert exit_now is False

    # Down past the window: exit, so the supervisor restarts a process whose
    # worker has failed every one of its own attempts.
    _, exit_now = _push_health(
        connected=False, down_since=1000.0, now=1000.0 + PUSH_DOWN_EXIT_AFTER
    )
    assert exit_now is True

    # A reconnect inside the window resets the clock.
    assert _push_health(connected=True, down_since=1000.0, now=1000.0 + 30.0) == (None, False)


class FakePush:
    """The thin protocol the loop needs from pyezvizapi 2.x's channel-99
    client: a fatal-error probe, a diagnostics view, a stop."""

    def __init__(
        self,
        *,
        state: str = "connected",
        last_error_type: str | None = None,
        transient_failures: int = 3,
        fatal_error: Exception | None = None,
        stop_error: Exception | None = None,
    ) -> None:
        self.calls: list[str] = []
        self._state = state
        self._last_error_type = last_error_type
        self._transient_failures = transient_failures
        self._fatal_error = fatal_error
        self._stop_error = stop_error

    def raise_if_failed(self) -> None:
        if self._fatal_error is not None:
            raise self._fatal_error

    def get_push_diagnostics(self) -> dict[str, Any]:
        return {
            "state": self._state,
            "worker_alive": True,
            "retry_delay_seconds": 30,
            "attempts": 1,
            "transient_failures": self._transient_failures,
            "last_error_type": self._last_error_type,
            "fatal_error_type": None,
            "session": None,
        }

    def stop(self) -> None:
        self.calls.append("stop")
        if self._stop_error is not None:
            raise self._stop_error


class ScriptedPush:
    """A channel-99 push whose diagnostics answer from a script, one dict per
    read; an answer already popped is sticky until the script overrides it.
    `signal_after_reads` raises SIGTERM on that read, so the loop's own signal
    handling is what stops it -- no test reaches around the loop. The calls
    list records the lifecycles the loop must NOT drive (there is no connect:
    the worker owns the connection), so `stop` in it means the shutdown
    goodbye and nothing else."""

    def __init__(
        self,
        script: list[dict[str, Any]],
        *,
        signal_after_reads: int | None = None,
    ) -> None:
        self._script = [dict(answer) for answer in script]
        self._sticky: dict[str, Any] = {"state": "connected"}
        self._reads = 0
        self._signal_after_reads = signal_after_reads
        self.calls: list[str] = []

    def raise_if_failed(self) -> None:
        pass  # never fatal in the scripted tests

    def get_push_diagnostics(self) -> dict[str, Any]:
        if self._script:
            self._sticky = self._script.pop(0)
        self._reads += 1
        if self._signal_after_reads is not None and self._reads >= self._signal_after_reads:
            signal.raise_signal(signal.SIGTERM)
        return dict(self._sticky)

    def stop(self) -> None:
        self.calls.append("stop")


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


def test_the_loop_survives_a_cut_the_worker_heals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The behavior the whole change exists for, at the loop level: a drop is
    the channel-99 worker's to heal. The loop re-registers nothing and makes
    no cloud calls of its own -- only the shutdown goodbye, after the signal."""
    push = ScriptedPush(
        script=[{"state": "retry_wait"}, {"state": "connected"}], signal_after_reads=4
    )

    exit_code, broker = _loop(push, monkeypatch)

    assert push.calls == ["stop"]
    assert exit_code == 0
    assert broker.stopped is True
    assert broker.published["ezviz/BE9999999/availability"] == OFFLINE
    assert broker.published[BRIDGE_AVAILABILITY_TOPIC] == OFFLINE


def test_the_loop_exits_for_a_restart_when_the_worker_goes_fatal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fatal worker error is sticky: pyezvizapi never clears it, and the same
    client cannot start another worker -- so the loop does not try. The exit
    asks the supervisor for the process restart, which builds a fresh client."""
    push = FakePush(state="retry_wait", fatal_error=EzvizPushFatalError("registration refused"))

    exit_code, _ = _loop(push, monkeypatch)

    assert exit_code == 1


def test_the_loop_demands_a_fresh_login_when_the_worker_sees_an_expired_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pyezvizapi treats an expired token inside the worker as a transient,
    retried every 30 seconds forever and silently -- it never reaches the
    fatal path. The loop reads the diagnostics' last error and answers with
    the exit code that makes the supervisor renew the token: waiting would
    mean a push that never comes back on its own."""
    push = FakePush(state="retry_wait", last_error_type="EzvizAuthTokenExpired")

    exit_code, _ = _loop(push, monkeypatch)

    assert exit_code == SESSION_REJECTED_EXIT


def test_a_stale_expired_field_from_a_connected_era_exits_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker's `last_error_type` is sticky: it keeps the name of the last
    failure even after a reconnect. A benign cut after a healthy era -- with
    the old field still in place and no new failure behind it -- must not be
    read as an expired session: two logins would be spent on a reconnect the
    worker was doing anyway."""
    push = ScriptedPush(
        script=[
            {"state": "connected", "transient_failures": 5},
            {
                "state": "retry_wait",
                "transient_failures": 5,
                "last_error_type": "EzvizAuthTokenExpired",
            },
        ],
        signal_after_reads=4,
    )

    exit_code, _ = _loop(push, monkeypatch)

    assert exit_code == 0


def test_a_new_expired_failure_after_a_connected_era_still_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stale-field immunity must not swallow the real thing: a failure
    count that has moved past the last connected pass IS a new expired-token
    rejection, and the exit code still hands the fresh login to the
    supervisor."""
    push = ScriptedPush(
        script=[
            {"state": "connected", "transient_failures": 5},
            {
                "state": "retry_wait",
                "transient_failures": 6,
                "last_error_type": "EzvizAuthTokenExpired",
            },
        ]
    )

    exit_code, _ = _loop(push, monkeypatch)

    assert exit_code == SESSION_REJECTED_EXIT


def test_the_loop_restarts_a_push_that_never_reconnects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker that keeps answering retry_wait has failed every one of its
    own attempts; past the grace window the loop asks the supervisor for a
    restart rather than running silent forever."""
    push = FakePush(state="retry_wait")

    exit_code, _ = _loop(push, monkeypatch)

    assert exit_code == 1


def test_the_loop_treats_negotiation_as_presence_not_an_outage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker's "connected" state is synthesized: during LBS negotiation it
    answers "connecting", which can last seconds. The grace window absorbs
    that -- a restart inside the state would tear down the very session the
    worker is still building."""
    push = ScriptedPush(
        script=[{"state": "connecting"}, {"state": "connected"}], signal_after_reads=5
    )

    exit_code, _ = _loop(push, monkeypatch)

    assert exit_code == 0


def test_the_loop_answers_a_stop_signal_during_an_outage_without_touching_push(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stop signal during an outage must not buy another blocking round of
    cloud calls. The loop makes no push calls of its own anymore -- the signal
    is answered within one tick, and the only stop on the wire is the shutdown
    goodbye."""
    push = ScriptedPush(script=[{"state": "retry_wait"}] * 400, signal_after_reads=3)

    exit_code, _ = _loop(push, monkeypatch)

    assert exit_code == 0
    assert push.calls == ["stop"]


def test_a_push_stop_that_hangs_up_on_shutdown_does_not_eat_the_exit_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exit code is the supervisor's contract; the goodbye to the push
    server is not -- the worker join can time out while a negotiation is in
    flight, and that must not rewrite what the process exits with."""
    push = FakePush(state="retry_wait", last_error_type="EzvizAuthTokenExpired")
    push.stop = lambda: (_ for _ in ()).throw(TimeoutError("worker still stopping"))  # type: ignore[method-assign]

    exit_code, _ = _loop(push, monkeypatch)

    assert exit_code == SESSION_REJECTED_EXIT


def test_the_loop_demands_a_fresh_login_when_a_fatal_is_a_dead_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pyezvizapi reports a push session the cloud stopped accepting as a
    FATAL worker error ('Channel-99 session expired; reauthentication
    required', or a 401/403 chained under it). Restarting the process on the
    same dead token would loop; the exit code asks the supervisor for the
    fresh login instead."""
    push = FakePush(
        state="retry_wait",
        fatal_error=EzvizPushFatalError(
            "Channel-99 session expired; reauthentication required"
        ),
    )

    exit_code, _ = _loop(push, monkeypatch)

    assert exit_code == SESSION_REJECTED_EXIT


def test_a_chained_http_401_fatal_is_read_the_same_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The session-expiry fatal also arrives as an HTTP error chained under
    the push error; the same session_rejected rule the poll uses has to read
    it, or the loop would restart on a dead token instead of re-logging in."""

    class _Refused:
        status_code = 401

    chained = PyEzvizError("Could not register to EZVIZ mqtt server")
    chained.response = _Refused()  # type: ignore[attr-defined]
    fatal = EzvizPushFatalError("push registration refused")
    fatal.__cause__ = chained

    push = FakePush(state="retry_wait", fatal_error=fatal)

    exit_code, _ = _loop(push, monkeypatch)

    assert exit_code == SESSION_REJECTED_EXIT


def test_the_loop_runs_without_a_push_when_the_token_is_not_migrated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A token that never migrated to channel-99 is not a reason to die over:
    the poll carries the motion, a warning said so at start-up, and the next
    login migrates. Dying here would spend a login per restart cycle on a
    token the cloud is still accepting."""
    telemetry, _, _, _ = _telemetry()
    broker = FakeBroker()
    monkeypatch.setattr(telemetry_module, "time", FakeTime())
    ticks = {"count": 0}
    real_tick = telemetry.tick

    def tick_and_stop() -> None:
        ticks["count"] += 1
        if ticks["count"] >= 3:
            signal.raise_signal(signal.SIGTERM)
        real_tick()

    monkeypatch.setattr(telemetry, "tick", tick_and_stop)

    exit_code = telemetry_module._run_until_stopped(telemetry, broker, None)

    assert exit_code == 0
    assert broker.stopped is True
    assert ticks["count"] == 3


def _push_states(recorder: Recorder) -> list[str]:
    return [m.payload for m in recorder.messages if m.topic == BRIDGE_PUSH_TOPIC]


def test_the_loop_publishes_the_push_state_only_on_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The push's health reaches Home Assistant as one word per transition: the
    dedup collapses consecutive identical states, so a worker parked on one
    state costs nothing while an alternating link publishes per change."""
    telemetry, recorder, _, _ = _telemetry()
    broker = FakeBroker()
    monkeypatch.setattr(telemetry_module, "time", FakeTime())
    push = ScriptedPush(
        script=[
            {"state": "connected"},
            {"state": "retry_wait"},
            {"state": "connected"},
        ],
        signal_after_reads=5,
    )

    exit_code = telemetry_module._run_until_stopped(telemetry, broker, push)

    assert exit_code == 0
    assert _push_states(recorder) == ["connected", "down", "connected"]


def test_the_loop_publishes_off_once_when_there_is_no_push(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a push the state is `off`, published once: an automation can
    tell the token has not migrated without reading the process's log, and
    the word does not repeat itself on every tick."""
    telemetry, recorder, _, _ = _telemetry()
    broker = FakeBroker()
    monkeypatch.setattr(telemetry_module, "time", FakeTime())
    ticks = {"count": 0}
    real_tick = telemetry.tick

    def tick_and_stop() -> None:
        ticks["count"] += 1
        if ticks["count"] >= 3:
            signal.raise_signal(signal.SIGTERM)
        real_tick()

    monkeypatch.setattr(telemetry, "tick", tick_and_stop)

    exit_code = telemetry_module._run_until_stopped(telemetry, broker, None)

    assert exit_code == 0
    assert _push_states(recorder) == ["off"]


def test_a_fatal_worker_publishes_failed_before_the_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fatal state reaches the broker before the process exits for it:
    the sensor's trail says `failed`, not just the log."""
    telemetry, recorder, _, _ = _telemetry()
    broker = FakeBroker()
    monkeypatch.setattr(telemetry_module, "time", FakeTime())
    push = FakePush(
        state="retry_wait",
        fatal_error=EzvizPushFatalError("registration refused"),
    )

    exit_code = telemetry_module._run_until_stopped(telemetry, broker, push)

    assert exit_code == 1
    assert _push_states(recorder) == ["failed"]


def test_a_start_up_negotiation_is_not_logged_as_a_drop(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The first tick runs before the worker has ever connected: a start-up
    still negotiating its first session is not a drop, and a log without the
    drop line must still mean the connection held."""
    push = ScriptedPush(
        script=[{"state": "connecting"}, {"state": "connected"}], signal_after_reads=5
    )

    with caplog.at_level(logging.WARNING):
        exit_code, _ = _loop(push, monkeypatch)

    assert exit_code == 0
    assert not [message for message in caplog.messages if "dropped" in message]


def test_a_drop_after_a_connected_era_is_logged_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A connection that was up and then was not is the one drop worth a line;
    a worker that heals it must not produce another."""
    push = ScriptedPush(
        script=[
            {"state": "connected"},
            {"state": "retry_wait"},
            {"state": "connected"},
        ],
        signal_after_reads=5,
    )

    with caplog.at_level(logging.WARNING):
        exit_code, _ = _loop(push, monkeypatch)

    assert exit_code == 0
    drops = [message for message in caplog.messages if "dropped" in message]
    assert len(drops) == 1


def test_the_push_connection_is_degraded_not_fatal_on_an_unmigrated_token() -> None:
    """connect() on a token without the channel-99 profile raises the same
    expired-token class a dead session does -- but here it means 'not
    migrated', and the poll (whose own rejected session exits properly) is
    the session's authority. The push degrades to absent, the process lives."""

    class _Legacy:
        def get_mqtt_client(self, on_message_callback: object) -> object:
            raise EzvizAuthTokenExpired(
                "Legacy push registration is no longer supported"
            )

    telemetry, _, _, _ = _telemetry()

    assert _connect_push(_Legacy(), telemetry) is None  # type: ignore[arg-type]


def test_the_push_connection_still_exits_on_a_real_wiring_failure() -> None:
    """Anything but the unmigrated-token class is a start-up failure the
    supervisor should see as one: a wiring bug (the persistence callback the
    worker requires) is not survivable, and running silently without push
    would hide it."""

    class _Unwired:
        def get_mqtt_client(self, on_message_callback: object) -> object:
            raise PyEzvizError(
                "Channel-99 requires on_token_updated to durably save the token"
            )

    telemetry, _, _, _ = _telemetry()

    with pytest.raises(SystemExit) as caught:
        _connect_push(_Unwired(), telemetry)  # type: ignore[arg-type]

    assert caught.value.code == 1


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


# -- persisting the tokens the push worker renews -------------------------------------------------


def test_the_token_saver_persists_renewals_and_skips_identical_ones(tmp_path) -> None:
    """The channel-99 worker hands over a full token on every rotation, and
    the saver runs on the worker's thread under the client's token lock: an
    unchanged snapshot must not pay for a second write, a changed one must
    reach the file owner-only and atomically."""
    path: Path = tmp_path / "token.json"
    saver = _TokenSaver(path)
    first = {"session_id": "one", "rf_session_id": "rf"}

    saver(first)
    saver(dict(first))  # identical: skipped
    saver({"session_id": "two", "rf_session_id": "rf"})

    stored = json.loads(path.read_text())
    assert stored["session_id"] == "two"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_the_token_saver_never_raises_to_the_worker(tmp_path) -> None:
    """pyezvizapi turns a raising persistence callback into a fatal push
    failure. A write that cannot complete is logged and swallowed instead:
    the worker's in-memory token stays valid, and the cost of one missed
    write is a fresh login after the next restart, not a dead push."""
    blocker: Path = tmp_path / "blocker"
    blocker.write_text("in the way")
    saver = _TokenSaver(blocker / "token.json")

    saver({"session_id": "one"})  # must not raise


def test_the_token_saver_drops_a_renewal_the_file_moved_past(tmp_path) -> None:
    """M-5: the saver writes only while the file still holds the session its
    renewal descends from. Once the supervisor has stored a newer session, the
    worker's older-chain renewal is dropped rather than clobbering it -- and
    the saver keeps dropping while the file holds that newer session."""
    path: Path = tmp_path / "token.json"
    path.write_text(json.dumps({"session_id": "base", "rf_session_id": "rf"}))
    saver = _TokenSaver(path, "base")

    saver({"session_id": "worker-renewal", "rf_session_id": "rf"})
    assert json.loads(path.read_text())["session_id"] == "worker-renewal"

    # The supervisor logs in fresh in the meantime: the file moves on.
    path.write_text(json.dumps({"session_id": "supervisor-new", "rf_session_id": "rf2"}))
    saver({"session_id": "worker-later", "rf_session_id": "rf"})

    assert json.loads(path.read_text())["session_id"] == "supervisor-new"


def test_the_push_discovery_rides_every_poll_and_converges() -> None:
    """The sensor's discovery is a fixed retained payload republished on every
    poll, like the cameras' own: a broker restart, a wiped retained tree or a
    connection gap at start-up then heals on the next pass instead of leaving
    the sensor silently absent from Home Assistant."""
    telemetry, recorder, _, clock = _telemetry(poll_interval=90.0)
    telemetry.start()  # the first poll

    configs = [m for m in recorder.messages if m.topic.endswith("/ezviz_bridge_push/config")]
    assert len(configs) == 1

    clock.advance(90)
    telemetry.tick()  # the next poll

    configs = [m for m in recorder.messages if m.topic.endswith("/ezviz_bridge_push/config")]
    assert len(configs) == 2
    assert configs[0].payload == configs[1].payload


def test_a_push_transition_during_a_broker_gap_is_republished_on_reconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A publish during a broker gap is lost without an error, so the loop
    forgets the last published state on the reconnect edge and the next tick
    says the truth again: without that, a worker whose state moved during the
    gap leaves Home Assistant on the stale retained word, which is the one
    thing this sensor exists to prevent."""
    telemetry, recorder, _, _ = _telemetry()
    fake_time = FakeTime()
    monkeypatch.setattr(telemetry_module, "time", fake_time)

    class ReconnectingBroker(FakeBroker):
        # Down for the first two ticks, up from the third -- the loop's own
        # clock decides, so the test drives one timeline, not two.
        def is_connected(self) -> bool:
            return fake_time.now >= 1002

    broker = ReconnectingBroker()
    push = ScriptedPush(
        script=[{"state": "connected"}, {"state": "retry_wait"}], signal_after_reads=4
    )

    exit_code = telemetry_module._run_until_stopped(telemetry, broker, push)

    assert exit_code == 0
    # `connected` (lost in the gap), `down` (lost too), then the reconnect
    # edge forgets the state and the same `down` is published again.
    # The recorder cannot reproduce the loss itself (a real paho client
    # drops the publish with rc=MQTT_ERR_NO_CONN and no exception): what this
    # pins is the re-emit the reset produces, which is the code's half of
    # the contract.
    assert _push_states(recorder) == ["connected", "down", "down"]


def test_a_start_up_negotiation_publishes_down_then_connected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sequence the README promises: a migrated token comes up as `down`
    while the worker negotiates, then `connected`. An automation written
    against the documented sequence must survive the reality of it."""
    telemetry, recorder, _, _ = _telemetry()
    broker = FakeBroker()
    monkeypatch.setattr(telemetry_module, "time", FakeTime())
    push = ScriptedPush(
        script=[{"state": "connecting"}, {"state": "connected"}], signal_after_reads=4
    )

    exit_code = telemetry_module._run_until_stopped(telemetry, broker, push)

    assert exit_code == 0
    assert _push_states(recorder) == ["down", "connected"]


def test_a_session_rejected_by_the_push_publishes_failed_before_the_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every push-driven exit leaves the word `failed` behind, not just the
    fatal-worker one: a restart loop then reads as `failed` across restarts
    instead of an unchanged `down` nobody can tell from a healthy retry."""
    telemetry, recorder, _, _ = _telemetry()
    broker = FakeBroker()
    monkeypatch.setattr(telemetry_module, "time", FakeTime())
    push = FakePush(state="retry_wait", last_error_type="EzvizAuthTokenExpired")

    exit_code = telemetry_module._run_until_stopped(telemetry, broker, push)

    assert exit_code == SESSION_REJECTED_EXIT
    assert _push_states(recorder) == ["failed"]


def test_a_push_that_never_connects_publishes_failed_before_the_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    telemetry, recorder, _, _ = _telemetry()
    broker = FakeBroker()
    monkeypatch.setattr(telemetry_module, "time", FakeTime())
    push = FakePush(state="retry_wait")

    exit_code = telemetry_module._run_until_stopped(telemetry, broker, push)

    assert exit_code == 1
    assert _push_states(recorder) == ["down", "failed"]


def test_the_next_poll_is_scheduled_from_the_pass_start_not_its_end() -> None:
    """Regression: the pass's own duration used to stretch the interval.

    The request to the cloud can take seconds, and scheduling the next poll
    after it turned the interval into interval-plus-latency -- until a poll
    meant to sit inside the alarm's sixty-second window no longer did.
    """
    telemetry, _, _, clock = _telemetry(poll_interval=30.0)

    class SlowCloud(FakeCameraClient):
        def status_all(self, serials: set[str]) -> dict[str, dict[str, Any] | None]:
            clock.advance(12.0)  # the request's own duration
            return super().status_all(serials)

    telemetry._client = SlowCloud({"BE9999999": _status()})  # noqa: SLF001
    telemetry.start()

    assert telemetry._next_poll_at == 1030.0  # noqa: SLF001 - 1000 + 30, not 1042


def test_a_burst_of_repeated_commands_collapses_to_the_last_one() -> None:
    """Regression: every queued command used to run, one cloud round-trip each.

    A select toggled twice in a second asked the cloud twice for the same thing;
    the newest command for an entity is the only one that still matters.
    """
    telemetry, _, client, _ = _telemetry()
    telemetry.start()
    client.sound_calls.clear()

    telemetry.on_message("ezviz/BE9999999/alarm_sound_mod/set", "SOFT")
    telemetry.on_message("ezviz/BE9999999/alarm_sound_mod/set", "INTENSE")
    telemetry.tick()
    telemetry.tick()

    assert client.sound_calls == [("BE9999999", 1)]


def test_commands_apply_one_per_tick_so_a_burst_cannot_stall_the_loop() -> None:
    """Each command is two cloud round-trips; the loop's cadence outranks the queue."""
    telemetry, _, client, _ = _telemetry()
    telemetry.start()
    client.switch_calls.clear()
    client.sound_calls.clear()

    telemetry.on_message("ezviz/BE9999999/light/set", "ON")
    telemetry.on_message("ezviz/BE9999999/alarm_sound_mod/set", "INTENSE")

    telemetry.tick()
    applied_after_one = len(client.switch_calls) + len(client.sound_calls)
    telemetry.tick()
    applied_after_two = len(client.switch_calls) + len(client.sound_calls)

    assert applied_after_one == 1
    assert applied_after_two == 2


# -- adversarial round 0.3.5: availability honesty and retired cameras -----------------------


class FailingAccountClient(FakeCameraClient):
    """A cloud whose account-wide fetch fails the way a blip does."""

    def __init__(self, statuses: dict[str, dict[str, Any] | None]) -> None:
        super().__init__(statuses)
        self.fail_next = False

    def status_all(self, serials: set[str]) -> dict[str, dict[str, Any] | None]:
        if self.fail_next:
            self.fail_next = False
            raise PyEzvizError("the cloud had a moment")
        return super().status_all(serials)


def test_one_failed_account_poll_leaves_the_cameras_as_they_were() -> None:
    """A cloud blip is not every camera going offline at once.

    One failed account fetch used to publish retained `offline` for every camera
    simultaneously; thirty seconds later the next pass flipped them all back.
    Any automation on `to: unavailable` flapped on every hiccup, for every camera
    at the same time. The cloud being unreachable says nothing about the
    cameras, so it publishes nothing: a camera that is genuinely unreadable is
    the per-camera path's verdict, on a fetch that did answer.
    """
    clock = Clock()
    client = FailingAccountClient({"BE9999999": _status()})
    recorder = Recorder()
    telemetry = Telemetry(
        client=client,  # type: ignore[arg-type]
        publish=recorder,
        serials={"BE9999999"},
        poll_interval=300.0,
        motion_off_delay=60.0,
        now=lambda: clock.now,
    )
    telemetry.start()
    assert recorder.topics()["ezviz/BE9999999/availability"] == "online"
    recorder.messages.clear()

    client.fail_next = True
    clock.advance(300)
    telemetry.tick()

    topics = recorder.topics()
    assert topics.get("ezviz/BE9999999/availability") != "offline", (
        "an account-wide failure must not mark every camera offline"
    )
    assert "ezviz/BE9999999/battery_level" not in topics, (
        "a failed pass publishes no stale state either"
    )


def test_retire_removes_a_camera_the_options_no_longer_list() -> None:
    """A camera deleted from the options must not haunt Home Assistant forever.

    Its discovery configs are retained on the broker and its availability is
    retained `online` from the previous run: without an explicit retirement the
    device stays there, available, with frozen states, indefinitely. The
    retirement is a superset of everything the bridge ever discovered for a
    serial -- on a broker that never saw a topic, an empty retained payload is a
    no-op.
    """
    telemetry, recorder, _, _ = _telemetry()
    telemetry.retire({"GONE12345"})

    topics = recorder.topics()
    assert topics["ezviz/GONE12345/availability"] == "offline"
    retired = sorted(
        message.topic
        for message in recorder.messages
        if message.topic.startswith("homeassistant/") and message.payload == ""
    )
    assert retired
    assert all(message.retain for message in recorder.messages)
    assert any(topic.endswith("binary_sensor/ezviz_GONE12345_motion/config") for topic in retired)
    assert any(topic.endswith("switch/ezviz_GONE12345_light/config") for topic in retired)
    assert any(topic.endswith("select/ezviz_GONE12345_alarm_sound_mod/config") for topic in retired)
    assert any(topic.endswith("sensor/ezviz_GONE12345_last_alarm_pic/config") for topic in retired)


def test_published_serials_round_trip_through_their_file(tmp_path: Path) -> None:
    """The file that remembers which serials were published is read defensively."""
    missing = tmp_path / "absent.json"
    assert _read_published_serials(missing) == set()

    _write_published_serials(missing, {"BE9999999", "GONE12345"})
    assert _read_published_serials(missing) == {"BE9999999", "GONE12345"}

    damaged = tmp_path / "damaged.json"
    damaged.write_text('{"not": "a list"}')
    assert _read_published_serials(damaged) == set()


@pytest.mark.parametrize("flag", ["--poll-interval", "--motion-off-delay"])
@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_a_telemetry_duration_the_loop_cannot_use_is_refused(flag: str, value: str) -> None:
    """A zero interval is a cloud request a second; a NaN one is a poll that never fires."""
    argv = [
        "--serial",
        "BE9999999",
        "--token-file",
        "/dev/null",
        "--mqtt-host",
        "127.0.0.1",
        flag,
        value,
    ]
    with pytest.raises(SystemExit):
        telemetry_module._parse_args(argv)


def test_broker_credentials_that_are_not_an_object_exit_cleanly(tmp_path: Path) -> None:
    """A damaged credentials file is a one-line exit, not a traceback at start-up."""
    damaged = tmp_path / "credentials.json"
    damaged.write_text('["bridge", "pw"]')

    with pytest.raises(SystemExit):
        _read_credentials(damaged)


def test_a_sustained_cloud_outage_speaks_once_a_blip_does_not() -> None:
    """One failed poll keeps last state; three in a row mark every camera offline.

    The single-failure silence is the point of the no-flap fix -- but without
    this counter a pushless configuration had no outage signal at all: the
    push sensor's word for "no push" and "cloud down" is the same `off`, and a
    multi-hour outage left every camera looking online with frozen states.
    """
    clock = Clock()
    client = FailingAccountClient({"BE9999999": _status()})
    recorder = Recorder()
    telemetry = Telemetry(
        client=client,  # type: ignore[arg-type]
        publish=recorder,
        serials={"BE9999999"},
        poll_interval=300.0,
        motion_off_delay=60.0,
        now=lambda: clock.now,
    )
    telemetry.start()
    recorder.messages.clear()

    # One blip: nothing published for the camera.
    client.fail_next = True
    clock.advance(300)
    telemetry.tick()
    assert "offline" not in " ".join(
        message.payload for message in recorder.messages
    )

    # A sustained outage: the third consecutive failure speaks, once.
    for _ in range(2):
        client.fail_next = True
        clock.advance(300)
        telemetry.tick()
    assert recorder.topics()["ezviz/BE9999999/availability"] == "offline"

    # The first successful pass clears it through the normal path.
    recorder.messages.clear()
    clock.advance(300)
    telemetry.tick()
    assert recorder.topics()["ezviz/BE9999999/availability"] == "online"


def test_the_cli_refuses_a_discovery_prefix_the_broker_cannot_match() -> None:
    argv = [
        "--serial",
        "BE9999999",
        "--token-file",
        "/dev/null",
        "--mqtt-host",
        "127.0.0.1",
        "--discovery-prefix",
        "home assistant",
    ]
    with pytest.raises(SystemExit):
        telemetry_module._parse_args(argv)


def _argv(*extra: str) -> list[str]:
    return [
        "--serial",
        "BE9999999",
        "--token-file",
        "/dev/null",
        "--mqtt-host",
        "127.0.0.1",
        *extra,
    ]


def test_the_mqtt_tls_flag_is_parsed() -> None:
    assert telemetry_module._parse_args(_argv()).mqtt_tls is False
    assert telemetry_module._parse_args(_argv("--mqtt-tls")).mqtt_tls is True


def test_a_serial_argument_that_is_not_a_serial_is_refused() -> None:
    """The command-line door applies the configuration's serial rule: a serial is
    interpolated into MQTT topic strings, metacharacters and all."""
    with pytest.raises(SystemExit):
        telemetry_module._parse_args(_argv("--serial", "x/#"))


def test_published_serials_entries_are_validated(tmp_path: Path) -> None:
    """A tampered published-serials file must not put hostile strings into topics."""
    path = tmp_path / "published.json"
    path.write_text(json.dumps(["BE9999999", "x/#", "no-digits", 42, ""]))
    assert _read_published_serials(path) == {"BE9999999"}


def test_tls_is_set_on_the_broker_only_when_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_FakeBroker] = []

    class _FakeBroker:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.tls_called = False
            created.append(self)

        def username_pw_set(self, _u: str, _p: str) -> None:
            return None

        def will_set(self, *_args: object, **_kwargs: object) -> None:
            return None

        def tls_set(self) -> None:
            self.tls_called = True

        def connect(self, _host: str, _port: int) -> None:
            return None

        def loop_start(self) -> None:
            return None

    monkeypatch.setattr(telemetry_module.mqtt, "Client", _FakeBroker)
    dummy = type("T", (), {"on_message": lambda self, *_a: None})()

    telemetry_module._connect_broker(
        telemetry_module._parse_args(_argv()), dummy, "", ""
    )
    assert created[-1].tls_called is False

    telemetry_module._connect_broker(
        telemetry_module._parse_args(_argv("--mqtt-tls")), dummy, "", ""
    )
    assert created[-1].tls_called is True


def test_a_push_and_an_expiry_pass_concurrent_do_not_raise() -> None:
    """The motion mapping is written on the push thread and iterated on the
    loop's thread; every access takes the motion lock, so the interleaving that
    used to raise 'dictionary changed size during iteration' cannot."""

    telemetry, _, _, clock = _telemetry(motion_off_delay=0.5)
    errors: list[Exception] = []

    def push_loop() -> None:
        try:
            for _ in range(200):
                telemetry.on_push(_push())
                clock.now += 0.01
        except Exception as err:  # noqa: BLE001 - collected, not raised here
            errors.append(err)

    def expire_loop() -> None:
        try:
            for _ in range(200):
                telemetry._expire_motion()  # noqa: SLF001 - the race under test
                clock.now += 0.01
        except Exception as err:  # noqa: BLE001
            errors.append(err)

    threads = [threading.Thread(target=push_loop), threading.Thread(target=expire_loop)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not errors


def test_a_status_answer_that_is_not_a_mapping_is_treated_as_unreadable(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The cloud's status answer is untrusted input like any other: a truncated
    or hostile payload shaped like a list or a string would crash the telemetry
    model's .get() calls downstream. The adapter warns and reports the camera
    unreadable for the pass -- the same verdict as a failed read, not a failed
    pass -- while a mapping (and a None) still pass through untouched."""

    class Client:
        @staticmethod
        def get_device_infos(_serial: str) -> object:
            return {"BB1234567": {"deviceInfos": {"name": "Front door"}}}

    adapter = CloudCameras(Client())  # type: ignore[arg-type]
    for garbage in (["not", "a", "mapping"], "a hostile string"):
        monkeypatch.setattr(device_adapter, "camera_status", lambda *_a, _g=garbage, **_k: _g)
        with caplog.at_level(logging.WARNING):
            assert adapter.status("BB1234567") is None
        assert any(
            "was not a mapping" in record.getMessage() for record in caplog.records
        ), garbage
        caplog.clear()

    monkeypatch.setattr(device_adapter, "camera_status", lambda *_a, **_k: None)
    with caplog.at_level(logging.WARNING):
        assert adapter.status("BB1234567") is None
    assert not caplog.records, "a None answer is the camera's own verdict, not damage"

    monkeypatch.setattr(
        device_adapter, "camera_status", lambda *_a, **_k: {"Motion_Trigger": False}
    )
    assert adapter.status("BB1234567") == {"Motion_Trigger": False}

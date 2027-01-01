"""Tests for the restart policy.

The supervisor's value is entirely in what it does when a proxy dies, so that is what
is pinned here: the delay grows, it is capped, and a proxy that ran long enough gets a
clean slate. None of these tests sleep -- the clock is injected.
"""

from __future__ import annotations

import json
import logging
import stat
from importlib import metadata
from pathlib import Path

import pytest

from ezviz_stream_bridge import supervisor as supervisor_module
from ezviz_stream_bridge.config import BridgeConfig, CameraConfig
from ezviz_stream_bridge.supervisor import (
    FIRST_BACKOFF,
    HEALTHY_AFTER,
    MAX_BACKOFF,
    Supervisor,
    _Proxy,
)
from ezviz_stream_bridge.token import SESSION_REJECTED_EXIT, CredentialsRejectedError


def _proxy() -> _Proxy:
    return _Proxy(camera=CameraConfig(serial="BB1234567", port=8558))


def test_first_failure_uses_the_short_delay() -> None:
    proxy = _proxy()
    proxy.failures = 1

    assert proxy.backoff == FIRST_BACKOFF


def test_delay_doubles_with_consecutive_failures() -> None:
    proxy = _proxy()

    delays = []
    for failures in range(1, 6):
        proxy.failures = failures
        delays.append(proxy.backoff)

    assert delays == [
        FIRST_BACKOFF,
        FIRST_BACKOFF * 2,
        FIRST_BACKOFF * 4,
        FIRST_BACKOFF * 8,
        FIRST_BACKOFF * 16,
    ]


def test_delay_is_capped() -> None:
    proxy = _proxy()
    # A serial that does not exist on the account fails forever. Without the cap this
    # would grow into days, and the add-on would look hung rather than broken.
    proxy.failures = 50

    assert proxy.backoff == MAX_BACKOFF


def test_a_proxy_with_no_process_is_not_running() -> None:
    assert _proxy().running is False


def test_healthy_threshold_is_longer_than_the_first_delay() -> None:
    # If it were not, a proxy that failed immediately could still be counted healthy
    # and the backoff would never grow.
    assert HEALTHY_AFTER > FIRST_BACKOFF


class _FakeTokens:
    """The supervisor only reads `.path` and calls `.ensure()`."""

    path = Path("ezviz_token.json")

    def ensure(self, *, force: bool = False) -> None:
        self.last_force = force


class _FakeProcess:
    pid = 4321

    def poll(self) -> int | None:
        return None

    def terminate(self) -> None:
        return None

    def wait(self, timeout: float | None = None) -> int:
        return 0


def _supervisor(  # noqa: PLR0913 - one keyword per knob the tests turn
    *,
    log_ffmpeg_stderr: bool = False,
    audio_window: float | None = None,
    decrypt_encrypted_video: bool | None = None,
    mqtt_host: str = "",
    mqtt_password: str = "",
    **waits: float,
) -> Supervisor:
    options: dict[str, object] = {
        "username": "user@example.com",
        "password": "secret",
        "region": "apiieu.ezvizlife.com",
        "cameras": [{"serial": "BB1234567", "port": 8558}],
        "log_ffmpeg_stderr": log_ffmpeg_stderr,
        "mqtt_host": mqtt_host,
        "mqtt_password": mqtt_password,
        **waits,
    }
    if audio_window is not None:
        options["audio_window"] = audio_window
    if decrypt_encrypted_video is not None:
        options["decrypt_encrypted_video"] = decrypt_encrypted_video
    if audio_window is not None:
        options["audio_window"] = audio_window
    config = BridgeConfig.from_options(options)
    return Supervisor(config, _FakeTokens())  # type: ignore[arg-type]


@pytest.mark.parametrize("enabled", [False, True])
def test_ffmpeg_diagnostic_flag_reaches_the_proxy_command(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    captured: dict[str, list[str]] = {}

    def fake_popen(command: list[str]) -> _FakeProcess:
        captured["command"] = command
        return _FakeProcess()

    monkeypatch.setattr(supervisor_module.subprocess, "Popen", fake_popen)
    supervisor = _supervisor(log_ffmpeg_stderr=enabled)
    supervisor._start(supervisor._proxies[0])

    assert ("--log-ffmpeg-stderr" in captured["command"]) is enabled


def test_the_audio_window_reaches_the_proxy_only_when_it_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The proxy holds the default, so an add-on that passes nothing must pass nothing: a flag
    on every command line would be a number in two places, and the one in the add-on would
    silently win."""
    captured: dict[str, list[str]] = {}

    def fake_popen(command: list[str]) -> _FakeProcess:
        captured["command"] = command
        return _FakeProcess()

    monkeypatch.setattr(supervisor_module.subprocess, "Popen", fake_popen)
    supervisor = _supervisor()
    supervisor._start(supervisor._proxies[0])
    assert "--audio-window" not in captured["command"]

    passed = _supervisor(audio_window=1.5)
    passed._start(passed._proxies[0])
    command = captured["command"]
    assert command[command.index("--audio-window") + 1] == "1.5"

def test_startup_says_which_version_is_running(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The one line an operator needs when comparing a log with a release: its version.

    A log that cannot name the build it came from sends a diagnosis down the wrong
    path, and it already has: a reporter updated, attached a log, and the log did not
    say which version they were running. The line reads the installed package's
    metadata, so it stays right without a second place to keep the number in.
    """
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(supervisor_module.subprocess, "Popen", lambda command: _FakeProcess())

    supervisor = _supervisor()

    def stop_after_the_first_pass(_seconds: float) -> None:
        supervisor._stopping = True

    monkeypatch.setattr(supervisor_module.time, "sleep", stop_after_the_first_pass)
    code = supervisor.run()

    assert code == 0
    lines = [record.getMessage() for record in caplog.records]
    expected = f"ezviz-stream-bridge {metadata.version('ezviz-stream-bridge')}"
    assert expected in lines, lines[:4]


class _ExitedProcess(_FakeProcess):
    def __init__(self, returncode: int) -> None:
        self.returncode = returncode


def test_a_proxy_that_found_the_session_expired_is_not_reported_as_a_crash(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The proxy steps aside so the supervisor can log in; the log has to say that, not
    "exited with code 3", or the one restart that fixes something reads like a fault."""
    caplog.set_level(logging.INFO)
    supervisor = _supervisor()
    proxy = supervisor._proxies[0]

    supervisor._note_exit(proxy, _ExitedProcess(SESSION_REJECTED_EXIT))  # type: ignore[arg-type]

    messages = [record.getMessage() for record in caplog.records]
    assert any("no longer accepts the session" in line for line in messages), messages
    assert not any("exited with code" in line for line in messages), messages
    assert proxy.failures == 1
    assert proxy.next_attempt_at > 0


def test_the_restart_after_an_expired_session_goes_through_the_token_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checks = []

    forced = []

    class Tokens(_FakeTokens):
        def ensure(self, *, force: bool = False) -> None:
            checks.append(1)
            forced.append(force)

    monkeypatch.setattr(supervisor_module.subprocess, "Popen", lambda command: _FakeProcess())
    options = {
        "username": "user@example.com",
        "password": "secret",
        "cameras": [{"serial": "BB1234567", "port": 8558}],
    }
    supervisor = Supervisor(BridgeConfig.from_options(options), Tokens())  # type: ignore[arg-type]
    proxy = supervisor._proxies[0]
    supervisor._note_exit(proxy, _ExitedProcess(SESSION_REJECTED_EXIT))  # type: ignore[arg-type]
    proxy.next_attempt_at = 0.0

    supervisor._reconcile()

    assert checks == [1]
    assert forced == [True]  # a session the cloud refused is not covered by a recent check
    assert proxy.running


def _two_camera_options() -> dict[str, object]:
    return {
        "username": "user@example.com",
        "password": "secret",
        "region": "apiieu.ezvizlife.com",
        "cameras": [
            {"serial": "BB1234567", "port": 8558},
            {"serial": "CC7654321", "port": 8559},
        ],
    }


def test_one_pass_spends_one_forced_check_for_every_proxy_that_needs_a_login(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Several proxies that all reported the session rejected can come due in
    the same pass -- the outage that killed one killed the other a heartbeat
    later. A forced check each spent one cloud call per camera, past the trust
    window that dedupes the plain ones; the pass hoists ONE shared check,
    forced when any start in it needs a login."""
    ensures: list[bool] = []

    class RecordingTokens(_FakeTokens):
        def ensure(self, *, force: bool = False) -> None:
            ensures.append(force)

    monkeypatch.setattr(supervisor_module.subprocess, "Popen", lambda command: _FakeProcess())
    supervisor = Supervisor(  # type: ignore[arg-type]
        BridgeConfig.from_options(_two_camera_options()), RecordingTokens()
    )
    for proxy in supervisor._proxies:
        supervisor._note_exit(proxy, _ExitedProcess(SESSION_REJECTED_EXIT))  # type: ignore[arg-type]
        proxy.next_attempt_at = 0.0

    supervisor._reconcile()

    assert ensures == [True]
    assert all(proxy.running for proxy in supervisor._proxies)
    # A start that was covered by the pass's check does not need its own.
    assert all(proxy.needs_login is False for proxy in supervisor._proxies)


def test_one_plain_check_covers_a_pass_that_starts_several_proxies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A boot starts every camera at once; the pass shares its one (unforced)
    token check across all of them instead of making each start its own."""
    ensures: list[bool] = []

    class RecordingTokens(_FakeTokens):
        def ensure(self, *, force: bool = False) -> None:
            ensures.append(force)

    monkeypatch.setattr(supervisor_module.subprocess, "Popen", lambda command: _FakeProcess())
    supervisor = Supervisor(  # type: ignore[arg-type]
        BridgeConfig.from_options(_two_camera_options()), RecordingTokens()
    )

    supervisor._reconcile()

    assert ensures == [False]
    assert all(proxy.running for proxy in supervisor._proxies)


@pytest.mark.parametrize(
    ("option", "flag"),
    [
        ("first_video_timeout", "--first-video-timeout"),
        ("timeout_cooldown", "--timeout-cooldown"),
        ("max_stream_duration", "--max-stream-duration"),
    ],
)
def test_a_wait_reaches_the_proxy_only_when_it_is_set(
    monkeypatch: pytest.MonkeyPatch, option: str, flag: str
) -> None:
    captured: dict[str, list[str]] = {}

    def fake_popen(command: list[str]) -> _FakeProcess:
        captured["command"] = command
        return _FakeProcess()

    monkeypatch.setattr(supervisor_module.subprocess, "Popen", fake_popen)
    unset = _supervisor()
    unset._start(unset._proxies[0])
    assert flag not in captured["command"]

    passed = _supervisor(**{option: 45.0})
    passed._start(passed._proxies[0])
    command = captured["command"]
    assert command[command.index(flag) + 1] == "45"


@pytest.mark.parametrize("decrypt", [False, True])
def test_the_media_key_file_reaches_the_proxy_only_when_decryption_is_on(
    monkeypatch: pytest.MonkeyPatch, decrypt: bool
) -> None:
    """The option is tri-state in the config and boolean on the command line: the flag
    is passed exactly when the user turned the feature on, and the key file with it."""
    captured: dict[str, list[str]] = {}

    def fake_popen(command: list[str]) -> _FakeProcess:
        captured["command"] = command
        return _FakeProcess()

    monkeypatch.setattr(supervisor_module.subprocess, "Popen", fake_popen)
    supervisor = _supervisor(decrypt_encrypted_video=decrypt)
    supervisor._start(supervisor._proxies[0])

    assert ("--media-key-file" in captured["command"]) is decrypt


def test_a_failed_key_fetch_never_takes_the_add_on_down(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One camera's cloud trouble must not kill the streams of all the others."""
    caplog.set_level(logging.ERROR)

    def fake_popen(command: list[str]) -> _FakeProcess:
        return _FakeProcess()

    def exploding_ensure(*_args: object, **_kwargs: object) -> str | None:
        raise ConnectionError("the cloud is gone")

    monkeypatch.setattr(supervisor_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        supervisor_module, "read_token_file", lambda _path: {"session_id": "fake"}
    )
    supervisor = _supervisor(decrypt_encrypted_video=True)
    monkeypatch.setattr(supervisor._media_keys, "ensure", exploding_ensure)

    supervisor._start(supervisor._proxies[0])  # must not raise

    assert any(
        "fetching its media key failed" in record.getMessage() for record in caplog.records
    )


def test_no_stored_token_means_no_key_request_and_a_saying_so(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Without a token there is nothing to ask the cloud with; the log says it."""
    caplog.set_level(logging.WARNING)

    def fake_popen(command: list[str]) -> _FakeProcess:
        return _FakeProcess()

    monkeypatch.setattr(supervisor_module.subprocess, "Popen", fake_popen)
    supervisor = _supervisor(decrypt_encrypted_video=True)
    asked: list[str] = []
    monkeypatch.setattr(
        supervisor_module, "EzvizClient", lambda **_kwargs: asked.append("made") or object()
    )

    supervisor._start(supervisor._proxies[0])

    assert asked == [], "no client may be built without a stored token"
    assert any(
        "media key cannot be asked for" in record.getMessage() for record in caplog.records
    )


def test_a_typed_verification_code_is_stored_without_asking_the_cloud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The code in the options is the key; the cloud is not asked, so no email."""

    def fake_popen(command: list[str]) -> _FakeProcess:
        return _FakeProcess()

    monkeypatch.setattr(supervisor_module.subprocess, "Popen", fake_popen)
    built: list[str] = []
    monkeypatch.setattr(
        supervisor_module, "EzvizClient", lambda **_kwargs: built.append("made") or object()
    )
    # A stored token is not needed on this path; reading one would prove a cloud ask.
    monkeypatch.setattr(
        supervisor_module,
        "read_token_file",
        lambda _path: (_ for _ in ()).throw(AssertionError("no token read")),
    )
    options: dict[str, object] = {
        "username": "user@example.com",
        "password": "secret",
        "cameras": [{"serial": "BB1234567", "port": 8558, "verification_code": "THECODE"}],
        "decrypt_encrypted_video": True,
    }
    keys = supervisor_module.MediaKeyStore(
        tmp_path / "keys.json", tmp_path / "attempts.json"
    )
    supervisor = Supervisor(  # type: ignore[arg-type]
        BridgeConfig.from_options(options), _FakeTokens(), media_keys=keys
    )

    supervisor._start(supervisor._proxies[0])

    assert built == []
    assert keys.get("BB1234567") == "THECODE"


def test_telemetry_is_not_run_without_an_mqtt_host() -> None:
    supervisor = _supervisor()

    assert supervisor._telemetry is None


def test_telemetry_is_supervised_when_mqtt_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One telemetry process covers every camera: the push connection is per account."""
    captured: dict[str, list[str]] = {}

    def fake_popen(command: list[str]) -> _FakeProcess:
        captured["command"] = command
        return _FakeProcess()

    monkeypatch.setattr(supervisor_module.subprocess, "Popen", fake_popen)
    supervisor = _supervisor(mqtt_host="core-mosquitto")

    assert supervisor._telemetry is not None
    supervisor._start(supervisor._telemetry)

    command = captured["command"]
    assert command[command.index("-m") + 1] == "ezviz_stream_bridge.telemetry"
    # Every camera is passed, because the status poll walks the same list.
    assert command[command.index("--serial") + 1] == "BB1234567"
    assert command[command.index("--mqtt-host") + 1] == "core-mosquitto"
    # The file that remembers which serials were published: it is what lets the
    # next start retire the discovery of a camera the options removed.
    published = Path(command[command.index("--published-serials-file") + 1])
    assert published.name == "ezviz_published_serials.json"
    assert published.parent == supervisor._tokens.path.parent


def test_telemetry_credentials_travel_as_a_file_not_a_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The broker password opens the very topics that control the camera; a
    command-line flag is world-readable in the process table for the life of the
    process. The session token and the media keys already travel as files for
    exactly that reason -- the broker credential gets the same road."""
    captured: dict[str, list[str]] = {}

    def fake_popen(command: list[str]) -> _FakeProcess:
        captured["command"] = command
        return _FakeProcess()

    monkeypatch.setattr(supervisor_module.subprocess, "Popen", fake_popen)
    supervisor = _supervisor(
        mqtt_host="core-mosquitto",
        mqtt_username="bridge",
        mqtt_password="broker-secret",  # noqa: S106 - a fixture value, not a credential
    )
    supervisor._start(supervisor._telemetry)

    command = captured["command"]
    # The password itself must not appear anywhere on the command line.
    assert "broker-secret" not in command
    assert "--mqtt-credentials-file" in command
    assert "--mqtt-username" not in command


def test_telemetry_credentials_file_is_owner_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The broker password authorizes the very topics that command the camera;
    its file gets the same discipline the token and the media keys already
    live by -- owner-only at the open, atomic rename -- never the umask's
    0644."""
    credentials = tmp_path / "mqtt_credentials.json"

    def fake_popen(command: list[str]) -> _FakeProcess:
        return _FakeProcess()

    monkeypatch.setattr(supervisor_module.subprocess, "Popen", fake_popen)
    supervisor = _supervisor(
        mqtt_host="core-mosquitto",
        mqtt_username="bridge",
        mqtt_password="broker-secret",  # noqa: S106 - a fixture value, not a credential
    )
    # The credentials ride with the token file's directory; the test's token
    # store is a fake with a relative path, so point the instance at the tmp
    # directory the way a real --token-file would.
    monkeypatch.setattr(supervisor, "_mqtt_credentials", credentials)
    supervisor._start(supervisor._telemetry)

    mode = stat.S_IMODE(credentials.stat().st_mode)
    assert mode == 0o600


def test_a_fatal_login_stops_the_pass_instead_of_one_login_per_camera() -> None:
    """Regression: a rejected account used to be asked again for every camera.

    The pass that decided the login is fatal kept walking its list, and each
    remaining camera spent another full login on an account the first one had
    already said is unusable -- the exact spend the credentials policy forbids.
    """

    class RejectingTokens(_FakeTokens):
        calls = 0

        def ensure(self, *, force: bool = False) -> None:
            type(self).calls += 1
            raise CredentialsRejectedError("the cloud refused the configured credentials")

    options: dict[str, object] = {
        "username": "user@example.com",
        "password": "secret",
        "region": "apiieu.ezvizlife.com",
        "cameras": [
            {"serial": "BB1234567", "port": 8558},
            {"serial": "CC7654321", "port": 8559},
        ],
    }
    config = BridgeConfig.from_options(options)
    supervisor = Supervisor(config, RejectingTokens())  # type: ignore[arg-type]

    supervisor._reconcile()

    assert RejectingTokens.calls == 1
    assert supervisor._fatal
    assert supervisor._stopping


@pytest.mark.parametrize("enabled", [False, True])
def test_the_lan_preference_reaches_the_proxy_command(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    """`prefer_lan` is per camera, and the flag follows the camera it belongs to."""
    captured: dict[str, list[str]] = {}

    def fake_popen(command: list[str]) -> _FakeProcess:
        captured["command"] = command
        return _FakeProcess()

    monkeypatch.setattr(supervisor_module.subprocess, "Popen", fake_popen)
    options: dict[str, object] = {
        "username": "user@example.com",
        "password": "secret",
        "region": "apiieu.ezvizlife.com",
        "cameras": [
            {"serial": "BB1234567", "port": 8558, "prefer_lan": enabled},
            {"serial": "CC7654321", "port": 8559},
        ],
        "log_level": "info",
    }
    supervisor = Supervisor(BridgeConfig.from_options(options), _FakeTokens())  # type: ignore[arg-type]
    supervisor._start(supervisor._proxies[0])

    command = captured["command"]
    assert ("--prefer-lan" in command) is enabled
    # The other camera's flag is decided by its own entry, never by its neighbour.
    assert command.count("--prefer-lan") <= 1


def test_a_verification_code_tells_the_proxy_the_command_port_uses_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The command-port login wants the camera's verification code, not a cloud key.

    The proxy learns that the media key it holds IS that code as a presence flag: the
    code itself stays in the media-key file and never reaches the command line.
    """
    captured: dict[str, list[str]] = {}

    def fake_popen(command: list[str]) -> _FakeProcess:
        captured["command"] = command
        return _FakeProcess()

    monkeypatch.setattr(supervisor_module.subprocess, "Popen", fake_popen)
    options: dict[str, object] = {
        "username": "user@example.com",
        "password": "secret",
        "region": "apiieu.ezvizlife.com",
        "cameras": [
            {
                "serial": "BB1234567",
                "port": 8558,
                "prefer_lan": True,
                "verification_code": "ZZYYXX",
            },
            {"serial": "CC7654321", "port": 8559, "prefer_lan": True},
        ],
        "log_level": "info",
    }
    supervisor = Supervisor(BridgeConfig.from_options(options), _FakeTokens())  # type: ignore[arg-type]
    supervisor._start(supervisor._proxies[0])
    with_code = captured["command"]
    supervisor._start(supervisor._proxies[1])
    without_code = captured["command"]

    assert "--verification-code-in-use" in with_code
    assert "--verification-code-in-use" not in without_code
    assert "ZZYYXX" not in with_code


class _TmpTokens:
    """The supervisor only reads `.path` and calls `.ensure()`; files land in tmp."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def ensure(self, *, force: bool = False) -> None:
        self.last_force = force


def _supervisor_at(tmp_path: Path, **options: object) -> Supervisor:
    """A supervisor whose satellite files land in tmp_path, never in the cwd."""
    base: dict[str, object] = {
        "username": "user@example.com",
        "password": "secret",
        "region": "apiieu.ezvizlife.com",
        "cameras": [{"serial": "BB1234567", "port": 8558}],
    }
    base.update(options)
    config = BridgeConfig.from_options(base)
    return Supervisor(config, _TmpTokens(tmp_path / "ezviz_token.json"))  # type: ignore[arg-type]


def test_the_reboot_token_travels_as_a_file_not_a_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The secret stays out of the process table, the same rule as every other
    credential; the proxy gets the path only."""
    captured: dict[str, list[str]] = {}

    def fake_popen(command: list[str]) -> _FakeProcess:
        captured["command"] = command
        return _FakeProcess()

    monkeypatch.setattr(supervisor_module.subprocess, "Popen", fake_popen)
    supervisor = _supervisor_at(tmp_path, reboot_token="s3cret")  # noqa: S106 - a fixture value
    supervisor._start(supervisor._proxies[0])

    command = captured["command"]
    assert "--reboot-token-file" in command
    assert "s3cret" not in command
    token_file = tmp_path / "ezviz_reboot_token.json"
    assert json.loads(token_file.read_text(encoding="utf-8")) == {"token": "s3cret"}
    assert stat.S_IMODE(token_file.stat().st_mode) == 0o600


def test_clearing_the_reboot_token_removes_the_file_and_the_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A reboot credential on disk that nothing uses is a credential waiting to
    be read -- same rule as the MQTT credentials file."""
    captured: dict[str, list[str]] = {}

    def fake_popen(command: list[str]) -> _FakeProcess:
        captured["command"] = command
        return _FakeProcess()

    monkeypatch.setattr(supervisor_module.subprocess, "Popen", fake_popen)
    with_token = _supervisor_at(tmp_path, reboot_token="s3cret")  # noqa: S106 - a fixture value
    with_token._start(with_token._proxies[0])
    token_file = tmp_path / "ezviz_reboot_token.json"
    assert token_file.exists()

    without = _supervisor_at(tmp_path)
    without._start(without._proxies[0])
    assert not token_file.exists()
    assert "--reboot-token-file" not in captured["command"]


def test_the_mqtt_tls_flag_reaches_the_telemetry_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, list[str]] = {}

    def fake_popen(command: list[str]) -> _FakeProcess:
        captured["command"] = command
        return _FakeProcess()

    monkeypatch.setattr(supervisor_module.subprocess, "Popen", fake_popen)
    supervisor = _supervisor_at(tmp_path, mqtt_host="core-mosquitto", mqtt_tls=True)
    supervisor._start(supervisor._telemetry)  # type: ignore[arg-type]
    assert "--mqtt-tls" in captured["command"]

    plain = _supervisor_at(tmp_path, mqtt_host="core-mosquitto")
    plain._start(plain._telemetry)  # type: ignore[arg-type]
    assert "--mqtt-tls" not in captured["command"]


class _FakeResponse:
    status = 200

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False


class _TerminatingProcess(_FakeProcess):
    def __init__(self) -> None:
        self.terminated = False

    def terminate(self) -> None:
        self.terminated = True


def test_a_wedged_proxy_is_restarted_after_repeated_failed_probes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Liveness alone never restarts a proxy that is alive but not serving:
    three failed /status probes terminate it, and the ordinary exit accounting
    brings it back through the backoff."""
    caplog.set_level(logging.ERROR)
    process = _TerminatingProcess()
    monkeypatch.setattr(supervisor_module.subprocess, "Popen", lambda command: process)

    def failing_urlopen(url: str, timeout: float | None = None) -> _FakeResponse:
        raise OSError("connection refused")

    supervisor = _supervisor_at(tmp_path)
    supervisor._urlopen = failing_urlopen  # type: ignore[assignment]
    clock = [0.0]
    supervisor._now = lambda: clock[0]
    proxy = supervisor._proxies[0]
    supervisor._start(proxy)

    for step in range(1, 4):
        clock[0] = 61.0 * step
        supervisor._reconcile()

    assert process.terminated
    assert any("health probes" in record.getMessage() for record in caplog.records)


def test_a_healthy_proxy_is_left_alone_and_the_probe_interval_is_respected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    process = _TerminatingProcess()
    monkeypatch.setattr(supervisor_module.subprocess, "Popen", lambda command: process)
    probes: list[str] = []

    def healthy_urlopen(url: str, timeout: float | None = None) -> _FakeResponse:
        probes.append(url)
        return _FakeResponse()

    supervisor = _supervisor_at(tmp_path)
    supervisor._urlopen = healthy_urlopen  # type: ignore[assignment]
    clock = [0.0]
    supervisor._now = lambda: clock[0]
    proxy = supervisor._proxies[0]
    supervisor._start(proxy)

    clock[0] = 61.0
    supervisor._reconcile()
    clock[0] = 62.0  # inside the interval: no second probe
    supervisor._reconcile()
    clock[0] = 122.0
    supervisor._reconcile()

    assert len(probes) == 2
    assert all(url.endswith(":8558/status") for url in probes)
    assert not process.terminated
    assert proxy.health_failures == 0

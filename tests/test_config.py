"""Tests for turning add-on options into a configuration."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from ezviz_stream_bridge.config import (
    DEFAULT_REGION,
    FIRST_PORT,
    BridgeConfig,
    CameraConfigError,
    ConfigError,
    load_options,
)


def _options(**overrides: object) -> dict[str, object]:
    options: dict[str, object] = {
        "username": "user@example.com",
        "password": "secret",
        "cameras": [{"serial": "BB1234567"}],
    }
    options.update(overrides)
    return options


def test_defaults_are_filled_in() -> None:
    config = BridgeConfig.from_options(_options())

    assert config.region == DEFAULT_REGION
    assert config.log_level == "info"
    assert len(config.cameras) == 1
    assert config.cameras[0].serial == "BB1234567"
    assert config.cameras[0].port == FIRST_PORT
    assert config.cameras[0].path == "/BB1234567.ts"
    assert config.log_ffmpeg_stderr is False


def test_an_unknown_log_level_warns_and_falls_back_to_info(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A typo'd level used to fall back to info silently; now the log says it did."""
    with caplog.at_level(logging.WARNING):
        config = BridgeConfig.from_options(_options(log_level="debuf"))

    assert config.log_level == "info"
    assert any("debuf" in record.getMessage() for record in caplog.records)


def test_a_padded_log_level_is_accepted_without_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """level_for strips, so from_options has to strip too or the two disagree."""
    with caplog.at_level(logging.WARNING):
        config = BridgeConfig.from_options(_options(log_level=" debug "))

    assert config.log_level == "debug"
    assert not any("log_level" in record.getMessage() for record in caplog.records)


def test_log_ffmpeg_stderr_is_read_when_set() -> None:
    config = BridgeConfig.from_options(_options(log_ffmpeg_stderr=True))

    assert config.log_ffmpeg_stderr is True


def test_log_ffmpeg_stderr_text_false_is_not_true() -> None:
    # A hand-written options.json can carry the string. `bool("false")` is True, which
    # is the trap this parsing exists to avoid.
    config = BridgeConfig.from_options(_options(log_ffmpeg_stderr="false"))

    assert config.log_ffmpeg_stderr is False


def test_ports_are_assigned_in_order_when_omitted() -> None:
    config = BridgeConfig.from_options(
        _options(cameras=[{"serial": "AAA111"}, {"serial": "BBB222"}])
    )

    assert [camera.port for camera in config.cameras] == [FIRST_PORT, FIRST_PORT + 1]


def test_serial_is_normalised_to_uppercase() -> None:
    config = BridgeConfig.from_options(_options(cameras=[{"serial": " bb1234567 "}]))

    assert config.cameras[0].serial == "BB1234567"


def test_doorbell_compound_serial_is_accepted() -> None:
    # Doorbell kits pair a chime and a camera under one hyphenated serial, and the
    # account API returns it in exactly that shape -- refusing the hyphen refused
    # the camera. The digits requirement is what still tells it from a code.
    config = BridgeConfig.from_options(
        _options(cameras=[{"serial": " bk2099082-bk2096757 "}])
    )

    assert config.cameras[0].serial == "BK2099082-BK2096757"


@pytest.mark.parametrize("missing", ["username", "password"])
def test_credentials_are_required(missing: str) -> None:
    with pytest.raises(ConfigError, match="required"):
        BridgeConfig.from_options(_options(**{missing: ""}))


def test_at_least_one_camera_is_required() -> None:
    with pytest.raises(ConfigError, match="at least one camera"):
        BridgeConfig.from_options(_options(cameras=[]))


def test_verification_code_pasted_as_serial_is_rejected() -> None:
    # The 6-letter verification code is the thing users reach for first, and it is not
    # a serial. Caught here it is one clear message instead of an opaque cloud error.
    with pytest.raises(ConfigError, match="does not look like a serial"):
        BridgeConfig.from_options(_options(cameras=[{"serial": "WTT-NZU"}]))


def test_duplicate_serials_are_rejected() -> None:
    with pytest.raises(ConfigError, match="more than once"):
        BridgeConfig.from_options(
            _options(cameras=[{"serial": "AAA111"}, {"serial": "AAA111"}])
        )


def test_duplicate_ports_are_rejected() -> None:
    with pytest.raises(ConfigError, match="same port"):
        BridgeConfig.from_options(
            _options(
                cameras=[
                    {"serial": "AAA111", "port": FIRST_PORT},
                    {"serial": "BBB222", "port": FIRST_PORT},
                ]
            )
        )


def test_port_outside_the_declared_range_is_rejected() -> None:
    with pytest.raises(ConfigError, match="outside"):
        BridgeConfig.from_options(
            _options(cameras=[{"serial": "AAA111", "port": 9999}])
        )


def test_non_numeric_port_is_rejected() -> None:
    with pytest.raises(ConfigError, match="not a number"):
        BridgeConfig.from_options(
            _options(cameras=[{"serial": "AAA111", "port": "eight"}])
        )


def test_missing_options_file_is_reported_clearly(tmp_path) -> None:
    with pytest.raises(ConfigError, match="does not exist"):
        load_options(tmp_path / "absent.json")


def test_broken_options_file_is_reported_clearly(tmp_path) -> None:
    path = tmp_path / "options.json"
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(ConfigError, match="not valid JSON"):
        load_options(path)


def test_round_trip_through_a_file(tmp_path) -> None:
    path = tmp_path / "options.json"
    path.write_text(json.dumps(_options(region="apius.ezvizlife.com")), encoding="utf-8")

    config = BridgeConfig.from_options(load_options(path))

    assert config.region == "apius.ezvizlife.com"


def test_the_audio_window_is_unset_by_default() -> None:
    # None and not a number: the proxy owns the default, and an add-on that passes nothing has
    # to leave it owning it, or the number would live in two places.
    assert BridgeConfig.from_options(_options()).audio_window is None


@pytest.mark.parametrize("value", [1.5, "2.5", 0])
def test_the_audio_window_is_read_when_set(value: object) -> None:
    config = BridgeConfig.from_options(_options(audio_window=value))

    assert config.audio_window == float(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", ["", None, "  "])
def test_an_empty_audio_window_means_unset(value: object) -> None:
    assert BridgeConfig.from_options(_options(audio_window=value)).audio_window is None


@pytest.mark.parametrize("value", [-1, "not a number", "2s", "nan", "inf"])
def test_a_bad_audio_window_names_the_option(value: object) -> None:
    with pytest.raises(ConfigError, match="audio_window"):
        BridgeConfig.from_options(_options(audio_window=value))


# -- optional proxy durations exposed by the add-on -----------------------------------------------

DURATION_OPTIONS = ("first_video_timeout", "timeout_cooldown", "max_stream_duration")


@pytest.mark.parametrize("option", DURATION_OPTIONS)
def test_a_wait_is_unset_unless_the_option_is_given(option: str) -> None:
    """Unset, the proxy's own default applies: the add-on declares these optional precisely so
    that the number has one home."""
    assert getattr(BridgeConfig.from_options(_options()), option) is None
    assert getattr(BridgeConfig.from_options(_options(**{option: ""})), option) is None


@pytest.mark.parametrize("option", DURATION_OPTIONS)
@pytest.mark.parametrize("value", [0, 12.5, "40"])
def test_a_wait_is_read_when_set(option: str, value: object) -> None:
    config = BridgeConfig.from_options(_options(**{option: value}))

    assert getattr(config, option) == float(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("option", DURATION_OPTIONS)
@pytest.mark.parametrize("value", [-1, "soon", "nan", "inf"])
def test_a_bad_wait_names_its_option(option: str, value: object) -> None:
    with pytest.raises(ConfigError, match=option):
        BridgeConfig.from_options(_options(**{option: value}))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        ("  ", None),
        (True, True),
        (False, False),
        ("true", True),
        ("false", False),
        ("yes", True),
        ("off", False),
        (1, True),
        (0, False),
    ],
)
def test_decrypt_encrypted_video_reads_an_optional_boolean(
    raw: object, expected: bool | None
) -> None:
    """The option is tri-state: unset means the proxy's own default, which is off.

    A missing option must not become on, and a hand-written options.json must not
    either -- None and the empty string are the two spellings of "not set".
    """
    options = _options()
    options["decrypt_encrypted_video"] = raw
    config = BridgeConfig.from_options(options)

    assert config.decrypt_encrypted_video is expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, ""),
        ("", ""),
        ("  ", ""),
        ("123456", "123456"),
        (" 123456 ", "123456"),
        (123456, "123456"),
    ],
)
def test_media_key_code_reads_a_trimmed_string(raw: object, expected: str) -> None:
    """The elevation code arrives as whatever YAML made of it; a number is still a code."""
    options = _options()
    options["media_key_code"] = raw
    config = BridgeConfig.from_options(options)

    assert config.media_key_code == expected


def test_a_camera_verification_code_is_read_stripped() -> None:
    config = BridgeConfig.from_options(
        _options(cameras=[{"serial": "BB1234567", "verification_code": "  ab12  "}])
    )

    assert config.cameras[0].verification_code == "ab12"


def test_a_camera_without_a_verification_code_defaults_to_empty() -> None:
    config = BridgeConfig.from_options(_options(cameras=[{"serial": "BB1234567"}]))

    assert config.cameras[0].verification_code == ""


def test_a_null_port_is_the_default_by_position() -> None:
    """Home Assistant writes an optional field left empty as null, not as absent.

    The UI for `port: int?` submits None when the field is untouched, and the
    default-by-position was only reachable through an absent key: a null used to
    fail as "port None is not a number" on a field the user never typed in.
    """
    config = BridgeConfig.from_options(_options(cameras=[{"serial": "BB1234567", "port": None}]))

    assert config.cameras[0].port == FIRST_PORT


def test_camera_problems_are_their_own_error_type() -> None:
    """The camera-list hint only runs for camera problems; nothing else pays a login."""
    with pytest.raises(CameraConfigError):
        BridgeConfig.from_options(_options(cameras=[]))
    with pytest.raises(CameraConfigError):
        BridgeConfig.from_options(_options(cameras=[{"serial": "!!", "port": FIRST_PORT}]))
    # A non-camera problem is a plain ConfigError: no account listing is spent on it.
    with pytest.raises(ConfigError) as caught:
        BridgeConfig.from_options(_options(audio_window="not a number"))
    assert not isinstance(caught.value, CameraConfigError)


def test_telemetry_defaults_to_off_and_documented_defaults() -> None:
    config = BridgeConfig.from_options(_options())

    assert config.mqtt_host == ""
    assert config.mqtt_port == 1883
    assert config.mqtt_username == ""
    assert config.mqtt_password == ""
    assert config.mqtt_discovery_prefix == "homeassistant"
    # Thirty, not the alarm window's sixty: a poll at exactly the window's
    # length misses every alarm its own latency pushes past the window.
    assert config.telemetry_poll_interval == 30.0
    assert config.motion_off_delay == 60.0


def test_mqtt_options_are_read_when_set() -> None:
    config = BridgeConfig.from_options(
        _options(
            mqtt_host="core-mosquitto",
            mqtt_port=1884,
            mqtt_username="bridge",
            # A fixture value, not a credential: the assertion below only checks
            # that the option survives the round trip.
            mqtt_password="broker-secret",  # noqa: S106
            mqtt_discovery_prefix="hassistant",
            telemetry_poll_interval=120,
            motion_off_delay=45,
        )
    )

    assert config.mqtt_host == "core-mosquitto"
    assert config.mqtt_port == 1884
    assert config.mqtt_username == "bridge"
    assert config.mqtt_password == "broker-secret"  # noqa: S105 - a fixture value
    assert config.mqtt_discovery_prefix == "hassistant"
    assert config.telemetry_poll_interval == 120.0
    assert config.motion_off_delay == 45.0


def test_mqtt_host_is_stripped_of_spaces() -> None:
    config = BridgeConfig.from_options(_options(mqtt_host="  core-mosquitto  "))

    assert config.mqtt_host == "core-mosquitto"


@pytest.mark.parametrize("port", [0, -1, 65536, "not-a-port"])
def test_an_unusable_mqtt_port_is_rejected(port: object) -> None:
    with pytest.raises(ConfigError, match="mqtt_port"):
        BridgeConfig.from_options(_options(mqtt_host="core-mosquitto", mqtt_port=port))


@pytest.mark.parametrize("value", [0, -5, "soon"])
def test_a_bad_telemetry_poll_interval_is_rejected(value: object) -> None:
    with pytest.raises(ConfigError, match="telemetry_poll_interval"):
        BridgeConfig.from_options(
            _options(mqtt_host="core-mosquitto", telemetry_poll_interval=value)
        )


@pytest.mark.parametrize("value", [0, -5, "soon"])
def test_a_bad_motion_off_delay_is_rejected(value: object) -> None:
    with pytest.raises(ConfigError, match="motion_off_delay"):
        BridgeConfig.from_options(_options(mqtt_host="core-mosquitto", motion_off_delay=value))


def test_a_non_ascii_serial_is_rejected() -> None:
    """Regression: isalnum() alone accepted the letters Python counts as letters.

    A serial like "ÄÖÜ1" passed validation and failed later as an opaque cloud
    error -- the outcome the check exists to prevent. Serials are ASCII.
    """
    with pytest.raises(CameraConfigError, match="does not look like a serial"):
        BridgeConfig.from_options(_options(cameras=[{"serial": "ÄÖÜ1"}]))


def test_the_password_never_appears_in_a_repr() -> None:
    """The config is one debug log line away from the file users are asked to paste."""
    config = BridgeConfig.from_options(_options(password="hunter2"))  # noqa: S106 - a fixture value

    assert "hunter2" not in repr(config)


def test_an_options_file_that_is_not_utf8_is_a_config_error_not_a_traceback(
    tmp_path: Path,
) -> None:
    """Regression: undecodable option bytes used to escape as UnicodeDecodeError.

    The file is documented as hand-editable; an editor that saved it in the
    wrong encoding is a mistake to be named, not a stack trace.
    """
    path = tmp_path / "options.json"
    path.write_bytes(b"\xff\xfe{\x00}")

    with pytest.raises(ConfigError, match="not valid UTF-8"):
        load_options(path)


@pytest.mark.parametrize(
    "prefix",
    [
        "home assistant",  # a space splits nothing in MQTT; the topic is invalid
        "homeassistant/",  # a trailing slash doubles the separator
        "/homeassistant",  # so does a leading one
        "homeassistant/#",  # a wildcard is a subscription's grammar, not a topic's
        "homeassistant/+",  # same
        "$homeassistant",  # $-prefixed topics are the broker's own
    ],
)
def test_an_mqtt_illegal_discovery_prefix_is_refused(prefix: str) -> None:
    """A typo'd prefix is a config error at load, not a telemetry that never discovers.

    A prefix with a space, a wildcard or a stray slash produces discovery topics
    that never match Home Assistant's subscription: every entity silently fails
    to appear, which reads as "telemetry broken" instead of "prefix typo'd".
    Multi-level prefixes stay legal -- Home Assistant's own prefix is
    configurable, and someone may have pointed it at a deeper topic.
    """
    with pytest.raises(ConfigError, match="discovery"):
        BridgeConfig.from_options(_options(mqtt_host="127.0.0.1", mqtt_discovery_prefix=prefix))


def test_a_multi_level_discovery_prefix_is_accepted() -> None:
    config = BridgeConfig.from_options(
        _options(mqtt_host="127.0.0.1", mqtt_discovery_prefix="home/assistant")
    )
    assert config.mqtt_discovery_prefix == "home/assistant"


def test_a_camera_can_prefer_its_lan_stream() -> None:
    config = BridgeConfig.from_options(
        _options(cameras=[{"serial": "BB1234567", "prefer_lan": True}])
    )

    assert config.cameras[0].prefer_lan is True


def test_a_camera_lan_preference_defaults_to_off() -> None:
    """Off by default: the cloud stream is the path every camera has always served.

    A null (the add-on UI writing an optional field left empty) and the string
    forms of false must all keep the cloud path, or an untouched option would
    silently change what a camera serves from.
    """
    for value in (None, False, "false", "0"):
        config = BridgeConfig.from_options(
            _options(cameras=[{"serial": "BB1234567", "prefer_lan": value}])
        )
        assert config.cameras[0].prefer_lan is False, value


def test_no_credential_field_appears_in_a_repr() -> None:
    """Every credential the config carries stays out of every repr.

    The password was protected first; the media-key code, the MFA code, the
    broker credentials, the reboot token and the camera's verification code (the
    media decryption key) are the same class of secret, and a repr is one debug
    log line away from the paste-me log.
    """
    config = BridgeConfig.from_options(
        _options(
            password="hunter2",  # noqa: S106 - a fixture value
            media_key_code="112233",
            mfa_code="445566",
            mqtt_username="broker-user",
            mqtt_password="broker-secret",  # noqa: S106 - a fixture value
            reboot_token="reboot-secret",  # noqa: S106 - a fixture value
            cameras=[{"serial": "BB1234567", "verification_code": "ABCDEF"}],
        )
    )
    for secret in (
        "hunter2",
        "112233",
        "445566",
        "broker-user",
        "broker-secret",
        "reboot-secret",
        "ABCDEF",
    ):
        assert secret not in repr(config)
        assert secret not in repr(config.cameras[0])


def test_mqtt_tls_is_off_by_default_and_read_when_set() -> None:
    assert BridgeConfig.from_options(_options()).mqtt_tls is False
    assert BridgeConfig.from_options(_options(mqtt_tls=True)).mqtt_tls is True
    assert BridgeConfig.from_options(_options(mqtt_tls="false")).mqtt_tls is False


def test_the_reboot_token_is_read_stripped_and_empty_by_default() -> None:
    assert BridgeConfig.from_options(_options()).reboot_token == ""
    config = BridgeConfig.from_options(_options(reboot_token="  s3cret  "))  # noqa: S106 - a fixture value
    assert config.reboot_token == "s3cret"  # noqa: S105 - a fixture value


def test_a_broker_password_without_a_username_is_rejected() -> None:
    """The telemetry only authenticates when a username is present, so the pair
    must arrive together -- otherwise the broker refuses a login whose
    credentials look correct."""
    with pytest.raises(ConfigError, match="mqtt_username"):
        BridgeConfig.from_options(_options(mqtt_password="broker-secret"))  # noqa: S106 - a fixture value


@pytest.mark.parametrize("port", [True, False, 1883.9])
def test_a_port_that_is_not_a_whole_number_is_rejected(port: object) -> None:
    """int(True) == 1 and int(1883.9) == 1883: both are typos, not ports."""
    with pytest.raises(ConfigError, match="mqtt_port"):
        BridgeConfig.from_options(_options(mqtt_port=port))


def test_a_remote_broker_with_credentials_and_no_tls_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    BridgeConfig.from_options(
        _options(mqtt_host="192.168.1.10", mqtt_username="u", mqtt_password="p")  # noqa: S106 - a fixture value
    )
    assert any("cleartext" in record.getMessage() for record in caplog.records)


def test_a_loopback_broker_with_credentials_and_no_tls_stays_quiet(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    BridgeConfig.from_options(
        _options(mqtt_host="localhost", mqtt_username="u", mqtt_password="p")  # noqa: S106 - a fixture value
    )
    assert not any("cleartext" in record.getMessage() for record in caplog.records)


def test_a_remote_broker_with_tls_stays_quiet(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)
    BridgeConfig.from_options(
        _options(
            mqtt_host="192.168.1.10", mqtt_username="u", mqtt_password="p", mqtt_tls=True  # noqa: S106 - a fixture value
        )
    )
    assert not any("cleartext" in record.getMessage() for record in caplog.records)


def test_a_custom_region_is_refused_without_the_opt_in() -> None:
    """CFG-03: a host outside EZVIZ's domain used to draw a warning and then
    fail at login as if the password were wrong. It is now an explicit opt-in,
    and the refusal names the option that grants it."""
    with pytest.raises(ConfigError, match="allow_custom_region"):
        BridgeConfig.from_options(_options(region="api.example.com"))


def test_a_custom_region_is_accepted_with_the_opt_in(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    config = BridgeConfig.from_options(
        _options(region="api.example.com", allow_custom_region=True)
    )
    assert config.region == "api.example.com"
    assert any("allow_custom_region" in r.getMessage() for r in caplog.records)


def test_an_ezviz_region_needs_no_opt_in() -> None:
    config = BridgeConfig.from_options(_options(region="apius.ezvizlife.com"))
    assert config.region == "apius.ezvizlife.com"

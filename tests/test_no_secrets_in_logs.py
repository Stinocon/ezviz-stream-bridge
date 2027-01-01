"""Tests that secret material never reaches the log or a repr.

The log is the one place users are asked to paste from, and a dataclass repr is
one debug line away from it. These drive the two paths that handle credentials --
building the configuration from the options, and a login refused over a malformed
code -- with distinctive sentinel values, and assert that no sentinel comes back
out, at DEBUG level where the most talkative logging already runs.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest

from ezviz_stream_bridge.config import DEFAULT_REGION, BridgeConfig
from ezviz_stream_bridge.token import MfaRequiredError, TokenStore

# One distinctive value per secret field: a single shared sentinel could hide a
# field being dropped from the options entirely, which would make the test pass
# for the wrong reason. None of them is a plain number, so the mfa_code one is
# also the malformed shape the second test needs.
SECRET_SENTINELS: dict[str, str] = {
    "password": "P4ssword-SENTINEL-a1",
    "media_key_code": "MediaKey-SENTINEL-b2",
    "mfa_code": "MfaCode-SENTINEL-c3",
    "mqtt_password": "MqttPass-SENTINEL-d4",
    "reboot_token": "RebootTok-SENTINEL-e5",
}
# The verification code lives on the camera, not the bridge: it is keyed per
# camera in the options, and travels on the camera's own dataclass.
VERIFICATION_CODE_SENTINEL = "VerifCode-SENTINEL-f6"

SECRET_PARAMS: list[tuple[str, str]] = [
    *sorted(SECRET_SENTINELS.items()),
    ("verification_code", VERIFICATION_CODE_SENTINEL),
]


def _sentinel_options() -> dict[str, Any]:
    """Options carrying every sentinel at once, shaped the way the add-on writes them."""
    options: dict[str, Any] = {
        "username": "user@example.com",
        "cameras": [
            {
                "serial": "BB1234567",
                "verification_code": VERIFICATION_CODE_SENTINEL,
            }
        ],
        # A broker password without a user is refused at load, so the user rides
        # along: the point here is the password reaching the config, not the guard.
        "mqtt_username": "broker-user",
        "mqtt_host": "core-mosquitto",
    }
    options.update(SECRET_SENTINELS)
    return options


@pytest.mark.parametrize(("field", "sentinel"), SECRET_PARAMS)
def test_a_secret_never_reaches_the_log_or_a_repr(
    field: str, sentinel: str, caplog: pytest.LogCaptureFixture
) -> None:
    """`from_options` may log about a secret's shape or absence, never its value,
    and neither dataclass may carry one into a repr."""
    caplog.set_level(logging.DEBUG)

    config = BridgeConfig.from_options(_sentinel_options())

    assert f"({field}='{sentinel}')" not in repr(config)  # noqa: S105 - a test sentinel
    assert sentinel not in repr(config)
    assert sentinel not in repr(config.cameras[0])
    assert sentinel not in caplog.text


def test_a_malformed_mfa_code_is_never_echoed_to_the_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The wrong code is authentication material too: the refusal names the option
    to fix, never the value that was in it. The client's login raises if it is
    ever reached -- a malformed code must be caught before any login is spent."""
    caplog.set_level(logging.DEBUG)
    code = "S3cretMfa-Code!"  # not the digits-only shape valid_mfa_code accepts

    class _ExplodingClient:
        def login(self, **kwargs: object) -> None:
            raise AssertionError("a malformed code must be caught before any login")

        def close_session(self) -> None:
            pass

    store = TokenStore(
        tmp_path / "ezviz_token.json",
        username="user@example.com",
        password=SECRET_SENTINELS["password"],
        region=DEFAULT_REGION,
        mfa_code=code,
    )

    with caplog.at_level(logging.DEBUG), pytest.raises(MfaRequiredError):
        store._login_with_client(_ExplodingClient())  # noqa: SLF001 - the guard is the test

    assert code not in caplog.text

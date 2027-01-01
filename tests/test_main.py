"""Tests for the entry point: argument parsing and the start-up decisions.

`main` is where a mistyped options file, a missing serial and a dead token all
arrive at once, and where the two login doors -- a stored token, a fresh login --
are chosen between for the camera-listing hint. These pin the exit codes, the log
lines a user is meant to read, and the rule that the hint never spends a fresh
login when a stored token would do. Everything is offline: every cloud-facing
class is replaced before `main` runs.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from ezviz_stream_bridge import __main__ as main_module
from ezviz_stream_bridge.__main__ import (
    DEFAULT_OPTIONS,
    DEFAULT_TOKEN,
    _client_for_listing,
    _parse_args,
    main,
)
from ezviz_stream_bridge.config import DEFAULT_REGION
from ezviz_stream_bridge.token import MfaRequiredError


def _options(**overrides: object) -> dict[str, object]:
    options: dict[str, object] = {
        "username": "user@example.com",
        "password": "secret",
        "cameras": [{"serial": "BB1234567"}],
    }
    options.update(overrides)
    return options


def _quiet_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep `main` from reconfiguring the root logger.

    `configure_logging` calls `basicConfig(force=True)`, which would strip the
    handler pytest's caplog installed; these tests assert on log records, so the
    real call is replaced with a no-op.
    """
    monkeypatch.setattr(main_module, "configure_logging", lambda _level: None)


class _FakeClient:
    """Stands in for `EzvizClient`: records how it was built and how it logged in."""

    built: list[_FakeClient] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.args = args
        self.kwargs = kwargs
        self.login_calls: list[dict[str, object]] = []
        _FakeClient.built.append(self)

    def login(self, **kwargs: object) -> None:
        self.login_calls.append(kwargs)

    def close_session(self) -> None:
        pass


@pytest.fixture()
def client_cls(monkeypatch: pytest.MonkeyPatch) -> type[_FakeClient]:
    """Install the fake client and start every test from an empty build log."""
    _FakeClient.built = []
    monkeypatch.setattr(main_module, "EzvizClient", _FakeClient)
    return _FakeClient


# -- argument parsing --------------------------------------------------------------------------


def test_the_defaults_are_the_add_on_paths() -> None:
    args = _parse_args([])

    assert args.options == DEFAULT_OPTIONS
    assert args.token_file == DEFAULT_TOKEN


def test_the_paths_can_be_pointed_elsewhere() -> None:
    # A developer runs this on a laptop, where /data does not exist; the flags are
    # how the smoke test in the README points the bridge at a scratch directory.
    args = _parse_args(["--options", "opts.json", "--token-file", "tok.json"])

    assert args.options == Path("opts.json")
    assert args.token_file == Path("tok.json")


def test_version_reports_the_package_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        _parse_args(["--version"])

    assert stopped.value.code == 0
    assert main_module.__version__ in capsys.readouterr().out


# -- the configuration error exits -------------------------------------------------------------


def test_a_missing_options_file_exits_1_with_a_clear_log(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _quiet_logging(monkeypatch)

    with caplog.at_level(logging.ERROR):
        code = main(["--options", str(tmp_path / "absent.json")])

    assert code == 1
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "Configuration problem" in message and "does not exist" in message
        for message in messages
    )


def test_a_broken_options_file_exits_1_with_a_clear_log(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _quiet_logging(monkeypatch)
    path = tmp_path / "options.json"
    path.write_text("{not json", encoding="utf-8")

    with caplog.at_level(logging.ERROR):
        code = main(["--options", str(path)])

    assert code == 1
    assert any("not valid JSON" in record.getMessage() for record in caplog.records)


def test_a_camera_error_exits_1_and_offers_to_list_the_cameras(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The serial is the one field a user cannot make up, so the hint is the point
    of this error path: the test pins that it runs, with the loaded options and the
    token file the run was given."""
    _quiet_logging(monkeypatch)
    hints: list[tuple[dict[str, Any], Path]] = []
    monkeypatch.setattr(
        main_module,
        "_log_available_cameras",
        lambda options, token_file: hints.append((options, token_file)),
    )
    options = _options(cameras=[{"serial": "WTT-NZU"}])
    options_path = tmp_path / "options.json"
    options_path.write_text(json.dumps(options), encoding="utf-8")
    token_file = tmp_path / "ezviz_token.json"

    with caplog.at_level(logging.ERROR):
        code = main(["--options", str(options_path), "--token-file", str(token_file)])

    assert code == 1
    assert hints == [(options, token_file)]


def test_a_non_camera_error_exits_1_without_the_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Listing cameras cannot help with a mistake the account is not involved in,
    and the hint can spend a login -- so it must not run for other ConfigErrors."""
    _quiet_logging(monkeypatch)
    hints: list[object] = []
    monkeypatch.setattr(
        main_module,
        "_log_available_cameras",
        lambda *_args: hints.append(_args),
    )
    options_path = tmp_path / "options.json"
    # Missing credentials: a plain ConfigError, not a camera one -- the account is
    # not involved in a mistake about which fields are filled in at all.
    options_path.write_text(json.dumps({"password": "secret"}), encoding="utf-8")

    assert main(["--options", str(options_path)]) == 1
    assert hints == []


def test_a_good_configuration_builds_the_token_store_and_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The happy path is the wiring: the options' credentials reach the token store,
    and the supervisor is run with the config and that store, once."""
    _quiet_logging(monkeypatch)
    stores: list[object] = []
    run_calls: list[tuple[object, object]] = []

    class _FakeTokenStore:
        def __init__(self, path: Path, **kwargs: object) -> None:
            self.path = path
            self.kwargs = kwargs
            stores.append(self)

    class _FakeSupervisor:
        def __init__(self, config: object, tokens: object) -> None:
            run_calls.append((config, tokens))

        def run(self) -> int:
            return 0

    monkeypatch.setattr(main_module, "TokenStore", _FakeTokenStore)
    monkeypatch.setattr(main_module, "Supervisor", _FakeSupervisor)
    options_path = tmp_path / "options.json"
    options_path.write_text(json.dumps(_options(mfa_code="012345")), encoding="utf-8")
    token_file = tmp_path / "ezviz_token.json"

    assert main(["--options", str(options_path), "--token-file", str(token_file)]) == 0

    store = stores[0]
    assert isinstance(store, _FakeTokenStore)
    assert store.path == token_file
    assert store.kwargs == {
        "username": "user@example.com",
        "password": "secret",
        "region": DEFAULT_REGION,
        "mfa_code": "012345",
    }
    config, tokens = run_calls[0]
    assert tokens is store
    assert isinstance(config, main_module.BridgeConfig)
    assert config.cameras[0].serial == "BB1234567"


# -- the client the camera-listing hint builds -------------------------------------------------


def test_a_stored_token_is_preferred_over_a_fresh_login(
    client_cls: type[_FakeClient],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A token needs no password and works even for accounts whose two-factor
    prompt blocks a new login; the hint must not spend a login it does not need."""
    token = {"session_id": "abc123", "feature_code": "a" * 32}
    monkeypatch.setattr(main_module, "read_token_file", lambda _path: token)

    client = _client_for_listing(_options(), tmp_path / "ezviz_token.json")

    assert client is not None
    (built,) = client_cls.built
    assert client is built
    assert built.args == ()
    assert built.kwargs == {
        "token": token,
        "url": DEFAULT_REGION,
        "feature_code": "a" * 32,
    }
    assert built.login_calls == []


def test_without_a_token_the_configured_credentials_are_used(
    client_cls: type[_FakeClient],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(main_module, "read_token_file", lambda _path: None)

    client = _client_for_listing(
        _options(region="apius.ezvizlife.com"), tmp_path / "ezviz_token.json"
    )

    assert client is not None
    (built,) = client_cls.built
    assert built.args == ("user@example.com", "secret", "apius.ezvizlife.com")
    # No code configured: a plain login, with no sms_code offered at all.
    assert built.login_calls == [{}]


@pytest.mark.parametrize(
    "options",
    [{}, {"username": "user@example.com"}, {"password": "secret"}],
)
def test_with_neither_token_nor_credentials_there_is_no_client(
    client_cls: type[_FakeClient],
    tmp_path: Path,
    options: dict[str, object],
) -> None:
    assert _client_for_listing(options, tmp_path / "ezviz_token.json") is None
    assert client_cls.built == []


def test_a_malformed_mfa_code_skips_the_hint_without_a_login(
    client_cls: type[_FakeClient],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A malformed code skips the hint rather than spending a plain login that
    would email the owner a fresh code; the client is built but never logs in."""
    monkeypatch.setattr(main_module, "read_token_file", lambda _path: None)

    client = _client_for_listing(
        _options(mfa_code="abc123"), tmp_path / "ezviz_token.json"
    )

    assert client is None
    (built,) = client_cls.built
    assert built.login_calls == []


def test_the_mfa_code_keeps_its_leading_zeros(
    client_cls: type[_FakeClient],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Regression guard for the shared shape rule: the code travels to the login
    as the string it is, zeros and all, exactly as the token store sends it."""
    monkeypatch.setattr(main_module, "read_token_file", lambda _path: None)

    client = _client_for_listing(
        _options(mfa_code="012345"), tmp_path / "ezviz_token.json"
    )

    assert client is not None
    (built,) = client_cls.built
    assert built.login_calls == [{"sms_code": "012345"}]


def test_a_malformed_code_raises_the_shared_error_shape() -> None:
    """The hint's refusal is the token store's own MfaRequiredError, so the two
    login doors cannot disagree about what a code is."""
    with pytest.raises(MfaRequiredError):
        main_module.valid_mfa_code("abc123")

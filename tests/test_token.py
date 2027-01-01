"""Tests for deciding whether a stored session is actually dead.

The distinction this pins down is the expensive one: every token wrongly declared dead
spends a real login, and EZVIZ rate-limits those. So a 500 from the cloud must not be
read as an expired session.
"""

from __future__ import annotations

import json
import logging
import os
import stat
from pathlib import Path

import pytest
from pyezvizapi.exceptions import (
    DeviceException,
    EzvizAuthTokenExpired,
    EzvizAuthVerificationCode,
    EzvizLoginError,
    HTTPError,
    PyEzvizError,
)

from ezviz_stream_bridge import token as token_module
from ezviz_stream_bridge.token import (
    _UNAUTHENTICATED_STATUS,
    CredentialsRejectedError,
    MfaRequiredError,
    TokenStore,
    UserActionRequiredError,
    _http_status,
    interprocess_lock,
    read_token_file,
    session_rejected,
    store_renewal,
    stored_feature_code,
    valid_mfa_code,
)


class _Response:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class _ResponseError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.response = _Response(status_code)


def test_status_is_found_on_the_exception_itself() -> None:
    assert _http_status(_ResponseError(401)) == 401


def test_status_is_found_on_the_cause() -> None:
    # This is the shape that matters in practice: pyezvizapi raises its own HTTPError
    # `from` the requests error, so the status is one link down the chain.
    wrapper = Exception("Could not get device infos")
    wrapper.__cause__ = _ResponseError(503)

    assert _http_status(wrapper) == 503


def test_status_is_found_several_links_down() -> None:
    inner = _ResponseError(403)
    middle = Exception("middle")
    middle.__cause__ = inner
    outer = Exception("outer")
    outer.__cause__ = middle

    assert _http_status(outer) == 403


def test_missing_status_is_reported_as_none() -> None:
    assert _http_status(Exception("no HTTP anywhere in here")) is None


def test_a_response_without_a_status_code_is_ignored() -> None:
    err = Exception("odd")
    err.response = object()  # type: ignore[attr-defined]

    assert _http_status(err) is None


def test_a_cycle_in_the_cause_chain_terminates() -> None:
    # Nothing in the library builds one, but __cause__ is writable and a loop here
    # would hang the supervisor's start path rather than fail it.
    first = Exception("first")
    second = Exception("second")
    first.__cause__ = second
    second.__cause__ = first

    assert _http_status(first) is None


@pytest.mark.parametrize("status", [401, 403])
def test_auth_statuses_mean_the_session_is_dead(status: int) -> None:
    assert status in _UNAUTHENTICATED_STATUS


@pytest.mark.parametrize("status", [400, 404, 429, 500, 502, 503])
def test_other_statuses_do_not_mean_the_session_is_dead(status: int) -> None:
    # 429 included deliberately: being rate-limited is the worst possible moment to
    # decide the answer is another login.
    assert status not in _UNAUTHENTICATED_STATUS


# -- the session the cloud stopped accepting ---------------------------------------------------
#
# A proxy holds the token, never the password, and pyezvizapi renews it in memory with the
# refresh session. When that renewal is refused, every new stream fails the same way, and only
# the supervisor can fix it. These pin which failures mean that, and which do not: reading a 500
# as an expired session would restart a proxy and cut every stream that was working.


def _raised_while_handling(handled: BaseException, raised: BaseException) -> BaseException:
    """`raised`, with `handled` as its implicit context -- the shape a `raise` inside an
    `except` block gives it, which is how pyezvizapi reports a renewal it cannot attempt."""
    try:
        try:
            raise handled
        except type(handled):
            raise raised  # noqa: B904 - the implicit context is the point
    except type(raised) as err:
        return err
    raise AssertionError("unreachable")


def _http_error(status: int) -> HTTPError:
    err = HTTPError("HTTP error")
    err.__cause__ = _ResponseError(status)
    return err


def test_a_refused_renewal_means_the_session_is_rejected() -> None:
    assert session_rejected(EzvizAuthTokenExpired("refresh session expired"))


@pytest.mark.parametrize("status", [401, 403])
def test_an_auth_status_after_the_retries_means_the_session_is_rejected(status: int) -> None:
    assert session_rejected(_http_error(status))


def test_a_login_the_proxy_cannot_do_means_the_session_is_rejected() -> None:
    """No refresh session in the token: pyezvizapi asks for a password while handling the 401,
    so the status is on the context, not the cause."""
    err = _raised_while_handling(
        _http_error(401), PyEzvizError("Login with account and password required")
    )

    assert err.__cause__ is None
    assert session_rejected(err)


@pytest.mark.parametrize("status", [400, 404, 429, 500, 502, 503])
def test_a_cloud_error_does_not_mean_the_session_is_rejected(status: int) -> None:
    assert not session_rejected(_http_error(status))


def test_a_camera_that_does_not_answer_does_not_mean_the_session_is_rejected() -> None:
    assert not session_rejected(DeviceException("camera timeout"))
    assert not session_rejected(PyEzvizError("Could not find VTM server for resource 1"))


def test_a_cloud_error_after_a_renewal_that_worked_is_not_read_as_a_rejection() -> None:
    """The retry after a successful renewal runs inside the 401 handler, so its own failure
    carries the old 401 two links down. Only the failure's own status counts."""
    inner_401 = _ResponseError(401)
    retry_500 = _raised_while_handling(inner_401, _ResponseError(500))
    wrapped = _raised_while_handling(retry_500, HTTPError("HTTP error"))
    wrapped.__cause__ = retry_500

    assert not session_rejected(wrapped)


# -- writing back a session the check itself renewed ------------------------------------------


class _Client:
    """Stands in for EzvizClient in TokenStore: one call, and the token it ends up holding."""

    renew_to: str | None = None
    fail_with: BaseException | None = None
    logins = 0
    login_codes: tuple[int | None, ...] = ()
    # What a login raises: separately for the plain one and the one with a code, so a
    # test can prove the code went straight in rather than through a refused plain login.
    plain_login_error: BaseException | None = None
    code_login_error: BaseException | None = None
    sessions_closed = 0
    # What the channel-99 migration saw, and what it answers with.
    channel99_calls: tuple[int | None, ...] = ()
    channel99_error: BaseException | None = None
    # What a successful login ends up holding: a migrated account's login
    # keeps the push profile, an unmigrated one never has one.
    login_token: dict | None = None
    # Every construction, with the installation identity it was given.
    constructions: tuple[dict, ...] = ()

    def __init__(
        self,
        *args: object,
        token: dict | None = None,
        url: str = "",
        feature_code: str | None = None,
    ) -> None:
        self._token = dict(token or {})
        type(self).constructions = (
            *type(self).constructions,
            {"args": args, "feature_code": feature_code},
        )

    def get_device_infos(self) -> dict:
        if type(self).fail_with is not None:
            raise type(self).fail_with
        if type(self).renew_to is not None:
            self._token["session_id"] = type(self).renew_to
        return {}

    def login(self, sms_code: int | None = None) -> None:
        type(self).logins += 1
        type(self).login_codes = (*type(self).login_codes, sms_code)
        error = type(self).plain_login_error if sms_code is None else type(self).code_login_error
        if error is not None:
            raise error
        self._token = dict(
            type(self).login_token or {"session_id": "from-login", "rf_session_id": "rf"}
        )

    def enable_channel99(self, sms_code: int | None = None) -> dict:
        type(self).channel99_calls = (*type(self).channel99_calls, sms_code)
        # The real one rewrites the client's token for the profile BEFORE its
        # own login: while that login runs (and when it fails) the client holds
        # a half-migrated token with its session nulled -- and the store must
        # not be the one to write it. The fake behaves the same, or the
        # migration-failure tests would pin the fake instead of the contract.
        self._token = {
            "push_profile": "android-channel99",
            "session_id": None,
            "rf_session_id": None,
        }
        if type(self).channel99_error is not None:
            raise type(self).channel99_error
        # Its own login succeeded: a fresh session under the new profile.
        migrated = dict(
            type(self).login_token or {"session_id": "from-login", "rf_session_id": "rf"}
        )
        migrated["push_profile"] = "android-channel99"
        self._token = migrated
        return dict(self._token)

    def close_session(self) -> None:
        type(self).sessions_closed += 1

    def export_token(self) -> dict:
        return dict(self._token)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> type[_Client]:
    class Client(_Client):
        pass

    monkeypatch.setattr(token_module, "EzvizClient", Client)
    return Client


def _store(path: Path, session_id: str = "old") -> TokenStore:
    path.write_text(json.dumps({"session_id": session_id, "rf_session_id": "rf"}))
    return TokenStore(path, username="user@example.com", password="secret", region="apiieu")  # noqa: S106 - a test credential


def test_a_session_renewed_during_the_check_is_written_back(
    tmp_path: Path, client: type[_Client]
) -> None:
    client.renew_to = "renewed"
    store = _store(tmp_path / "ezviz_token.json")

    store.ensure()

    assert json.loads(store.path.read_text())["session_id"] == "renewed"
    assert client.logins == 0
    # The check built a client for its one cloud call; its session does not linger.
    assert client.sessions_closed == 1


def test_a_session_that_still_works_is_left_as_it_is(
    tmp_path: Path, client: type[_Client]
) -> None:
    store = _store(tmp_path / "ezviz_token.json")
    before = store.path.read_text()

    store.ensure()

    assert store.path.read_text() == before
    assert client.logins == 0


def test_a_refused_renewal_without_a_refresh_session_leads_to_a_login(
    tmp_path: Path, client: type[_Client]
) -> None:
    """Before this, the check read "Login with account and password required" as a network
    blip and kept the token: every proxy started on it would then fail, forever."""
    client.fail_with = _raised_while_handling(
        _http_error(401), PyEzvizError("Login with account and password required")
    )
    store = _store(tmp_path / "ezviz_token.json")

    store.ensure()

    assert client.logins == 1
    assert json.loads(store.path.read_text())["session_id"] == "from-login"


def test_a_cloud_error_during_the_check_keeps_the_token(
    tmp_path: Path, client: type[_Client]
) -> None:
    client.fail_with = _http_error(502)
    store = _store(tmp_path / "ezviz_token.json")

    store.ensure()

    assert client.logins == 0
    assert json.loads(store.path.read_text())["session_id"] == "old"


def test_the_written_token_file_is_owner_only(tmp_path: Path, client: type[_Client]) -> None:
    """The token is a bearer credential for the whole account.

    It has to be created with owner-only permissions from the first byte, not written
    with the umask's defaults and chmod'ed a moment later.
    """
    client.renew_to = "renewed"
    store = _store(tmp_path / "ezviz_token.json")

    store.ensure()

    assert json.loads(store.path.read_text())["session_id"] == "renewed"
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600


def test_the_token_tmp_file_is_owner_only_at_creation_not_only_after_chmod(
    tmp_path: Path, client: type[_Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mode has to be right at the open, not just after the trailing chmod.

    Spying on chmod catches the moment: the file must already be 0o600 when chmod runs,
    which is what makes the window between write and chmod harmless.
    """
    client.renew_to = "renewed"
    store = _store(tmp_path / "ezviz_token.json")
    seen: dict[str, int] = {}
    real_chmod = os.chmod

    def spy(path: object, mode: int, **kwargs: object) -> None:
        seen["at_chmod"] = stat.S_IMODE(os.stat(path).st_mode)  # type: ignore[arg-type]
        real_chmod(path, mode, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "chmod", spy)

    store.ensure()

    assert seen["at_chmod"] == 0o600


# -- two-factor accounts ------------------------------------------------------------------------


def _mfa_store(path: Path, *, mfa_code: str = "") -> TokenStore:
    return TokenStore(
        path,
        username="user@example.com",
        password="secret",  # noqa: S106 - a test credential
        region="apiieu",
        mfa_code=mfa_code,
    )


def _dead_token(path: Path) -> None:
    """A stored token the check refuses, so `ensure()` reaches the login."""
    path.write_text(json.dumps({"session_id": "old", "rf_session_id": "rf"}))


def test_an_account_that_asks_for_a_code_with_none_configured_names_the_option(
    tmp_path: Path, client: type[_Client]
) -> None:
    """Before this, the message sent the user to turn two-factor off. The option is the way."""
    client.fail_with = EzvizAuthTokenExpired()
    client.plain_login_error = EzvizAuthVerificationCode("MFA enabled on account.")
    store = _mfa_store(tmp_path / "ezviz_token.json")
    _dead_token(store.path)

    with pytest.raises(MfaRequiredError, match="mfa_code"):
        store.ensure()

    assert client.login_codes == (None,)


def test_a_configured_code_goes_straight_into_the_login(
    tmp_path: Path, client: type[_Client]
) -> None:
    """A plain login first would make the cloud email a fresh code -- and a fresh code can
    retire the one the user is holding. The code must be the first and only attempt."""
    client.fail_with = EzvizAuthTokenExpired()
    client.plain_login_error = EzvizAuthVerificationCode("MFA enabled on account.")
    store = _mfa_store(tmp_path / "ezviz_token.json", mfa_code="123456")
    _dead_token(store.path)

    store.ensure()

    assert client.login_codes == ("123456",)
    assert json.loads(store.path.read_text())["session_id"] == "from-login"


def test_a_refused_code_names_the_option_and_the_way_out(
    tmp_path: Path, client: type[_Client]
) -> None:
    """pyezvizapi 2.x answers a wrong or expired code with the same exception
    as a missing one, and only the `reason` tells them apart -- the message
    must too, because retrying a refused code cannot work while waiting for a
    new one can."""
    client.fail_with = EzvizAuthTokenExpired()
    client.code_login_error = EzvizAuthVerificationCode(
        "The MFA code is incorrect.", reason="verification_incorrect", code=1011
    )
    store = _mfa_store(tmp_path / "ezviz_token.json", mfa_code="123456")
    _dead_token(store.path)

    with pytest.raises(MfaRequiredError, match="was refused.*Clear the"):
        store.ensure()


def test_a_code_that_is_not_the_number_from_the_email_is_named(
    tmp_path: Path, client: type[_Client]
) -> None:
    client.fail_with = EzvizAuthTokenExpired()
    store = _mfa_store(tmp_path / "ezviz_token.json", mfa_code="abc")
    _dead_token(store.path)

    with pytest.raises(MfaRequiredError, match="not the number"):
        store.ensure()

    assert client.logins == 0


def test_a_leftover_code_is_sent_but_does_not_block_the_login(
    tmp_path: Path, client: type[_Client]
) -> None:
    """The store cannot know whether the account asks for a code before logging in, so a
    configured code always goes in. When the cloud accepts it anyway -- the option was
    left over, the account never asked -- the login simply succeeds."""
    client.fail_with = EzvizAuthTokenExpired()
    store = _mfa_store(tmp_path / "ezviz_token.json", mfa_code="123456")
    _dead_token(store.path)

    store.ensure()

    assert client.login_codes == ("123456",)
    assert json.loads(store.path.read_text())["session_id"] == "from-login"


@pytest.mark.parametrize(
    ("refusal", "match"),
    [
        (
            EzvizLoginError("Incorrect Password.", reason="incorrect_password", code=1014),
            "refused the configured credentials",
        ),
        (
            EzvizLoginError("Incorrect Username.", reason="incorrect_username", code=1013),
            "does not know the configured username",
        ),
        (
            EzvizLoginError(
                "Login temporarily locked; wait before retrying.",
                reason="account_locked",
                code=1400,
                lock_minutes=15,
            ),
            "temporarily locked.*about 15 minutes",
        ),
    ],
)
def test_a_refused_credential_stops_the_addon_instead_of_retrying(
    tmp_path: Path, client: type[_Client], refusal: EzvizLoginError, match: str
) -> None:
    """A wrong password or a locked account does not become right by waiting.

    The retry loop used to spend one login per backoff step on it -- the very
    rate-limiting the token store warns about, and a path that can deepen an
    account lock. These stop the add-on, like a missing verification code does.
    2.x carries the meaning as `reason` instead of a sentence to match on, and
    the lock says how long in `lock_minutes`.
    """
    client.fail_with = EzvizAuthTokenExpired()
    client.plain_login_error = refusal
    store = _mfa_store(tmp_path / "ezviz_token.json")
    _dead_token(store.path)

    with pytest.raises(CredentialsRejectedError, match=match) as caught:
        store.ensure()

    # The supervisor stops on the shared base, not on each subtype by name.
    assert isinstance(caught.value, UserActionRequiredError)
    assert client.logins == 1


@pytest.mark.parametrize(
    "reason",
    [
        "verification_attempts_exceeded",
        "terminal_limit",
        "region_selection_required",
        "clock_incorrect",
    ],
)
def test_any_other_actionable_login_failure_stops_the_addon_and_names_the_reason(
    tmp_path: Path, client: type[_Client], reason: str
) -> None:
    """Everything else in 2.x's login table is the user's to fix, and
    pyezvizapi's own rule for these is "recovery is caller-owned; never
    blindly retry". The add-on stops, and the message names the reason so the
    log says what to fix."""
    client.fail_with = EzvizAuthTokenExpired()
    client.plain_login_error = EzvizLoginError("Login refused.", reason=reason)
    store = _mfa_store(tmp_path / "ezviz_token.json")
    _dead_token(store.path)

    with pytest.raises(UserActionRequiredError, match=reason):
        store.ensure()


@pytest.mark.parametrize(
    "reason",
    ["public_key_refresh_required", "verification_rate_limited"],
)
def test_the_failures_the_library_marks_retryable_are_retried(
    tmp_path: Path, client: type[_Client], reason: str
) -> None:
    """The two reasons the 2.x table itself marks as retryable: a stale login
    key, fixed by the next attempt's fresh key fetch, and a verification rate
    limit, fixed by waiting. The supervisor's capped backoff is that retry --
    stopping would spend nothing and fix nothing the user can touch."""
    client.fail_with = EzvizAuthTokenExpired()
    client.plain_login_error = EzvizLoginError("Login refused.", reason=reason)
    store = _mfa_store(tmp_path / "ezviz_token.json")
    _dead_token(store.path)

    with pytest.raises(RuntimeError, match=reason):
        store.ensure()


def test_a_captcha_challenge_stops_the_addon_and_names_the_way_out(
    tmp_path: Path, client: type[_Client]
) -> None:
    """The v6 login can demand image verification, and this add-on cannot
    answer a CAPTCHA. Stopping is the honest state; the message says what
    clears it."""
    client.fail_with = EzvizAuthTokenExpired()
    client.plain_login_error = EzvizLoginError(
        "Image verification required; fetch a CAPTCHA and submit the human answer.",
        reason="captcha_required",
        code=1015,
    )
    store = _mfa_store(tmp_path / "ezviz_token.json")
    _dead_token(store.path)

    with pytest.raises(UserActionRequiredError, match="image verification"):
        store.ensure()


def test_the_legacy_refusal_sentences_still_stop_the_addon(
    tmp_path: Path, client: type[_Client]
) -> None:
    """1.0.5 answered these as plain errors with fixed sentences; the fallback
    stays for any 2.x path that still raises its own wording."""
    client.fail_with = EzvizAuthTokenExpired()
    client.plain_login_error = PyEzvizError("Incorrect Password.")
    store = _mfa_store(tmp_path / "ezviz_token.json")
    _dead_token(store.path)

    with pytest.raises(CredentialsRejectedError, match="refused the configured password"):
        store.ensure()


# -- the channel-99 migration --------------------------------------------------------------------


def test_a_fresh_login_migrates_to_the_channel99_push_profile(
    tmp_path: Path, client: type[_Client]
) -> None:
    """pyezvizapi 2.x serves push only through channel-99, and the push client
    refuses a token that never migrated. The migration rides the login the
    dead token already cost -- never a login of its own -- and the stored
    token leaves with the profile."""
    client.fail_with = EzvizAuthTokenExpired()
    store = _mfa_store(tmp_path / "ezviz_token.json", mfa_code="123456")
    _dead_token(store.path)

    store.ensure()

    assert client.channel99_calls == ("123456",)
    assert json.loads(store.path.read_text())["push_profile"] == "android-channel99"


def test_an_already_migrated_token_is_not_migrated_again(
    tmp_path: Path, client: type[_Client]
) -> None:
    """`enable_channel99` degrades to a plain login on a token that already
    carries the profile -- a second login spent for nothing. The store checks
    the token first and skips it."""
    client.fail_with = EzvizAuthTokenExpired()
    client.login_token = {
        "session_id": "from-login",
        "rf_session_id": "rf",
        "push_profile": "android-channel99",
    }
    store = _mfa_store(tmp_path / "ezviz_token.json")
    store.path.write_text(
        json.dumps(
            {"session_id": "old", "rf_session_id": "rf", "push_profile": "android-channel99"}
        )
    )

    store.ensure()

    assert client.logins == 1
    assert client.channel99_calls == ()


def test_a_migration_that_needs_its_own_code_costs_neither_the_login_nor_the_video(
    tmp_path: Path, client: type[_Client]
) -> None:
    """The migration performs its own login, and an account protected by
    two-factor wants a code for it that the login has already spent. The
    failure is a warning, not a stop: the plain token is stored, video and the
    motion poll run on it, and the next login -- with the new code in the
    option -- finishes the migration."""
    client.fail_with = EzvizAuthTokenExpired()
    client.channel99_error = EzvizAuthVerificationCode("MFA enabled on account.")
    store = _mfa_store(tmp_path / "ezviz_token.json")
    _dead_token(store.path)

    store.ensure()

    stored = json.loads(store.path.read_text())
    assert stored["session_id"] == "from-login"
    assert "push_profile" not in stored


def test_a_migration_the_account_refuses_is_survived_the_same_way(
    tmp_path: Path, client: type[_Client]
) -> None:
    """Any other migration failure -- an account or region without channel-99,
    a terminal limit -- is the same trade: push is best-effort, and the plain
    token must still reach the file."""
    client.fail_with = EzvizAuthTokenExpired()
    client.channel99_error = EzvizLoginError(
        "Terminal limit reached.", reason="terminal_limit", code=1069
    )
    store = _mfa_store(tmp_path / "ezviz_token.json")
    _dead_token(store.path)

    store.ensure()

    stored = json.loads(store.path.read_text())
    assert stored["session_id"] == "from-login"
    assert "push_profile" not in stored


# -- the installation identity -------------------------------------------------------------------


def test_the_stored_identity_is_passed_only_in_the_shape_the_library_accepts() -> None:
    """pyezvizapi raises on an explicit feature_code that is not 32 lowercase
    hex characters, so a corrupt value must travel as None: a broken file must
    not take the client down with it, and a 1.0.5 token (no identity at all)
    must not grow one. Case damage is normalised instead -- the library writes
    lowercase, so upper-cased hex is file damage, not a new terminal."""
    assert stored_feature_code({"feature_code": "ab" * 16}) == "ab" * 16
    assert stored_feature_code({"feature_code": "AB" * 16}) == "ab" * 16
    assert stored_feature_code({"feature_code": "not-a-code"}) is None
    assert stored_feature_code({"feature_code": None}) is None
    assert stored_feature_code({}) is None


def test_a_stored_installation_identity_rides_along_to_the_new_login(
    tmp_path: Path, client: type[_Client]
) -> None:
    """pyezvizapi derives its default identity from this host's MAC -- new
    every process here, new every container recreation in the add-on -- and
    EZVIZ counts identities as terminals: a fresh one per login would register
    a new terminal each time the token dies. The stored identity travels to
    the credential login instead."""
    client.fail_with = EzvizAuthTokenExpired()
    store = _mfa_store(tmp_path / "ezviz_token.json")
    store.path.write_text(
        json.dumps({"session_id": "old", "rf_session_id": "rf", "feature_code": "cd" * 16})
    )

    store.ensure()

    assert client.constructions[-1]["feature_code"] == "cd" * 16


def test_a_login_without_a_stored_identity_passes_none(
    tmp_path: Path, client: type[_Client]
) -> None:
    client.fail_with = EzvizAuthTokenExpired()
    store = _mfa_store(tmp_path / "ezviz_token.json")
    _dead_token(store.path)

    store.ensure()

    assert client.constructions[-1]["feature_code"] is None


def test_a_check_that_just_succeeded_covers_the_next_proxy_start(
    tmp_path: Path, client: type[_Client]
) -> None:
    """Several cameras start in one pass; the token check is one cloud call, not N.

    A check that succeeded seconds ago is still good, and the boot of an N-camera
    add-on used to run the same check once per camera.
    """

    class Clock:
        def __init__(self) -> None:
            self.now = 0.0

        def __call__(self) -> float:
            return self.now

    clock = Clock()
    store = TokenStore(
        tmp_path / "ezviz_token.json",
        username="user@example.com",
        password="secret",  # noqa: S106 - a test credential
        region="apiieu",
        monotonic=clock,
    )
    client.fail_with = EzvizAuthTokenExpired()
    _dead_token(store.path)

    store.ensure()
    assert client.logins == 1  # the dead token cost one check and one login
    assert client.sessions_closed == 2

    client.fail_with = None  # the token the login wrote now works
    store.ensure()
    store.ensure()

    # Both starts were covered by the check the login ended on: no further calls.
    assert client.logins == 1
    assert client.sessions_closed == 2

    clock.now = store.CHECK_INTERVAL + 1.0
    store.ensure()

    # Past the window the check runs again -- and this time it works, so no login.
    assert client.sessions_closed == 3
    assert client.logins == 1


def test_a_session_the_cloud_refused_is_never_covered_by_a_recent_check(
    tmp_path: Path, client: type[_Client]
) -> None:
    """`force` is the exit code's follow-up: the refused session is re-checked at once."""
    store = _mfa_store(tmp_path / "ezviz_token.json")
    _dead_token(store.path)
    store.ensure()

    store.ensure(force=True)

    # Two checks despite the second starting moments after the first.
    assert client.sessions_closed == 2


def test_a_code_with_leading_zeros_travels_unchanged(
    tmp_path: Path, client: type[_Client]
) -> None:
    """Regression: an int() conversion used to strip the zeros the cloud issued.

    A code whose first digit is a zero -- about one in ten -- was sent back as a
    different number and refused with a message that blamed the user's code. The
    library keeps strings as they are; the store now hands it the string.
    """
    client.fail_with = EzvizAuthTokenExpired()
    client.plain_login_error = EzvizAuthVerificationCode("MFA enabled on account.")
    store = _mfa_store(tmp_path / "ezviz_token.json", mfa_code="012345")
    _dead_token(store.path)

    store.ensure()

    assert client.login_codes == ("012345",)


def test_a_token_file_that_is_not_utf8_is_ignored(tmp_path: Path) -> None:
    """Regression: undecodable bytes once escaped the reader's handler.

    UnicodeDecodeError is a ValueError, not an OSError, and a bit-rotted or
    binary token file used to brick the start-up loop until the file was
    deleted by hand -- the exact outcome the recovery path exists to prevent.
    """
    path = tmp_path / "ezviz_token.json"
    path.write_bytes(b'\xff\xfe{"session_id": "junk"}')
    assert read_token_file(path) is None

    store = _mfa_store(path)
    assert store._load() is None  # noqa: SLF001 - the recovery path is the test


def test_the_mfa_code_rule_is_shared_and_keeps_leading_zeros() -> None:
    """One rule for both login doors; the code travels as the string it is."""
    assert valid_mfa_code("  012345  ") == "012345"
    assert valid_mfa_code("") == ""
    for bad in ("abc123", "12 34", "１２３４５６", "12.5"):
        with pytest.raises(MfaRequiredError):
            valid_mfa_code(bad)


# -- cross-process renewal writes (M-5) -----------------------------------------------------------


def test_a_renewal_is_written_while_the_file_still_holds_its_base(tmp_path: Path) -> None:
    path = tmp_path / "ezviz_token.json"
    path.write_text(json.dumps({"session_id": "base", "rf_session_id": "rf"}))

    assert store_renewal(path, {"session_id": "renewed"}, "base") is True
    assert json.loads(path.read_text())["session_id"] == "renewed"


def test_a_renewal_is_dropped_when_the_file_moved_on_to_another_session(
    tmp_path: Path,
) -> None:
    """M-5: the supervisor and the push worker renew the same stored session
    from different processes, and their threading locks cannot see each other.
    The writer that lands second must not overwrite the first's newer session
    with its own older-chain one -- a rotated refresh session makes the
    clobbered chain useless and costs a fresh login at the next start."""
    path = tmp_path / "ezviz_token.json"
    path.write_text(json.dumps({"session_id": "newer", "rf_session_id": "rf2"}))

    assert store_renewal(path, {"session_id": "older-chain"}, "base") is False
    assert json.loads(path.read_text())["session_id"] == "newer"


def test_a_renewal_already_in_the_file_is_a_no_op(tmp_path: Path) -> None:
    path = tmp_path / "ezviz_token.json"
    before = json.dumps({"session_id": "renewed", "rf_session_id": "rf"})
    path.write_text(before)

    assert store_renewal(path, {"session_id": "renewed"}, "base") is False
    assert path.read_text() == before


def test_the_interprocess_lock_file_is_owner_only_and_carries_nothing(tmp_path: Path) -> None:
    path = tmp_path / "ezviz_token.json"
    with interprocess_lock(path):
        lock = tmp_path / "ezviz_token.json.lock"
        assert stat.S_IMODE(lock.stat().st_mode) == 0o600
        assert lock.read_text() == ""


# -- read-side permission warning (TOK-02) ---------------------------------------------------------


def test_a_credential_file_readable_by_others_warns_once_per_path(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """TOK-02: every credential is written owner-only, so a file that reads
    back with group/other bits set was loosened by hand, by a restore or by a
    copy. The read side is where every door passes; it warns rather than
    refuses, because the read itself is not the leak."""
    caplog.set_level(logging.WARNING)
    path = tmp_path / "ezviz_token.json"
    path.write_text(json.dumps({"session_id": "one"}))
    path.chmod(0o644)

    read_token_file(path)
    read_token_file(path)
    warnings = [r for r in caplog.records if "owner-only" in r.getMessage()]
    assert len(warnings) == 1, "one warning per path, not one per read"

    # A path that reads back owner-only again is forgotten, so a later
    # regression warns anew rather than never.
    path.chmod(0o600)
    read_token_file(path)
    path.chmod(0o644)
    read_token_file(path)
    warnings = [r for r in caplog.records if "owner-only" in r.getMessage()]
    assert len(warnings) == 2


def test_an_owner_only_credential_file_warns_about_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    path = tmp_path / "ezviz_token.json"
    path.write_text(json.dumps({"session_id": "one"}))
    path.chmod(0o600)

    read_token_file(path)

    assert [r for r in caplog.records if "owner-only" in r.getMessage()] == []


# -- login failure wording (TOK-04) ----------------------------------------------------------------


def test_the_actionable_login_failure_names_the_reason_not_the_display_sentence() -> None:
    """TOK-04: the library's display sentence can change between releases and
    can echo account data into the log; the stable reason is what travels."""
    err = EzvizLoginError(
        "Login refused for account someone@example.com.", reason="terminal_limit"
    )
    action = token_module._login_action_required(err)  # noqa: SLF001 - the translation is the test
    assert action is not None
    message = str(action)
    assert "terminal_limit" in message
    assert "someone@example.com" not in message

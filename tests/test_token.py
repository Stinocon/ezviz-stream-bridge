"""Tests for deciding whether a stored session is actually dead.

The distinction this pins down is the expensive one: every token wrongly declared dead
spends a real login, and EZVIZ rate-limits those. So a 500 from the cloud must not be
read as an expired session.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest
from pyezvizapi.exceptions import (
    DeviceException,
    EzvizAuthTokenExpired,
    EzvizAuthVerificationCode,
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
    session_rejected,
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

    def __init__(self, *args: object, token: dict | None = None, url: str = "") -> None:
        self._token = dict(token or {})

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
        self._token = {"session_id": "from-login", "rf_session_id": "rf"}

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

    assert client.login_codes == (123456,)
    assert json.loads(store.path.read_text())["session_id"] == "from-login"


def test_a_refused_code_names_the_option_and_the_way_out(
    tmp_path: Path, client: type[_Client]
) -> None:
    client.fail_with = EzvizAuthTokenExpired()
    client.code_login_error = PyEzvizError("The MFA code is invalid, please try again.")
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

    assert client.login_codes == (123456,)
    assert json.loads(store.path.read_text())["session_id"] == "from-login"


@pytest.mark.parametrize(
    ("refusal", "match"),
    [
        (PyEzvizError("Incorrect Password."), "refused the configured password"),
        (PyEzvizError("Incorrect Username."), "does not know the configured username"),
        (PyEzvizError("The user is locked."), "locked"),
    ],
)
def test_a_refused_credential_stops_the_addon_instead_of_retrying(
    tmp_path: Path, client: type[_Client], refusal: PyEzvizError, match: str
) -> None:
    """A wrong password or a locked account does not become right by waiting.

    The retry loop used to spend one login per backoff step on it -- the very
    rate-limiting the token store warns about, and a path that can deepen an
    account lock. These stop the add-on, like a missing verification code does.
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

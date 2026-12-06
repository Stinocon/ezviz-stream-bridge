"""Keeping a usable EZVIZ session token on disk.

Why this exists at all, rather than handing the credentials to
`pyezvizapi stream proxy` and letting it log in: the CLI takes the password as an
argument, which puts it in the process table for anything running in the container,
and in any crash dump that captures a command line. Doing the login here means the
password stays in this process's memory, and the proxies only ever receive
`--token-file`.

The cost of that choice is that nothing else refreshes the token, so this module
owns expiry: `ensure()` is called before every proxy start, verifies the stored
token against the cloud, and logs in again when it has stopped working. A proxy that
finds the session refused while it runs exits with `SESSION_REJECTED_EXIT`, which is
what brings it back through `ensure()` instead of leaving it serving failures.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pyezvizapi.client import EzvizClient
from pyezvizapi.exceptions import (
    EzvizAuthTokenExpired,
    EzvizAuthVerificationCode,
    HTTPError,
    PyEzvizError,
)

_LOGGER = logging.getLogger(__name__)


def write_owner_only(path: Path, text: str) -> None:
    """Write a credential file the way a credential must be written.

    Owner-only and atomically: the mode belongs to the open, so the credential
    never exists with the umask's default permissions -- not even for the
    moment between the write and a chmod. O_EXCL after the unlink means a
    symlink planted at the tmp path fails the open instead of being written
    through, and the rename means a crash mid-write cannot leave a corrupt file
    behind. The chmod afterwards normalizes what a restrictive umask may have
    stripped from the mode.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    owned = False
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            owned = True  # from here the with owns the descriptor
            handle.write(text)
    except BaseException:
        # A partial write must not leave a tmp behind (the next write would
        # O_EXCL refuse to reuse it) nor leak the descriptor if fdopen itself
        # failed.
        if not owned:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)
        raise
    os.chmod(temporary, 0o600)
    temporary.replace(path)


def read_token_file(path: Path) -> dict[str, Any] | None:
    """Return a stored token that at least carries a session, or None.

    Shared by the supervisor (to reuse a session) and the proxy subprocess (to build
    its client without a password), so the "what counts as a usable token" rule lives
    in one place.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(data, dict) and data.get("session_id"):
        return data
    return None


class UserActionRequiredError(Exception):
    """A login failure that only the user can fix, so retrying cannot help.

    The supervisor stops the add-on on it rather than backing off: a stopped add-on
    shows as failed, which is the honest state and the only one that gets the user
    to read the log. Retrying these spends logins -- which EZVIZ rate-limits, and a
    refused password can lock the account on top.
    """


class MfaRequiredError(UserActionRequiredError):
    """The account asks for a verification code, and the configured one does not answer.

    No code was configured, or the one that was is wrong or expired.
    """


class CredentialsRejectedError(UserActionRequiredError):
    """The cloud refused the configured username or password, or the account is locked.

    These do not become right by waiting: the options hold a wrong credential, or the
    account has to be unlocked first. A retry loop would spend logins and can deepen
    the lock, so the add-on stops and says what to fix.
    """


# Only these mean "this session is no longer valid". Every other HTTP status is the
# cloud having a bad moment, and must not be mistaken for one.
_UNAUTHENTICATED_STATUS = frozenset({401, 403})

# The exit code a proxy uses to say "the cloud stopped accepting the session token". The
# supervisor reads it as "check the token, renew it if needed, then start me again" rather
# than as a crash. 3 is free: 0 and 1 are the proxy's own, 2 is argparse's.
SESSION_REJECTED_EXIT = 3


def _http_status(err: BaseException) -> int | None:
    """Dig the HTTP status out of a pyezvizapi error, if it carries one.

    `pyezvizapi` re-raises its own `HTTPError` `from` the underlying requests error,
    so the status lives on the cause rather than on what we caught.
    """
    seen: set[int] = set()
    current: BaseException | None = err
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response = getattr(current, "response", None)
        status = getattr(response, "status_code", None)
        if isinstance(status, int):
            return status
        current = current.__cause__
    return None


def session_rejected(err: BaseException) -> bool:
    """True when `err` says the EZVIZ cloud no longer accepts the session token.

    A proxy holds the token the supervisor gave it at start-up, without the password, and
    pyezvizapi renews it in memory with the refresh token as long as that one is still
    good. When it is not, every new stream fails the same way and only a fresh login helps
    -- which only the supervisor can do. This is what tells the proxy to step aside for it.

    Three shapes reach the proxy, all out of pyezvizapi's own 401 handling:

    - `EzvizAuthTokenExpired`: the renewal itself was refused.
    - an `HTTPError` raised `from` a 401 or 403: the retries after a renewal ran out.
    - a plain `PyEzvizError` raised *while handling* a 401 ("Login with account and
      password required", when the token carries no refresh session): the status is on
      its `__context__`, not its `__cause__`, so it is read from there.

    Anything else -- a 500, a camera that does not answer, a socket that breaks -- is not
    evidence about the session, and restarting over it would only interrupt the streams
    that are working.
    """
    if isinstance(err, EzvizAuthTokenExpired):
        return True
    if _http_status(err) in _UNAUTHENTICATED_STATUS:
        return True
    context = err.__context__
    return (
        isinstance(err, PyEzvizError)
        and context is not None
        and _http_status(context) in _UNAUTHENTICATED_STATUS
    )


class TokenStore:
    """Loads, validates and refreshes the EZVIZ session token."""

    # A token check that succeeded seconds ago is still good: the check is one
    # cloud call per proxy start, and a boot with several cameras ran one identical
    # call per camera. The window is short enough that a session retired in the
    # meantime is caught by the next cycle -- except when a proxy has just reported
    # the session rejected, which is what `ensure(force=True)` is for.
    CHECK_INTERVAL = 30.0

    def __init__(  # noqa: PLR0913 - every one of these is injected by a test
        self,
        path: Path,
        *,
        username: str,
        password: str,
        region: str,
        mfa_code: str = "",
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._path = path
        self._username = username
        self._password = password
        self._region = region
        # The verification code from the add-on's mfa_code option, when the account is
        # protected by two-factor authentication. Empty for accounts without it, and
        # normally empty for accounts with it too: a code is only asked for when the
        # stored token dies, and clearing the option after it worked keeps an old code
        # from being tried by a later login.
        self._mfa_code = mfa_code
        self._now = monotonic
        self._checked_at: float | None = None
        # One writer per process is the design (only the supervisor writes), but the lock
        # makes the unlink/open/replace sequence airtight even if that ever changes.
        self._write_lock = threading.Lock()

    @property
    def path(self) -> Path:
        """Where the token is stored."""
        return self._path

    def ensure(self, *, force: bool = False) -> None:
        """Guarantee that `path` holds a token the cloud currently accepts.

        A check that succeeded within `CHECK_INTERVAL` is trusted: a second proxy
        starting in the same boot would otherwise repeat one identical cloud call.
        `force` skips that trust -- the one caller that needs it is the proxy that
        just reported the session rejected, where the token the check would bless is
        the very one the cloud has stopped accepting.
        """
        recently_checked = (
            self._checked_at is not None
            and self._now() - self._checked_at < self.CHECK_INTERVAL
        )
        if not force and recently_checked:
            _LOGGER.debug("Stored EZVIZ token checked moments ago: trusting it.")
            return
        stored = self._load()
        if stored is not None and self._works(stored):
            self._checked_at = self._now()
            _LOGGER.debug("Stored EZVIZ token still works.")
            return

        self._checked_at = None
        if stored is None:
            _LOGGER.info("No stored EZVIZ token: logging in.")
        else:
            _LOGGER.info("Stored EZVIZ token no longer works: logging in again.")
        self._login()
        self._checked_at = self._now()

    def _load(self) -> dict[str, Any] | None:
        """Return the stored token, or None when there is nothing usable."""
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError) as err:
            # A truncated token file is not worth a hard failure: a fresh login
            # recovers, and refusing to start would need a manual delete to fix.
            _LOGGER.warning("Ignoring unreadable token file %s: %s", self._path, err)
            return None

        if not isinstance(data, dict) or not data.get("session_id"):
            _LOGGER.warning("Token file %s has no session: ignoring it.", self._path)
            return None
        return data

    def _works(self, token: dict[str, Any]) -> bool:
        """Check the token against the cloud with one cheap authenticated call.

        The client is built without credentials on purpose. With them, `pyezvizapi`
        answers a 401 by logging in again by itself and the call would succeed, so
        this would report a dead token as alive and we would go on writing a stale
        file back to disk.

        Without them it can still renew the session through the token's refresh session,
        and a check that succeeds may have done exactly that. The renewed token is then
        written back: otherwise every proxy would start on the expired session and renew
        it again on its own, and once the cloud retires the refresh session they used, the
        ones that came second would fail for a reason the file no longer shows.
        """
        client = EzvizClient(token=dict(token), url=self._region)
        try:
            return self._works_with_client(token, client)
        finally:
            # A requests session holds sockets to the cloud until the garbage
            # collector gets to it, and a restart loop would pile them up.
            client.close_session()

    def _works_with_client(self, token: dict[str, Any], client: EzvizClient) -> bool:
        try:
            client.get_device_infos()
        except EzvizAuthTokenExpired:
            return False
        except HTTPError as err:
            # Not every HTTP error means the session died. A 500 or a 502 from the
            # cloud would otherwise be read as an expired token, and each misreading
            # spends a real login -- which EZVIZ rate-limits, so a bad afternoon at
            # their end would turn into being locked out at ours.
            status = _http_status(err)
            if status in _UNAUTHENTICATED_STATUS:
                return False
            _LOGGER.warning(
                "Token check got HTTP %s, which does not mean the session is dead: keeping it.",
                status if status is not None else "error",
            )
            return True
        except PyEzvizError as err:
            # The one non-HTTP failure that is about the session: a renewal refused in a shape
            # other than EzvizAuthTokenExpired -- a token with no refresh session, answered by
            # "Login with account and password required". Read as a network blip, it would keep
            # a dead token forever, and every proxy started on it would fail the same way.
            if session_rejected(err):
                return False
            # Same reasoning for the other non-HTTP failures: a network blip is not evidence
            # that the token is bad.
            _LOGGER.warning("Could not verify the stored token (%s): keeping it.", err)
            return True
        else:
            self._keep_renewal(token, client)
            return True

    def _keep_renewal(self, stored: dict[str, Any], client: EzvizClient) -> None:
        """Write the token back when the check renewed the session it was made with.

        Compared on the session alone: the exported token can carry keys the stored one
        does not, and rewriting the file on every start for those would read in the log
        like a renewal that never happened.
        """
        renewed = client.export_token()
        if not isinstance(renewed, dict) or not renewed.get("session_id"):
            return
        if renewed.get("session_id") == stored.get("session_id"):
            return
        self._write(renewed)
        _LOGGER.info("EZVIZ renewed the session during the token check: stored the new one.")

    def _login(self) -> None:
        """Log in with the configured credentials and store the new token."""
        client = EzvizClient(self._username, self._password, self._region)
        try:
            self._login_with_client(client)
        finally:
            client.close_session()

    def _login_with_client(self, client: EzvizClient) -> None:
        """One login attempt with the client the caller built and will close."""
        # A configured code goes straight into the login. Trying a plain login first
        # and only then the code would make the cloud email a fresh code -- and a
        # fresh code can retire the one the user is holding.
        code = self._mfa_code.strip()
        try:
            sms_code: int | None = int(code) if code else None
        except ValueError as err:
            # The wrong value itself is not repeated back: it is authentication
            # material, and the log is the one place users are asked to paste.
            raise MfaRequiredError(
                "mfa_code is not the number from EZVIZ's email: put the code the "
                "account emailed you in the add-on's mfa_code option, or clear the "
                "option if this account does not use two-factor."
            ) from err
        try:
            if sms_code is None:
                client.login()
            else:
                client.login(sms_code=sms_code)
        except EzvizAuthVerificationCode as err:
            raise MfaRequiredError(
                "the EZVIZ account asked for a verification code, and EZVIZ has "
                "emailed one. Put it in the add-on's mfa_code option and restart; "
                "clear the option once the login has succeeded, so an old code is "
                "never tried again."
            ) from err
        except PyEzvizError as err:
            # pyezvizapi answers a refused code with this one plain error, and it is
            # the only shape that says "the code, not the account or the network".
            if "MFA code is invalid" in str(err):
                raise MfaRequiredError(
                    "the verification code in mfa_code was refused: it is wrong, it "
                    "has expired, or this account does not use two-factor. Clear the "
                    "option and restart to have EZVIZ email a fresh one."
                ) from err
            if "Incorrect Password" in str(err):
                raise CredentialsRejectedError(
                    "the EZVIZ cloud refused the configured password: fix it in the "
                    "add-on's password option and restart."
                ) from err
            if "Incorrect Username" in str(err):
                raise CredentialsRejectedError(
                    "the EZVIZ cloud does not know the configured username: fix it "
                    "in the add-on's username option and restart."
                ) from err
            if "The user is locked" in str(err):
                raise CredentialsRejectedError(
                    "the EZVIZ account is locked: unlock it with EZVIZ (the app or "
                    "their support) before the add-on can log in again."
                ) from err
            raise RuntimeError(f"EZVIZ login failed: {err}") from err

        self._write(client.export_token())
        if code:
            _LOGGER.info(
                "Logged in to EZVIZ with the verification code: clear the mfa_code "
                "option now."
            )
        else:
            _LOGGER.info("Logged in to EZVIZ.")

    def _write(self, token: dict[str, Any]) -> None:
        """Write the token so a crash mid-write cannot leave a corrupt file."""
        with self._write_lock:
            self._write_locked(token)

    def _write_locked(self, token: dict[str, Any]) -> None:
        write_owner_only(self._path, json.dumps(token))

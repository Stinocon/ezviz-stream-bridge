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

import contextlib
import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from itertools import count
from pathlib import Path
from typing import Any

from pyezvizapi.client import EzvizClient
from pyezvizapi.exceptions import (
    EzvizAuthTokenExpired,
    EzvizAuthVerificationCode,
    EzvizLoginError,
    HTTPError,
    PyEzvizError,
)

try:
    import fcntl
except ImportError:  # pragma: no cover - the add-on runs on Linux, which has flock
    fcntl = None  # type: ignore[assignment]

_LOGGER = logging.getLogger(__name__)

# One number per write, so concurrent writers never share a temporary name.
_WRITE_COUNTER = count()

# Paths whose permission warning has already been logged this run, so a file
# read on every proxy start warns once rather than once per read.
_WARNED_PERMISSIONS: set[Path] = set()
_PERMISSIONS_LOCK = threading.Lock()

# The installation identity pyezvizapi validates: 32 lowercase hexadecimal
# characters. Anything else must travel as None, never as a broken argument.
_FEATURE_CODE_SHAPE = re.compile(r"[0-9a-f]{32}")


def stored_feature_code(token: Mapping[str, Any]) -> str | None:
    """The installation identity out of a stored token, when it is one.

    A channel-99 token is validated against this identity at every client
    construction, and pyezvizapi raises on an explicit value that is not 32
    lowercase hex characters -- so anything that is not exactly that shape
    must travel as None: a 1.0.5 token carries no identity at all, and a
    corrupt value must not take the client down with it.
    """
    code = token.get("feature_code")
    if not isinstance(code, str):
        return None
    # The library writes lowercase; anything the file did to the case is file
    # damage, not a new terminal -- normalising keeps the identity (and with
    # it the channel-99 session) instead of silently switching to the
    # host-MAC default.
    code = code.lower()
    if _FEATURE_CODE_SHAPE.fullmatch(code):
        return code
    return None


def warn_if_not_owner_only(path: Path) -> None:
    """Warn once per path when a credential file is readable by other users.

    Every credential here is written owner-only, so a file that reads back with
    group/other bits set was loosened by hand, by a restore, or by a copy -- and
    a session token or media key readable by every local user is a credential
    leak with no log line explaining it. The check runs on the read side because
    that is where every door passes; it warns rather than refuses, because the
    read itself is not the leak and refusing would brick a start-up over a
    permission bit. Once warned, a path that reads back owner-only again is
    forgotten, so a later regression warns anew.
    """
    try:
        mode = path.stat().st_mode
    except OSError:
        return
    if mode & 0o077 == 0:
        with _PERMISSIONS_LOCK:
            _WARNED_PERMISSIONS.discard(path)
        return
    with _PERMISSIONS_LOCK:
        if path in _WARNED_PERMISSIONS:
            return
        _WARNED_PERMISSIONS.add(path)
    _LOGGER.warning(
        "Credential file %s is readable by other users (mode %04o): credential "
        "files must stay owner-only -- chmod 600 %s.",
        path,
        mode & 0o7777,
        path,
    )


def write_owner_only(path: Path, text: str) -> None:
    """Write a credential file the way a credential must be written.

    Owner-only and atomically: the mode belongs to the open, so the credential
    never exists with the umask's default permissions -- not even for the
    moment between the write and a chmod. The temporary name is unique per
    write, so the two writers this file has (the supervisor on a fresh login,
    the telemetry's push worker on a renewal) cannot collide on it: a fixed
    name would have one of them O_EXCL-refuse behind the other's back, and a
    symlink planted at the tmp path fails the open instead of being written
    through. The rename means a crash mid-write cannot leave a corrupt file
    behind. The chmod afterwards normalizes what a restrictive umask may have
    stripped from the mode.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}.{next(_WRITE_COUNTER)}")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    owned = False
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            owned = True  # from here the with owns the descriptor
            handle.write(text)
            # fsync before the rename: on power loss a rename can otherwise be
            # durable while its data is not, and the next start would read a
            # zero-length file back. The session in memory is worth exactly as
            # much as the one on the disk.
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        # A partial write must not leave a tmp behind (the next write's O_EXCL
        # would refuse to reuse it, and one per failure would pile up) nor leak
        # the descriptor if fdopen itself failed.
        if not owned:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)
        raise
    os.chmod(temporary, 0o600)
    temporary.replace(path)
    # fsync the parent directory so the rename itself survives a power loss:
    # without it the data is durable but the directory entry may not be, and
    # the next start would read the previous file -- or none -- back.
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


@contextlib.contextmanager
def interprocess_lock(path: Path) -> Iterator[None]:
    """An flock around one credential file's writers, across processes.

    The supervisor and the telemetry process both write the session token, and
    their threading locks cannot see each other: a renewal that read the file
    before the other process wrote it would overwrite the newer session with
    its own older-chain one, and a rotated refresh session makes the clobbered
    chain useless. The lock file sits beside the credential, owner-only, opens
    with O_NOFOLLOW so a planted symlink fails the open instead of being
    written through, and carries nothing. On a platform without flock the
    per-process locks remain, which is what the code had before this existed.
    """
    if fcntl is None:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    descriptor = os.open(
        lock_path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600
    )
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def store_renewal(path: Path, token: Mapping[str, Any], base_session_id: Any) -> bool:
    """Store a renewed session only while the file still holds the one it renews.

    Returns True when the write happened. Two processes renew the same stored
    session -- the supervisor's token check and the telemetry push worker --
    and refresh sessions can rotate, so the writer that lands second must not
    overwrite the first's newer session with its own older-chain one. Under the
    interprocess lock the file is re-read: the write happens only when the
    session on disk is still the base this renewal descends from. When the file
    already holds the renewed session the write is a no-op; when it holds a
    different session somebody else stored a newer one in between and this
    renewal is dropped, with the log saying so. A fresh login does not come
    through here: its session supersedes whatever the file holds, and it writes
    unconditionally under the same lock.
    """
    session_id = token.get("session_id")
    with interprocess_lock(path):
        stored = read_token_file(path)
        disk_session = stored.get("session_id") if stored is not None else None
        if session_id is not None and disk_session == session_id:
            _LOGGER.debug("Renewed EZVIZ session already stored in %s.", path)
            return False
        if disk_session != base_session_id:
            _LOGGER.info(
                "Not storing a renewed EZVIZ session over %s: the file no longer "
                "holds the session this renewal descends from (it was replaced or "
                "removed in the meantime), and the session it holds now wins.",
                path,
            )
            return False
        write_owner_only(path, json.dumps(dict(token)))
        return True


def read_token_file(path: Path) -> dict[str, Any] | None:
    """Return a stored token that at least carries a session, or None.

    Shared by the supervisor (to reuse a session) and the proxy subprocess (to build
    its client without a password), so the "what counts as a usable token" rule lives
    in one place.
    """
    warn_if_not_owner_only(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # ValueError covers both a broken JSON document and bytes that are not
        # UTF-8: either way there is no usable session in the file.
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


def _login_action_required(err: EzvizLoginError) -> UserActionRequiredError | None:
    """Translate a 2.x login failure into the error the supervisor answers to.

    pyezvizapi 2.x raises `EzvizLoginError` with a stable `reason`; the sentence
    is display wording and can change, so the reason is what this reads.
    Returns the error that must stop the add-on, or None when the failure is
    one the library itself marks as retryable -- the caller retries those with
    the supervisor's capped backoff.
    """
    reason = getattr(err, "reason", "")
    if reason in ("public_key_refresh_required", "verification_rate_limited"):
        # The two reasons the library itself marks as retryable: a stale login
        # key, fixed by the next attempt's fresh key fetch, and a verification
        # request rate limit, fixed by waiting. Stopping would spend nothing
        # and fix nothing the user can touch.
        return None
    if reason == "incorrect_username":
        return CredentialsRejectedError(
            "the EZVIZ cloud does not know the configured username: fix it in the "
            "add-on's username option and restart."
        )
    if reason in ("incorrect_password", "incorrect_credentials"):
        return CredentialsRejectedError(
            "the EZVIZ cloud refused the configured credentials: fix them in the "
            "add-on's username/password options and restart."
        )
    if reason == "account_locked":
        minutes = getattr(err, "lock_minutes", None)
        when = f" (about {minutes} minutes)" if isinstance(minutes, int) else ""
        return CredentialsRejectedError(
            f"the EZVIZ account is temporarily locked{when}: a login now would be "
            "refused and can deepen the lock. Wait, then restart the add-on."
        )
    if reason in ("captcha_required", "captcha_incorrect"):
        return UserActionRequiredError(
            "the EZVIZ cloud is asking for image verification at login: this add-on "
            "cannot answer a CAPTCHA. Log in to the EZVIZ app once from this network "
            "to clear the challenge, then restart the add-on."
        )
    # Everything else the 2.x login table names is the user's to fix -- a
    # terminal limit, a region not selected, a clock correction, a verification
    # attempt limit -- and retrying spends the logins EZVIZ rate-limits. The
    # reason travels, not the library's display sentence: the sentence can
    # change between releases and can echo account data into the log.
    return UserActionRequiredError(
        f"the EZVIZ cloud refused the login ({reason}). Fix what it "
        "describes and restart the add-on."
    )


def valid_mfa_code(code: str) -> str:
    """The MFA code as it may be sent to the cloud, or an MfaRequiredError.

    Shared by the token store and the camera-listing hint in `__main__`, so the two
    login doors cannot disagree about what a code is. The code travels as the string
    it is -- the cloud's codes keep their leading zeros, which an int() would
    silently strip. The wrong value itself is never repeated back: it is
    authentication material, and the log is the one place users are asked to paste.
    """
    code = code.strip()
    if code and not (code.isascii() and code.isdigit()):
        raise MfaRequiredError(
            "mfa_code is not the number from EZVIZ's email: put the code the "
            "account emailed you in the add-on's mfa_code option, or clear the "
            "option if this account does not use two-factor."
        )
    return code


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
        # The threading lock makes this process's own write sequence airtight;
        # the interprocess lock in interprocess_lock() is what the telemetry
        # process's writer respects too (M-5).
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
        warn_if_not_owner_only(self._path)
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as err:
            # A truncated token file is not worth a hard failure: a fresh login
            # recovers, and refusing to start would need a manual delete to fix.
            # ValueError, not just JSONDecodeError: a file that is not UTF-8 at
            # all raises UnicodeDecodeError, which is a ValueError too, and it
            # must land here rather than brick the start-up loop.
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
        client = EzvizClient(
            # The copy is load-bearing: pyezvizapi mutates the mapping it is
            # given, and `_keep_renewal` tells a renewal from a no-op by
            # comparing the client's token against the stored one. Handing the
            # client the stored mapping itself would make the two always equal
            # and silently stop the renewals being written back.
            token=dict(token),
            url=self._region,
            feature_code=stored_feature_code(token),
        )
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
        # A renewal, not a login: it may be stored only while the file still
        # holds the session it renews -- the push worker may have landed its
        # own renewal of the same session in between (M-5).
        if store_renewal(self._path, renewed, stored.get("session_id")):
            _LOGGER.info("EZVIZ renewed the session during the token check: stored the new one.")

    def _login(self) -> None:
        """Log in with the configured credentials and store the new token."""
        # The installation identity of the token being replaced rides along:
        # pyezvizapi derives a default from this host's MAC, which changes with
        # every process here and every container recreation in the add-on --
        # and EZVIZ counts identities as terminals, so a fresh one per login
        # would register a new terminal each time the token dies.
        identity = stored_feature_code(self._load() or {})
        client = EzvizClient(
            self._username, self._password, self._region, feature_code=identity
        )
        try:
            self._login_with_client(client)
        finally:
            client.close_session()

    def _login_with_client(self, client: EzvizClient) -> None:
        """One login attempt with the client the caller built and will close."""
        # A configured code goes straight into the login. Trying a plain login first
        # and only then the code would make the cloud email a fresh code -- and a
        # fresh code can retire the one the user is holding.
        code = valid_mfa_code(self._mfa_code)
        # The code travels as the string it is: the cloud's codes keep their
        # leading zeros, and an int() here would silently refuse a tenth of them.
        sms_code: str | None = code or None
        self._attempt_login(client, sms_code)

        # The migration can fail on a client whose token it has already
        # rewritten for the channel-99 profile (pyezvizapi mutates it before
        # its login, and a failed migration leaves the session nulled) -- so
        # the plain token is snapshotted first, and what lands in the file is
        # the plain one unless the migration succeeded. A token is either
        # usable for everything or replaced; never written half-migrated.
        plain = client.export_token()
        migrated = self._migrate_channel99(client, sms_code)
        try:
            self._write(client.export_token() if migrated else plain)
        except OSError as err:
            # Not a session problem: a retry would spend a full fresh login on
            # a disk that will refuse it the same way, at the supervisor's own
            # cadence. Stopping says what is wrong and waits for a hand.
            raise UserActionRequiredError(
                f"Logged in, but the session could not be stored in {self._path} "
                f"({err}): fix the storage and restart the add-on."
            ) from err
        if code:
            _LOGGER.info(
                "Logged in to EZVIZ with the verification code: clear the mfa_code "
                "option now."
            )
        else:
            _LOGGER.info("Logged in to EZVIZ.")

    def _attempt_login(self, client: EzvizClient, sms_code: str | None) -> None:
        """The login itself, with every failure translated into its policy."""
        try:
            if sms_code is None:
                client.login()
            else:
                client.login(sms_code=sms_code)
        except EzvizAuthVerificationCode as err:
            raise self._verification_code_required(err) from err
        except EzvizLoginError as err:
            # 2.x carries the failure's meaning as `reason` instead of a
            # sentence to match on. The reason decides between "the user must
            # fix something" (stop, honestly failed) and a retry the library
            # itself says can work.
            action = _login_action_required(err)
            if action is not None:
                raise action from err
            raise RuntimeError(f"EZVIZ login failed ({err.reason}): {err}") from err
        except PyEzvizError as err:
            # 1.0.5 answered these as plain errors with fixed sentences; kept
            # as a fallback for any 2.x path that still raises its own wording.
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
            raise RuntimeError(f"EZVIZ login failed: {err}") from err

    @staticmethod
    def _verification_code_required(err: EzvizAuthVerificationCode) -> MfaRequiredError:
        """The message that fits why the account asked for a code."""
        if err.reason in ("verification_incorrect", "verification_expired"):
            # The configured code was tried and the cloud refused it:
            # trying it again cannot work, and the user must replace it.
            return MfaRequiredError(
                "the verification code in mfa_code was refused: it is wrong, it "
                "has expired, or this account does not use two-factor. Clear the "
                "option and restart to have EZVIZ email a fresh one."
            )
        if err.reason == "verification_required":
            return MfaRequiredError(
                "the EZVIZ account asked for a verification code, and EZVIZ has "
                "emailed one. Put it in the add-on's mfa_code option and restart; "
                "clear the option once the login has succeeded, so an old code is "
                "never tried again."
            )
        # The remaining verification reasons are not a code in an email:
        # the account wants the user to verify in the EZVIZ app first.
        return MfaRequiredError(
            f"the EZVIZ account asked for verification ({err.reason}): complete "
            "what it asks in the EZVIZ app, or put the code the account sent you "
            "in the add-on's mfa_code option, then restart."
        )

    def _migrate_channel99(self, client: EzvizClient, sms_code: str | None) -> bool:
        """Migrate this fresh login to the channel-99 push profile, best-effort.

        pyezvizapi 2.x serves push only through channel-99, and the push client
        refuses a token that never migrated -- but the poll keeps the motion
        working either way, so a migration the account will not complete must
        not cost the video. It runs only inside a login (enable_channel99
        requires the credentials and performs its own), which is also the
        anti-spam guard: migrations cost logins, and logins happen only when a
        token dies. Returns whether the token now carries the profile; the
        caller keeps the plain snapshot when it does not, because the failed
        migration leaves the client's token half-migrated (its session nulled)
        and writing that would store a token nothing can use.
        """
        token = client.export_token()
        if not isinstance(token, dict) or token.get("push_profile"):
            # Nothing to migrate, or a token that already carries the profile.
            return True
        try:
            client.enable_channel99(sms_code=sms_code)
        except EzvizAuthVerificationCode:
            # The login's code was spent: the migration performs its own login,
            # and the account wants a code for it. The next login (with the new
            # code in the option) finishes the migration.
            _LOGGER.warning(
                "The channel-99 push migration needs its own verification code, "
                "and EZVIZ has sent one: put it in the add-on's mfa_code option and "
                "restart to finish the migration. Video and the motion poll are "
                "unaffected until then."
            )
        except Exception as err:  # noqa: BLE001 - push is best-effort, video outranks it
            _LOGGER.warning(
                "The channel-99 push migration failed (%s): it will be retried at the "
                "next login. Video and the motion poll are unaffected.",
                err,
            )
        else:
            _LOGGER.info("Migrated the EZVIZ login to the channel-99 push profile.")
            return True
        return False

    def _write(self, token: dict[str, Any]) -> None:
        """Write the token so a crash mid-write cannot leave a corrupt file.

        A fresh login writes unconditionally -- its session supersedes whatever
        the file holds -- but under the same interprocess lock the renewal
        writers take, so the two never interleave their read-check-write
        sequences.
        """
        with self._write_lock, interprocess_lock(self._path):
            self._write_locked(token)

    def _write_locked(self, token: dict[str, Any]) -> None:
        write_owner_only(self._path, json.dumps(token))

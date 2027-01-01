"""The camera media keys: fetched from the cloud once, kept on /data.

A camera with Video Encryption on encrypts its NAL bodies with a key the cloud hands
out per camera -- `encryptkey`, derived from the verification code printed on the
device. The bridge needs it to decrypt (see `decrypt.py`), and the request has one
property that shapes everything here: the cloud may answer it by *emailing or texting
the account owner a verification code* (`resultCode 20002`), which nobody is there to
read. So that refusal latches a per-camera guard for a day, written to disk *before* the
request is sent, and the only way through is the one the message names: the
`media_key_code` option, filled with the code from that email -- which the guard never
stands in front of, because the code expires in minutes and answers the email the guard
exists for. A failure that sends no email (the cloud unreachable, the camera asleep)
puts the guard back the way it was: it is a hiccup, not a refusal, and the next restart
must be allowed to retry it.

The keys are bearer credentials for the camera's video: the file is written owner-only
from the first byte, and neither the keys nor the code are ever logged. They rest in
plaintext because the decryptor needs the raw key bytes (CRYPTO-04) -- owner-only
permissions and the add-on's backup exclusion are the controls that exist for that.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pyezvizapi.exceptions import EzvizAuthVerificationCode

from .token import warn_if_not_owner_only, write_owner_only

_LOGGER = logging.getLogger(__name__)

# One cloud request for a camera's key per day, at most: each refused one may cost the
# account owner a verification email.
CLOUD_KEY_ATTEMPT_INTERVAL = 24 * 3600.0

# How many refused elevation codes the guard remembers per camera. A user
# debugging by trying their two candidate codes in turn must not buy one cloud
# refusal (and plausibly one email) per switch.
_REFUSED_CODE_MEMORY = 3

# The digest key's size: 32 random bytes, 256 bits of HMAC key.
_DIGEST_KEY_BYTES = 32


def _as_timestamp(value: Any) -> float | None:
    """A guard entry as a timestamp, or None when it is absent or corrupt.

    Non-finite values disarmed the guard they were supposed to arm (NaN compares
    false against every interval), so they count as absent -- the honest failure
    for a corrupt entry is a retried request, not a permanently open one.
    """
    try:
        ts = float(value)
    except (TypeError, ValueError):
        return None
    return ts if math.isfinite(ts) else None


def _serial_fingerprint(serial: str) -> str:
    """A truncated digest of the serial, for the guard file: serials are identifying."""
    return hashlib.sha256(serial.encode()).hexdigest()[:16]


def _code_digest(code: str, key: bytes) -> str:
    """A keyed digest of an elevation code, for the guard file.

    The code is a credential the same way the key is, so it is stored hashed,
    never as it was typed -- the guard only needs to recognise the SAME code
    when it sees it again, not to know it. The hash is keyed (CRYPTO-02): an
    unsalted SHA-256 of a six-digit code is brute-forced offline in seconds by
    anyone who reads the guard file, backups included. The key is the
    installation's own random one, kept in a separate owner-only file that the
    add-on's backup excludes alongside the guard, so a leaked guard file alone
    reveals nothing about the codes. Digests an earlier version wrote unsalted
    simply never match again -- a one-time cost of at most one re-ask per stale
    code, bounded by the day latch the same file carries.
    """
    return hmac.new(key, code.encode(), hashlib.sha256).hexdigest()[:16]


def _refused_code_key(fingerprint: str) -> str:
    """The guard-file key holding the digests of the codes the cloud refused."""
    return f"{fingerprint}#refused-code"


def _refused_codes(record: Any) -> list[str]:
    """The remembered refused-code digests, whatever shape the file holds.

    A list is what the store writes; a bare string is the single-record shape an
    earlier version wrote, and reading it back keeps its refusals remembered.
    Anything else is damage, and damage remembers nothing.
    """
    if isinstance(record, str):
        return [record]
    if isinstance(record, list):
        return [item for item in record if isinstance(item, str)]
    return []


def _read_json(path: Path) -> dict[str, Any]:
    warn_if_not_owner_only(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # ValueError, not just JSONDecodeError: bytes that are not UTF-8 raise
        # UnicodeDecodeError, which is a ValueError too. A guard or key file
        # the store cannot read is an empty one, never a crash on start-up.
        return {}
    return data if isinstance(data, dict) else {}


class MediaKeyStore:
    """Loads and refreshes the per-camera media keys, one guarded cloud request at a time."""

    def __init__(self, path: Path, guard_path: Path) -> None:
        self._path = path
        self._guard_path = guard_path
        # The key the refused-code digests are keyed with, beside the guard file
        # it protects and excluded from backups with it (CRYPTO-02).
        self._digest_key_path = guard_path.with_name(f"{guard_path.stem}.digestkey")
        self._digest_key: bytes | None = None
        self._lock = threading.Lock()

    def _key(self) -> bytes:
        """The installation's digest key, generated on first use and kept owner-only.

        A key file that is missing or damaged is regenerated rather than fatal:
        the digests it orphaned simply never match again, which costs at most
        one re-ask per stale code under the day latch. A key that cannot be
        persisted degrades the refused-code memory for this run only -- the
        timestamp latch, keyed by serial, is unaffected -- and says so loudly.
        """
        if self._digest_key is not None:
            return self._digest_key
        try:
            key = bytes.fromhex(self._digest_key_path.read_text(encoding="ascii").strip())
            if len(key) != _DIGEST_KEY_BYTES:
                raise ValueError(f"wrong length {len(key)}")
        except (OSError, ValueError):
            key = os.urandom(_DIGEST_KEY_BYTES)
            try:
                write_owner_only(self._digest_key_path, key.hex())
            except OSError as err:
                _LOGGER.warning(
                    "The media-key digest key could not be stored in %s (%s): refused "
                    "codes will not be remembered across restarts.",
                    self._digest_key_path,
                    err,
                )
        self._digest_key = key
        return key

    @property
    def path(self) -> Path:
        """Where the keys are stored."""
        return self._path

    def get(self, serial: str) -> str | None:
        """The stored key for `serial`, or None when there is none."""
        with self._lock:
            return _read_json(self._path).get(serial) or None

    def store_local(self, serial: str, code: str) -> str:
        """Store a verification code typed in the add-on options as this camera's key.

        The code printed on the device -- or whatever the EZVIZ app now shows for it,
        since the app can change it -- is what the camera actually encrypts with, and
        the cloud's `encryptkey` can be a stale copy of an older one. So it takes
        precedence over anything stored and the cloud is never asked: no request, no
        verification email, no guard. The code itself is never logged.
        """
        with self._lock:
            keys = _read_json(self._path)
            if keys.get(serial) == code:
                # Every proxy start calls this; an unchanged code is not a write.
                return code
            keys[serial] = code
            try:
                write_owner_only(self._path, json.dumps(keys))
            except OSError as err:
                # Stored-or-not, the code is returned: this run can serve the camera
                # with it, and the next start tries to store it again.
                _LOGGER.error(
                    "Camera %s: its verification code could not be stored (%s); it "
                    "serves this run only.",
                    serial,
                    err,
                )
            _LOGGER.info(
                "Camera %s: using the verification code from the add-on options as "
                "its media key.",
                serial,
            )
            return code

    def ensure(  # noqa: PLR0911, PLR0915 - one way out and one statement per refusal shape
        self,
        client: Any,
        serial: str,
        *,
        code: str | None = None,
        now: Callable[[], float] = time.time,
    ) -> str | None:
        """Return a key for `serial`, fetching it from the cloud if it is not stored.

        Returns None -- and says why in the log -- when the request is refused or
        guarded. Never raises: a camera whose key cannot be had is a camera to serve
        un-decrypted, not a reason to keep the add-on from starting.
        """
        with self._lock:
            # Read directly rather than through `get`, which takes the same lock.
            stored = _read_json(self._path).get(serial) or None
            if stored:
                return stored

            fingerprint = _serial_fingerprint(serial)
            refused_code_key = _refused_code_key(fingerprint)
            code_digest = _code_digest(code, self._key()) if code else None
            attempts = _read_json(self._guard_path)
            if code is None:
                # The guard's check belongs to the refusal that emails the owner; a
                # code in the options is the owner answering that email, and it
                # expires in minutes.
                last = _as_timestamp(attempts.get(fingerprint))
                if last is not None and now() - last < CLOUD_KEY_ATTEMPT_INTERVAL:
                    retry_at = time.strftime(
                        "%Y-%m-%d %H:%M", time.localtime(last + CLOUD_KEY_ATTEMPT_INTERVAL)
                    )
                    _LOGGER.warning(
                        "Camera %s: the cloud was asked for its media key less than a "
                        "day ago and it wanted a verification code; not asking again "
                        "before %s. Fill the media_key_code option with the code from "
                        "EZVIZ's email to pass the check.",
                        serial,
                        retry_at,
                    )
                    return None
            elif code_digest in _refused_codes(attempts.get(refused_code_key)):
                # The minutes-fresh argument covers a code answering a fresh email,
                # not one the cloud already refused: a wrong or stale code left in
                # the options would re-ask on every restart, and each refusal may
                # cost the owner another email. Every code the cloud refused is
                # remembered, so alternating between two wrong ones buys nothing
                # either; a code the guard has never seen -- the owner answering a
                # new email -- still asks at once.
                last = _as_timestamp(attempts.get(fingerprint))
                if last is not None and now() - last < CLOUD_KEY_ATTEMPT_INTERVAL:
                    retry_at = time.strftime(
                        "%Y-%m-%d %H:%M", time.localtime(last + CLOUD_KEY_ATTEMPT_INTERVAL)
                    )
                    _LOGGER.warning(
                        "Camera %s: the cloud already refused this media_key_code; "
                        "not asking again with the same one before %s. The code "
                        "EZVIZ emails expires in minutes: put a fresh one in "
                        "media_key_code, or set the camera's verification_code.",
                        serial,
                        retry_at,
                    )
                    return None

            # Latched before every request, code or not, so a crash mid-request cannot
            # turn a restart loop into a cloud-spamming loop, and a refusal answered
            # with a stale code re-arms the time the owner then has to wait out. What
            # was there before the request is remembered: a failure that sends no
            # email puts it back exactly as it was, so a first attempt that died on
            # the network does not arm a guard whose day the owner then waits out.
            previous = attempts.get(fingerprint)
            attempts[fingerprint] = now()
            try:
                write_owner_only(self._guard_path, json.dumps(attempts))
            except OSError as err:
                _LOGGER.warning(
                    "Camera %s: the key-fetch guard could not be written (%s); "
                    "asking the cloud anyway.",
                    serial,
                    err,
                )

            _LOGGER.info("Camera %s: asking the EZVIZ cloud for its media key.", serial)
            try:
                key = client.get_cam_key(serial, smscode=code or None)
            except EzvizAuthVerificationCode as err:
                if code_digest is not None:
                    # Remember WHICH code was refused, hashed: a restart loop with
                    # the same stale code in the options must not re-ask per
                    # cycle. The latch above already holds the day this refusal
                    # bought; this record is what makes it apply to the code too.
                    try:
                        guard = _read_json(self._guard_path)
                        remembered = _refused_codes(guard.get(refused_code_key))
                        remembered.append(code_digest)
                        guard[refused_code_key] = remembered[-_REFUSED_CODE_MEMORY:]
                        write_owner_only(self._guard_path, json.dumps(guard))
                    except (OSError, ValueError) as err:
                        # Said, not swallowed: a guard that silently failed to
                        # persist is a re-ask storm with no line explaining it.
                        _LOGGER.warning(
                            "Camera %s: the refused-code record could not be "
                            "written (%s); a restart with the same code will ask "
                            "the cloud again.",
                            serial,
                            err,
                        )
                _LOGGER.error(
                    "Camera %s: the cloud wants a verification code before releasing "
                    "the media key (%s). EZVIZ has sent one to the account owner: put it "
                    "in the media_key_code option and restart the add-on. Without it an "
                    "encrypted camera's video cannot be served.",
                    serial,
                    err,
                )
                return None
            except Exception as err:  # noqa: BLE001 - survived, logged and retried
                # Anything else -- the cloud unreachable, a timeout, the library's HTTP
                # plumbing -- is a hiccup, not a refusal: nothing was emailed, so the
                # guard goes back to what it was before the request. An earlier
                # refusal's latch survives that (the email it cost is already paid),
                # and a first attempt that died on the network arms nothing.
                _LOGGER.warning(
                    "Camera %s: could not get the media key (%s); will try again on the "
                    "next restart.",
                    serial,
                    err,
                )
                self._restore_guard(fingerprint, previous)
                return None
            if not key or not isinstance(key, str):
                _LOGGER.warning("Camera %s: the cloud returned no media key.", serial)
                self._restore_guard(fingerprint, previous)
                return None

            keys = _read_json(self._path)
            keys[serial] = key
            try:
                write_owner_only(self._path, json.dumps(keys))
            except OSError as err:
                _LOGGER.error(
                    "Camera %s: the media key could not be stored (%s); it serves this "
                    "run only.",
                    serial,
                    err,
                )
            self._unlatch(fingerprint)
            _LOGGER.info("Camera %s: media key stored.", serial)
            return key

    def _restore_guard(self, fingerprint: str, previous: Any) -> None:
        """Put the guard back the way the request found it.

        A failure that sent no email must not arm the guard: whatever the
        request overwrote -- an earlier refusal's latch, or nothing -- is what
        goes back, so the next restart retries a hiccup and still waits out a
        refusal that cost the owner an email.
        """
        if previous is None:
            self._unlatch(fingerprint)
            return
        try:
            attempts = _read_json(self._guard_path)
            attempts[fingerprint] = previous
            write_owner_only(self._guard_path, json.dumps(attempts))
        except (OSError, ValueError):
            # Nothing to restore that a writable guard file would not fix, and the
            # store has to keep working for the cameras whose keys it already holds.
            pass

    def _unlatch(self, fingerprint: str) -> None:
        """Open the guard again: whatever latched it did not end in an email."""
        try:
            attempts = _read_json(self._guard_path)
            removed = attempts.pop(fingerprint, None) is not None
            removed = attempts.pop(_refused_code_key(fingerprint), None) is not None or removed
            if removed:
                write_owner_only(self._guard_path, json.dumps(attempts))
        except (OSError, ValueError):
            # Nothing to unlatch that a writable guard file would not fix, and the
            # store has to keep working for the cameras whose keys it already holds.
            pass

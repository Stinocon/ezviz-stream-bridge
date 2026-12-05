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
un-latches again: it is a hiccup, not a refusal, and the next restart must be allowed
to retry it.

The keys are bearer credentials for the camera's video: the file is written owner-only
from the first byte, and neither the keys nor the code are ever logged.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pyezvizapi.exceptions import EzvizAuthVerificationCode

_LOGGER = logging.getLogger(__name__)

# One cloud request for a camera's key per day, at most: each refused one may cost the
# account owner a verification email.
CLOUD_KEY_ATTEMPT_INTERVAL = 24 * 3600.0


def _as_timestamp(value: Any) -> float | None:
    """A guard entry as a timestamp, or None when it is absent or corrupt."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _serial_fingerprint(serial: str) -> str:
    """A truncated digest of the serial, for the guard file: serials are identifying."""
    return hashlib.sha256(serial.encode()).hexdigest()[:16]


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json_owner_only(path: Path, payload: dict[str, Any]) -> None:
    """Write a small JSON file owner-only and atomically: the token module's discipline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    owned = False
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            owned = True
            handle.write(json.dumps(payload))
    except BaseException:
        if not owned:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)
        raise
    os.chmod(temporary, 0o600)
    temporary.replace(path)


class MediaKeyStore:
    """Loads and refreshes the per-camera media keys, one guarded cloud request at a time."""

    def __init__(self, path: Path, guard_path: Path) -> None:
        self._path = path
        self._guard_path = guard_path
        self._lock = threading.Lock()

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
                _write_json_owner_only(self._path, keys)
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

    def ensure(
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

            # Latched before every request, code or not, so a crash mid-request cannot
            # turn a restart loop into a cloud-spamming loop, and a refusal answered
            # with a stale code re-arms the time the owner then has to wait out. A
            # failure that sends no email removes it again below.
            attempts[fingerprint] = now()
            try:
                _write_json_owner_only(self._guard_path, attempts)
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
                # plumbing -- is a hiccup, not a refusal: nothing was emailed, so a
                # codeless guard opens again and the next restart may retry. An attempt
                # that carried a code keeps whatever was latched: erasing an earlier
                # refusal's latch from behind a stale code would forgive an email the
                # owner already paid for.
                _LOGGER.warning(
                    "Camera %s: could not get the media key (%s); will try again on the "
                    "next restart.",
                    serial,
                    err,
                )
                if code is None:
                    self._unlatch(fingerprint)
                return None
            if not key or not isinstance(key, str):
                _LOGGER.warning("Camera %s: the cloud returned no media key.", serial)
                if code is None:
                    self._unlatch(fingerprint)
                return None

            keys = _read_json(self._path)
            keys[serial] = key
            try:
                _write_json_owner_only(self._path, keys)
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

    def _unlatch(self, fingerprint: str) -> None:
        """Open the guard again: whatever latched it did not end in an email."""
        try:
            attempts = _read_json(self._guard_path)
            if attempts.pop(fingerprint, None) is not None:
                _write_json_owner_only(self._guard_path, attempts)
        except OSError:
            # Nothing to unlatch that a writable guard file would not fix, and the
            # store has to keep working for the cameras whose keys it already holds.
            pass

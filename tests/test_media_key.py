"""Tests for fetching and keeping the camera media keys.

The properties that have to hold: the key is fetched once and stored owner-only, a
refused request (the cloud may email the owner a code) latches a per-camera guard for a
day, and the elevation code from that email is passed through when the user supplies
it. Neither the keys nor the code are ever logged.
"""

from __future__ import annotations

import hashlib
import json
import logging
import stat
from pathlib import Path

import pytest
from pyezvizapi.exceptions import EzvizAuthVerificationCode, PyEzvizError

from ezviz_stream_bridge.media_key import CLOUD_KEY_ATTEMPT_INTERVAL, MediaKeyStore

SERIAL = "BB1234567"


class FakeClient:
    def __init__(self, *, key: str | None = "the-media-key", fail_with: Exception | None = None):
        self.key = key
        self.fail_with = fail_with
        self.calls: list[dict[str, object]] = []

    def get_cam_key(self, serial: str, smscode: str | int | None = None) -> str:
        self.calls.append({"serial": serial, "smscode": smscode})
        if self.fail_with is not None:
            raise self.fail_with
        assert self.key is not None
        return self.key


def _store(tmp_path: Path) -> MediaKeyStore:
    return MediaKeyStore(tmp_path / "keys.json", tmp_path / "attempts.json")


def test_a_fetched_key_is_stored_owner_only_and_returned(tmp_path: Path) -> None:
    store = _store(tmp_path)
    client = FakeClient()

    assert store.ensure(client, SERIAL) == "the-media-key"

    assert store.get(SERIAL) == "the-media-key"
    assert stat.S_IMODE((tmp_path / "keys.json").stat().st_mode) == 0o600
    # A fingerprint, not the serial, in the guard file.
    assert SERIAL not in (tmp_path / "attempts.json").read_text()


def test_a_stored_key_means_no_cloud_request(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.ensure(FakeClient(), SERIAL)
    client = FakeClient()

    assert store.ensure(client, SERIAL) == "the-media-key"
    assert client.calls == []


def test_a_refused_request_latches_the_guard_for_a_day(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    store = _store(tmp_path)
    now = 1_000_000.0
    refused = FakeClient(fail_with=EzvizAuthVerificationCode("MFA code required"))
    later = FakeClient()

    assert store.ensure(refused, SERIAL, now=lambda: now) is None
    # One day later minus a second: still guarded.
    assert store.ensure(later, SERIAL, now=lambda: now + CLOUD_KEY_ATTEMPT_INTERVAL - 1) is None
    assert later.calls == []
    assert any("media_key_code" in record.getMessage() for record in caplog.records)


def test_the_guard_is_latched_before_the_request_not_after(tmp_path: Path) -> None:
    """A crash mid-request must not bypass the guard on the next start."""
    store = _store(tmp_path)

    class Crashing(FakeClient):
        def get_cam_key(self, serial: str, smscode: str | int | None = None) -> str:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        store.ensure(Crashing(), SERIAL, now=lambda: 1_000_000.0)

    client = FakeClient()
    assert store.ensure(client, SERIAL, now=lambda: 1_000_000.0 + 10) is None
    assert client.calls == []


def test_an_elevation_code_is_passed_to_the_cloud(tmp_path: Path) -> None:
    store = _store(tmp_path)
    client = FakeClient()

    store.ensure(client, SERIAL, code="123456", now=lambda: 0.0)

    assert client.calls == [{"serial": SERIAL, "smscode": "123456"}]


def test_a_transient_error_does_not_latch_the_guard(tmp_path: Path) -> None:
    """A failure that sent no email opens the guard again: the retry is allowed."""
    store = _store(tmp_path)
    failing = FakeClient(fail_with=PyEzvizError("cloud had a bad moment"))
    working = FakeClient()

    assert store.ensure(failing, SERIAL, now=lambda: 1_000_000.0) is None
    assert store.ensure(working, SERIAL, now=lambda: 1_000_000.0 + 1) == "the-media-key"


def test_the_keys_file_is_valid_json(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.ensure(FakeClient(key="SECRETKEY"), SERIAL, now=lambda: 0.0)

    data = json.loads((tmp_path / "keys.json").read_text())
    assert data == {SERIAL: "SECRETKEY"}


def test_the_guard_never_blocks_the_elevation_code(tmp_path: Path) -> None:
    """The code from the email answers the refusal the guard exists for, and it expires
    in minutes: a restart with it filled in asks the cloud regardless of the latch."""
    store = _store(tmp_path)
    refused = FakeClient(fail_with=EzvizAuthVerificationCode("MFA code required"))
    answering = FakeClient()

    assert store.ensure(refused, SERIAL, now=lambda: 1_000_000.0) is None
    assert (
        store.ensure(answering, SERIAL, code="654321", now=lambda: 1_000_000.0 + 60)
        == "the-media-key"
    )
    assert answering.calls == [{"serial": SERIAL, "smscode": "654321"}]


def test_an_unreachable_cloud_is_survived_and_retried(tmp_path: Path) -> None:
    """The store's contract is to never raise: a dead connection is a None today, and
    a working one tomorrow -- not a crash loop for every camera the add-on serves."""
    store = _store(tmp_path)
    dead = FakeClient(fail_with=ConnectionError("cloud dropped the connection"))
    working = FakeClient()

    assert store.ensure(dead, SERIAL, now=lambda: 1_000_000.0) is None
    assert store.ensure(working, SERIAL, now=lambda: 1_000_000.0 + 1) == "the-media-key"


def test_a_corrupt_guard_entry_does_not_crash_the_store(tmp_path: Path) -> None:
    store = _store(tmp_path)
    (tmp_path / "attempts.json").write_text(json.dumps({"deadbeef": "yesterday"}))

    client = FakeClient()

    assert store.ensure(client, SERIAL, now=lambda: 1_000_000.0) == "the-media-key"


def test_the_keys_and_codes_are_never_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The keys are bearer credentials for the camera's video; the log never sees one,
    nor the elevation code, whatever the cloud does."""
    caplog.set_level(logging.INFO)
    store = _store(tmp_path)
    secret = "SECRETKEY"  # noqa: S105 - a test media key
    code = "998877"  # noqa: S105 - a test elevation code

    store.ensure(FakeClient(key=secret), SERIAL, now=lambda: 1_000_000.0)
    store.ensure(FakeClient(key=secret), "CC7654321", code=code, now=lambda: 1_000_000.0)
    store.ensure(
        FakeClient(fail_with=EzvizAuthVerificationCode("MFA code required")),
        "DD7654321",
        now=lambda: 1_000_000.0,
    )
    store.ensure(FakeClient(fail_with=PyEzvizError("resultCode 2009")), "EE7654321")

    for record in caplog.records:
        assert secret not in record.getMessage()
        assert code not in record.getMessage()


def test_a_stale_code_cannot_erase_an_earlier_refusals_latch(tmp_path: Path) -> None:
    """The latch an email paid for outlives a wrong answer to it.

    The user fills the code, the code is wrong or expired, the cloud is having a bad
    moment -- whatever happened, that attempt must not open the guard for the
    codeless restarts that follow it, or a stale code in the options would cost the
    owner another email the moment it is removed.
    """
    store = _store(tmp_path)
    refused = FakeClient(fail_with=EzvizAuthVerificationCode("MFA code required"))
    stale = FakeClient(fail_with=PyEzvizError("cloud had a bad moment"))
    codeless = FakeClient()

    assert store.ensure(refused, SERIAL, now=lambda: 1_000_000.0) is None
    assert store.ensure(stale, SERIAL, code="000000", now=lambda: 1_000_000.0 + 60) is None
    # The stale-code attempt is gone; the refusal's latch is not.
    assert store.ensure(codeless, SERIAL, now=lambda: 1_000_000.0 + 120) is None
    assert codeless.calls == []


def test_a_typed_code_is_stored_owner_only_and_wins_over_a_fetched_key(
    tmp_path: Path,
) -> None:
    """The cloud's copy can be stale; the code typed in the options is the truth."""
    store = _store(tmp_path)
    store.ensure(FakeClient(), SERIAL)

    assert store.store_local(SERIAL, "the-printed-code") == "the-printed-code"

    assert store.get(SERIAL) == "the-printed-code"
    assert stat.S_IMODE((tmp_path / "keys.json").stat().st_mode) == 0o600


def test_a_network_failure_behind_a_code_does_not_arm_the_guard(tmp_path: Path) -> None:
    """Regression: a code-carrying request that died on the network used to latch.

    The latch costs the owner a day of "the cloud wanted a verification code" --
    for an email the cloud never sent. A failure that is not a refusal now puts
    the guard back the way it was: nothing before, nothing after.
    """
    store = _store(tmp_path)
    failing = FakeClient(fail_with=ConnectionError("network is unreachable"))

    assert store.ensure(failing, SERIAL, code="123456", now=lambda: 1_000_000.0) is None

    # No refusal happened, so no day-long wait: a retry is allowed at once.
    working = FakeClient()
    assert store.ensure(working, SERIAL, code="123456", now=lambda: 1_000_000.0 + 1) == (
        "the-media-key"
    )


def test_a_network_failure_keeps_an_earlier_refusals_latch(tmp_path: Path) -> None:
    """The email an earlier refusal cost is already paid for; a hiccup does not forgive it."""
    store = _store(tmp_path)
    refused = FakeClient(fail_with=EzvizAuthVerificationCode("code required"))
    assert store.ensure(refused, SERIAL, now=lambda: 1_000_000.0) is None

    failing = FakeClient(fail_with=ConnectionError("network is unreachable"))
    assert (
        store.ensure(failing, SERIAL, code="123456", now=lambda: 1_000_000.0 + 10) is None
    )
    # The earlier refusal's day still runs.
    later = FakeClient()
    assert store.ensure(later, SERIAL, now=lambda: 1_000_000.0 + 20) is None
    assert (
        store.ensure(FakeClient(), SERIAL, now=lambda: 1_000_000.0 + CLOUD_KEY_ATTEMPT_INTERVAL)
        == "the-media-key"
    )


def test_a_guard_file_that_is_not_utf8_disarms_instead_of_crashing(tmp_path: Path) -> None:
    """Regression: undecodable guard bytes once escaped the store's handler.

    UnicodeDecodeError is a ValueError, not an OSError: a bit-rotted guard file
    used to take the store down with it, and with it every camera's key fetch.
    """
    (tmp_path / "attempts.json").write_bytes(b"\xff\xfe\x00\x01")
    store = _store(tmp_path)

    assert store.ensure(FakeClient(), SERIAL, now=lambda: 0.0) == "the-media-key"


def test_a_refused_code_is_not_retried_before_the_day_is_out(tmp_path: Path) -> None:
    """A stale code left in the options cannot re-ask the cloud on every restart.

    The code bypasses the day-guard because the owner answering the email has
    minutes to do it in -- but that argument covers a FRESH code, not one the
    cloud already refused. A wrong or stale code sitting in the options re-asked
    on every proxy start, and each refusal may cost the owner another email.
    The guard now remembers the code it refused (hashed) and gives a repeated
    one the same day it gives the codeless request.
    """
    store = _store(tmp_path)
    refused = FakeClient(fail_with=EzvizAuthVerificationCode("MFA code required"))

    assert store.ensure(refused, SERIAL, code="654321", now=lambda: 1_000_000.0) is None
    assert len(refused.calls) == 1

    # The same code, an hour later: the cloud already refused it once.
    assert store.ensure(refused, SERIAL, code="654321", now=lambda: 1_000_000.0 + 3600) is None
    assert len(refused.calls) == 1, "a repeated refused code must not reach the cloud"

    # A different code is the owner answering a fresh email: it asks.
    assert store.ensure(refused, SERIAL, code="654322", now=lambda: 1_000_000.0 + 3660) is None
    assert len(refused.calls) == 2


def test_alternating_two_wrong_codes_does_not_re_ask_the_cloud(tmp_path: Path) -> None:
    """The guard remembers every code it refused, not just the last one.

    A single-slot record was defeated by alternation: refuse C1, refuse C2, and
    C1 is forgotten -- one cloud refusal per switch, which is exactly the storm
    the guard exists for, reached by a user trying their two candidate codes
    in turn.
    """
    store = _store(tmp_path)
    refused = FakeClient(fail_with=EzvizAuthVerificationCode("MFA code required"))

    for code in ("111111", "222222", "111111", "222222"):
        assert store.ensure(refused, SERIAL, code=code, now=lambda: 1_000_000.0) is None

    assert len(refused.calls) == 2, "the second round of each code must not re-ask"


def test_refused_code_digests_are_keyed_and_the_key_file_is_separate(tmp_path: Path) -> None:
    """CRYPTO-02: an unsalted hash of a six-digit code is brute-forced offline
    in seconds by anyone who reads the guard file -- backups included. The
    digest is keyed with the installation's own random key, kept in a separate
    owner-only file beside the guard, so a leaked guard file alone reveals
    nothing about the codes."""
    store = _store(tmp_path)
    refused = FakeClient(fail_with=EzvizAuthVerificationCode("MFA code required"))

    assert store.ensure(refused, SERIAL, code="654321", now=lambda: 1_000_000.0) is None

    guard = (tmp_path / "attempts.json").read_text()
    assert hashlib.sha256(b"654321").hexdigest()[:16] not in guard, "unsalted digest"
    assert "654321" not in guard

    key_file = tmp_path / "attempts.digestkey"
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
    assert len(bytes.fromhex(key_file.read_text().strip())) == 32

    # A new store instance -- the next process or restart -- still recognises
    # the refused code, because the key persisted: the repeated code must not
    # reach the cloud again.
    again = _store(tmp_path)
    later = FakeClient(fail_with=EzvizAuthVerificationCode("MFA code required"))
    assert again.ensure(later, SERIAL, code="654321", now=lambda: 1_000_000.0 + 3600) is None
    assert later.calls == []

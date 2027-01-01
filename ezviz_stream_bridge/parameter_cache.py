"""The parameter sets each camera's stream opened with, kept for the sessions that join it later.

A camera keeps one stream running across sessions, and a session that joins it mid-GOP gets
slices with no parameter set to open them by. The cache is how such a join is served: per
serial, never expiring -- a camera does not change its sets between sessions of the same
stream, and the next session that opens one overwrites the entry. Two kinds, because the two
transports need different things handed over: an RTP join gets an Annex-B prelude for the codec
it was identified from, an MPEG-PS join the sets wrapped in a pack of their own.

Until 0.5.4 the cache lived in memory only, so every proxy restart started cold again: a
CPD5 doorbell's sets arrive rarely (two sessions in seven hours, measured 2026-12-31), and the
ones a session had just learned died with the process. The proxy is started with
`--parameter-cache-file` and the cache is written there on every remember, so a restart
inherits what earlier sessions paid for.

Split out of `session.py` in 0.1.18. What goes in is still decided there: only sets the
stream actually opened with, and for MPEG-PS only sets that read (see `hevc.py`).
"""

from __future__ import annotations

import base64
import json
import logging
import threading
from pathlib import Path
from typing import Any

from .mpeg_ps import ParameterSets as PsParameterSets
from .token import interprocess_lock, write_owner_only

_LOGGER = logging.getLogger(__name__)

# The parameter sets a camera's stream opened with, kept per serial for the sessions that join
# the same stream mid-GOP and get none of their own. One entry per camera, overwritten every
# time a session opens a stream, guarded because one camera can serve several sessions at once.
_PARAMETER_SETS: dict[str, tuple[str, int, bytes]] = {}
_PARAMETER_SETS_LOCK = threading.Lock()
_PS_PARAMETER_SETS: dict[str, PsParameterSets] = {}
# Where the cache is persisted, when the proxy was given a file; None keeps it in memory.
_CACHE_FILE: Path | None = None
# The serials this process has itself learned sets for since the last write: only these
# are laid over the file. One proxy process runs per camera, so rewriting the whole
# in-memory cache would erase what the other cameras' proxies had written.
_DIRTY_RTP: set[str] = set()
_DIRTY_PS: set[str] = set()

# Real parameter sets are a few hundred bytes; the bound keeps a relay that sends
# set-shaped units from growing a per-camera entry without limit (CACHE-02).
_MAX_PRELUDE_BYTES = 64 * 1024

# The on-disk format version. Bumped when the validation behind the entries
# changes, so a cache written under weaker rules is discarded instead of served
# (F13: entries are not re-validated on load).
_CACHE_FORMAT_VERSION = 2


def use_file(path: Path) -> None:
    """Load the sets a previous run stored in `path`, and save to it on every remember.

    A file that cannot be read is an empty cache, never a failure: the cache is an
    optimisation over the camera's own next keyframe, not state the session depends on.
    """
    global _CACHE_FILE  # noqa: PLW0603 - bound once at proxy start, like the caches themselves
    with _PARAMETER_SETS_LOCK:
        _CACHE_FILE = path
        _load_locked(path)


def _load_locked(path: Path) -> None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(raw, dict):
        return
    if raw.get("v") != _CACHE_FORMAT_VERSION:
        # A cache written by a version whose set validation was weaker keeps
        # feeding ciphertext to every join after the upgrade (F13): entries are
        # not re-validated on load, so the format version is the gate. The cache
        # is an optimisation over the camera's next keyframe -- starting cold
        # once costs a wait, serving poison costs a broken picture.
        return
    rtp = raw.get("rtp")
    if isinstance(rtp, dict):
        for serial, entry in rtp.items():
            decoded = _decode_rtp_entry(entry)
            if decoded is not None:
                _PARAMETER_SETS[serial] = decoded
    ps = raw.get("ps")
    if isinstance(ps, dict):
        for serial, entry in ps.items():
            decoded_ps = _decode_ps_entry(entry)
            if decoded_ps is not None:
                _PS_PARAMETER_SETS[serial] = decoded_ps


def _decode_rtp_entry(entry: Any) -> tuple[str, int, bytes] | None:
    if not isinstance(entry, dict):
        return None
    codec = entry.get("codec")
    payload_type = entry.get("payload_type")
    prelude = _decode_b64(entry.get("prelude"))
    if not isinstance(codec, str) or not isinstance(payload_type, int) or prelude is None:
        return None
    return codec, payload_type, prelude


def _decode_ps_entry(entry: Any) -> PsParameterSets | None:
    if not isinstance(entry, dict):
        return None
    codec = entry.get("codec")
    stream_id = entry.get("stream_id")
    pack_header = _decode_b64(entry.get("pack_header"))
    vps = _decode_units(entry.get("vps"))
    sps = _decode_units(entry.get("sps"))
    pps = _decode_units(entry.get("pps"))
    if (
        not isinstance(codec, str)
        or not isinstance(stream_id, int)
        or pack_header is None
        or vps is None
        or sps is None
        or pps is None
    ):
        return None
    return PsParameterSets(stream_id, pack_header, vps, sps, pps, codec=codec)


def _decode_units(value: Any) -> tuple[bytes, ...] | None:
    if not isinstance(value, list):
        return None
    units: list[bytes] = []
    for item in value:
        decoded = _decode_b64(item)
        if decoded is None:
            return None
        units.append(decoded)
    return tuple(units)


def _decode_b64(value: Any) -> bytes | None:
    if not isinstance(value, str):
        return None
    try:
        return base64.b64decode(value, validate=True)
    except ValueError:
        return None


def _encode(sets: PsParameterSets) -> dict[str, Any]:
    return {
        "codec": sets.codec,
        "stream_id": sets.stream_id,
        "pack_header": base64.b64encode(sets.pack_header).decode("ascii"),
        "vps": [base64.b64encode(unit).decode("ascii") for unit in sets.vps],
        "sps": [base64.b64encode(unit).decode("ascii") for unit in sets.sps],
        "pps": [base64.b64encode(unit).decode("ascii") for unit in sets.pps],
    }


def _save_locked() -> None:
    """Merge the entries this process learned into the file, atomically; a failed write is
    logged, not raised.

    Read-merge-write, not write: one proxy process runs per camera and each learns only its
    own serial, so writing its in-memory cache alone would erase the entries every other
    camera's proxy had written. The file is read back, this process's *dirty* serials are
    laid over it, and the result replaces it in one `os.replace`, so a camera's write
    leaves every other camera's latest entry alone (and a serial a sibling wrote after
    this process loaded is never rolled back to the copy it holds in memory).

    The whole read-merge-write runs under the interprocess lock: without it, two proxies
    that read the file at the same moment and write one after the other still lose an
    entry -- the second writer merges over the first's stale read. The lock file sits
    beside the cache and carries nothing.
    """
    if _CACHE_FILE is None:
        return
    try:
        with interprocess_lock(_CACHE_FILE):
            _save_merged(_CACHE_FILE)
    except OSError as err:
        # The lock file cannot be created either when the directory is
        # unwritable: same contract as a failed write -- logged, not raised,
        # and the dirty entries stay dirty for the next remember.
        _LOGGER.warning("The parameter-set cache could not be written to %s (%s)", _CACHE_FILE, err)


def _save_merged(path: Path) -> None:
    """The read-merge-write itself; runs under the interprocess lock, caller's."""
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        existing = {}
    if not isinstance(existing, dict) or existing.get("v") != _CACHE_FORMAT_VERSION:
        # A file written under an older format is not merged forward: its entries
        # were validated by weaker rules and must not survive the upgrade (F13).
        existing = {}
    rtp = existing.get("rtp")
    ps = existing.get("ps")
    payload: dict[str, Any] = {
        "v": _CACHE_FORMAT_VERSION,
        "rtp": dict(rtp) if isinstance(rtp, dict) else {},
        "ps": dict(ps) if isinstance(ps, dict) else {},
    }
    for serial in _DIRTY_RTP:
        codec, payload_type, prelude = _PARAMETER_SETS[serial]
        payload["rtp"][serial] = {
            "codec": codec,
            "payload_type": payload_type,
            "prelude": base64.b64encode(prelude).decode("ascii"),
        }
    for serial in _DIRTY_PS:
        payload["ps"][serial] = _encode(_PS_PARAMETER_SETS[serial])
    try:
        # The same discipline as every other file the bridge writes (token.py's
        # write_owner_only): a unique O_EXCL temporary name, so the per-camera proxy
        # processes that all write this shared file cannot collide on one fixed tmp
        # name mid-write, owner-only from the first byte, fsync before the rename.
        write_owner_only(path, json.dumps(payload))
    except OSError as err:
        _LOGGER.warning("The parameter-set cache could not be written to %s (%s)", path, err)
        return
    _DIRTY_RTP.clear()
    _DIRTY_PS.clear()


def remember(serial: str, codec: str, payload_type: int, prelude: bytes) -> None:
    """Keep the Annex-B parameter sets an RTP stream of `serial` opened with."""
    if len(prelude) > _MAX_PRELUDE_BYTES:
        # Real sets are a few hundred bytes. A relay that keeps sending set-shaped
        # units must not turn the cache into an unbounded per-camera blob that is
        # persisted and re-loaded at every proxy start.
        _LOGGER.warning(
            "Parameter-set prelude for %s is %d bytes, over the %d-byte cache bound: not cached.",
            serial,
            len(prelude),
            _MAX_PRELUDE_BYTES,
        )
        return
    with _PARAMETER_SETS_LOCK:
        _PARAMETER_SETS[serial] = (codec, payload_type, prelude)
        _DIRTY_RTP.add(serial)
        _save_locked()


def cached(serial: str) -> tuple[str, int, bytes] | None:
    """The codec, payload type and Annex-B prelude an RTP stream of `serial` opened with."""
    with _PARAMETER_SETS_LOCK:
        return _PARAMETER_SETS.get(serial)


def remember_ps(serial: str, sets: PsParameterSets) -> None:
    """Keep the parameter sets, and their PS framing, an MPEG-PS stream opened with."""
    size = len(sets.pack_header) + sum(
        len(unit) for unit in (*sets.vps, *sets.sps, *sets.pps)
    )
    if size > _MAX_PRELUDE_BYTES:
        _LOGGER.warning(
            "Parameter sets for %s are %d bytes, over the %d-byte cache bound: not cached.",
            serial,
            size,
            _MAX_PRELUDE_BYTES,
        )
        return
    with _PARAMETER_SETS_LOCK:
        _PS_PARAMETER_SETS[serial] = sets
        _DIRTY_PS.add(serial)
        _save_locked()


def cached_ps(serial: str) -> PsParameterSets | None:
    """The parameter sets an MPEG-PS stream of `serial` opened with, if any."""
    with _PARAMETER_SETS_LOCK:
        return _PS_PARAMETER_SETS.get(serial)


def clear() -> None:
    """Forget every camera's sets, the dirty marks, and the file they were persisted to.

    For tests: a warm cache would make one depend on another, and the file binding would
    leak one test's temporary directory into the next.
    """
    global _CACHE_FILE  # noqa: PLW0603 - the same binding as `use_file` clears
    with _PARAMETER_SETS_LOCK:
        _PARAMETER_SETS.clear()
        _PS_PARAMETER_SETS.clear()
        _DIRTY_RTP.clear()
        _DIRTY_PS.clear()
        _CACHE_FILE = None

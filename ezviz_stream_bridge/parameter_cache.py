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
import os
import threading
from pathlib import Path
from typing import Any

from .mpeg_ps import ParameterSets as PsParameterSets

_LOGGER = logging.getLogger(__name__)

# The parameter sets a camera's stream opened with, kept per serial for the sessions that join
# the same stream mid-GOP and get none of their own. One entry per camera, overwritten every
# time a session opens a stream, guarded because one camera can serve several sessions at once.
_PARAMETER_SETS: dict[str, tuple[str, int, bytes]] = {}
_PARAMETER_SETS_LOCK = threading.Lock()
_PS_PARAMETER_SETS: dict[str, PsParameterSets] = {}
# Where the cache is persisted, when the proxy was given a file; None keeps it in memory.
_CACHE_FILE: Path | None = None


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
    """Write the whole cache to its file, atomically; a failed write is logged, not raised."""
    if _CACHE_FILE is None:
        return
    payload = {
        "rtp": {
            serial: {
                "codec": codec,
                "payload_type": payload_type,
                "prelude": base64.b64encode(prelude).decode("ascii"),
            }
            for serial, (codec, payload_type, prelude) in _PARAMETER_SETS.items()
        },
        "ps": {serial: _encode(sets) for serial, sets in _PS_PARAMETER_SETS.items()},
    }
    tmp = _CACHE_FILE.with_name(_CACHE_FILE.name + ".tmp")
    try:
        with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as handle:
            json.dump(payload, handle)
        os.replace(tmp, _CACHE_FILE)
    except OSError as err:
        _LOGGER.warning("The parameter-set cache could not be written to %s (%s)", _CACHE_FILE, err)


def remember(serial: str, codec: str, payload_type: int, prelude: bytes) -> None:
    """Keep the Annex-B parameter sets an RTP stream of `serial` opened with."""
    with _PARAMETER_SETS_LOCK:
        _PARAMETER_SETS[serial] = (codec, payload_type, prelude)
        _save_locked()


def cached(serial: str) -> tuple[str, int, bytes] | None:
    """The codec, payload type and Annex-B prelude an RTP stream of `serial` opened with."""
    with _PARAMETER_SETS_LOCK:
        return _PARAMETER_SETS.get(serial)


def remember_ps(serial: str, sets: PsParameterSets) -> None:
    """Keep the parameter sets, and their PS framing, an MPEG-PS stream opened with."""
    with _PARAMETER_SETS_LOCK:
        _PS_PARAMETER_SETS[serial] = sets
        _save_locked()


def cached_ps(serial: str) -> PsParameterSets | None:
    """The parameter sets an MPEG-PS stream of `serial` opened with, if any."""
    with _PARAMETER_SETS_LOCK:
        return _PS_PARAMETER_SETS.get(serial)


def clear() -> None:
    """Forget every camera's sets and the file they were persisted to.

    For tests: a warm cache would make one depend on another, and the file binding would
    leak one test's temporary directory into the next.
    """
    global _CACHE_FILE  # noqa: PLW0603 - the same binding as `use_file` clears
    with _PARAMETER_SETS_LOCK:
        _PARAMETER_SETS.clear()
        _PS_PARAMETER_SETS.clear()
        _CACHE_FILE = None

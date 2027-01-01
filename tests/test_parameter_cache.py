"""The parameter-set cache: per camera, and now across restarts.

What is pinned here is the persistence contract the CPD5 failure paid for: the sets a session
learns from a camera's keyframe outlive the proxy process, so the next start serves a mid-GOP
join from them instead of waiting for another keyframe (0.5.4).
"""

from __future__ import annotations

import json
from pathlib import Path

from ezviz_stream_bridge import parameter_cache
from ezviz_stream_bridge.mpeg_ps import ParameterSets

_SERIAL = "BK2099082-BK2096757"
_PACK = bytes.fromhex("000001ba2100010001c33367")
_SPS = b"\x00\x00\x00\x01\x67\x42\x00\x1e\x95\xa8\xc0\x4b\x20"
_PPS = b"\x00\x00\x00\x01\x68\xee\x31\x12"


def _ps_sets() -> ParameterSets:
    return ParameterSets(
        stream_id=0xE0,
        pack_header=_PACK,
        vps=(),
        sps=(_SPS,),
        pps=(_PPS,),
        codec="h264",
    )


def _restart(cache_file: Path) -> None:
    """Drop the in-memory cache and load it again the way a fresh proxy process would."""
    parameter_cache.clear()
    parameter_cache.use_file(cache_file)


def test_remembered_rtp_sets_survive_a_restart(tmp_path: Path) -> None:
    cache_file = tmp_path / "ezviz_parameter_sets.json"
    parameter_cache.clear()
    parameter_cache.use_file(cache_file)
    parameter_cache.remember(_SERIAL, "h264", 96, b"\x00\x00\x00\x01\x67\x42")
    parameter_cache.clear()

    parameter_cache.use_file(cache_file)

    assert parameter_cache.cached(_SERIAL) == ("h264", 96, b"\x00\x00\x00\x01\x67\x42")


def test_remembered_ps_sets_survive_a_restart(tmp_path: Path) -> None:
    cache_file = tmp_path / "ezviz_parameter_sets.json"
    parameter_cache.clear()
    parameter_cache.use_file(cache_file)
    parameter_cache.remember_ps(_SERIAL, _ps_sets())
    parameter_cache.clear()

    parameter_cache.use_file(cache_file)

    assert parameter_cache.cached_ps(_SERIAL) == _ps_sets()


def test_a_missing_file_is_an_empty_cache(tmp_path: Path) -> None:
    parameter_cache.clear()
    parameter_cache.use_file(tmp_path / "not-there-yet.json")

    assert parameter_cache.cached(_SERIAL) is None
    assert parameter_cache.cached_ps(_SERIAL) is None


def test_a_corrupt_file_is_an_empty_cache(tmp_path: Path) -> None:
    cache_file = tmp_path / "ezviz_parameter_sets.json"
    cache_file.write_text("not json at all", encoding="utf-8")

    parameter_cache.clear()
    parameter_cache.use_file(cache_file)

    assert parameter_cache.cached(_SERIAL) is None
    assert parameter_cache.cached_ps(_SERIAL) is None


def test_a_malformed_entry_is_skipped_without_losing_the_good_one(tmp_path: Path) -> None:
    cache_file = tmp_path / "ezviz_parameter_sets.json"
    cache_file.write_text(
        json.dumps(
            {
                "v": 2,  # the current format version; older files are ignored whole
                "rtp": {
                    "GOOD": {"codec": "h264", "payload_type": 96, "prelude": "AAAB"},
                    "BAD": {"codec": "h264", "payload_type": 96, "prelude": "not base64!!"},
                }
            }
        ),
        encoding="utf-8",
    )

    parameter_cache.clear()
    parameter_cache.use_file(cache_file)

    assert parameter_cache.cached("GOOD") == ("h264", 96, b"\x00\x00\x01")
    assert parameter_cache.cached("BAD") is None


def test_one_cameras_write_leaves_another_cameras_entry_alone(tmp_path: Path) -> None:
    """One proxy runs per camera: a write is merged into the file, never blind.

    Each process holds only its own serial in memory, and the other cameras' proxies write
    the same file. Rewriting the in-memory cache alone would erase what they learned, or
    roll it back to the copy this process loaded before they wrote.
    """
    cache_file = tmp_path / "ezviz_parameter_sets.json"
    parameter_cache.clear()
    parameter_cache.use_file(cache_file)
    parameter_cache.remember(_SERIAL, "h264", 96, b"\x00\x00\x00\x01\x67")
    # A sibling proxy (another process) stores its own camera's sets in the same file.
    on_disk = json.loads(cache_file.read_text(encoding="utf-8"))
    on_disk["rtp"]["OTHER123"] = {"codec": "h264", "payload_type": 96, "prelude": "AAAB"}
    on_disk["ps"]["OTHER123"] = {"codec": "h264", "stream_id": 224, "pack_header": "AAAB",
                                  "vps": [], "sps": [], "pps": []}
    cache_file.write_text(json.dumps(on_disk), encoding="utf-8")

    # This proxy learns a new value for its own camera.
    parameter_cache.remember(_SERIAL, "h264", 96, b"\x00\x00\x00\x01\x68")

    merged = json.loads(cache_file.read_text(encoding="utf-8"))
    assert merged["rtp"]["OTHER123"] == {"codec": "h264", "payload_type": 96, "prelude": "AAAB"}
    assert "OTHER123" in merged["ps"]
    assert merged["rtp"][_SERIAL]["prelude"] == "AAAAAWg="  # base64 of b"\x00\x00\x00\x01\x68"


def test_an_unwritable_file_does_not_fail_the_remember() -> None:
    """A cache that cannot be written is still a cache the running session can use."""
    parameter_cache.clear()
    parameter_cache.use_file(Path("/definitely/not/a/directory/sets.json"))

    parameter_cache.remember(_SERIAL, "h264", 96, b"\x00\x00\x00\x01\x67")

    assert parameter_cache.cached(_SERIAL) == ("h264", 96, b"\x00\x00\x00\x01\x67")


def test_an_oversized_prelude_is_not_cached(tmp_path: Path) -> None:
    """A relay that keeps sending set-shaped units must not grow a per-camera
    entry without bound: real sets are a few hundred bytes."""
    cache_file = tmp_path / "ezviz_parameter_sets.json"
    parameter_cache.clear()
    parameter_cache.use_file(cache_file)
    try:
        parameter_cache.remember(_SERIAL, "h264", 96, b"\x00" * (65 * 1024))
        assert parameter_cache.cached(_SERIAL) is None
        assert not cache_file.exists()

        parameter_cache.remember(_SERIAL, "h264", 96, b"\x00\x00\x00\x01\x67\x42")
        assert parameter_cache.cached(_SERIAL) is not None
    finally:
        parameter_cache.clear()


def test_a_cache_written_under_an_older_format_is_ignored(tmp_path: Path) -> None:
    """F13: entries are not re-validated on load, so a file written before the set
    validation was strengthened must not keep feeding its preludes to joins."""
    cache_file = tmp_path / "ezviz_parameter_sets.json"
    cache_file.write_text(
        json.dumps(
            {
                "rtp": {
                    _SERIAL: {"codec": "h264", "payload_type": 96, "prelude": "AAAB"},
                }
            }
        ),
        encoding="utf-8",
    )
    parameter_cache.clear()
    parameter_cache.use_file(cache_file)
    assert parameter_cache.cached(_SERIAL) is None

    # ...and a write must not merge the old entries forward either.
    parameter_cache.remember(_SERIAL, "h264", 96, b"\x00\x00\x00\x01\x67\x42")
    merged = json.loads(cache_file.read_text(encoding="utf-8"))
    assert merged["v"] == 2
    assert merged["rtp"][_SERIAL]["prelude"] != "AAAB"

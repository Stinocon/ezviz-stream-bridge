"""Check a camera verification code against a captured, encrypted parameter set.

A camera with Video Encryption on encrypts the leading bytes of each NAL body with its
verification code (padded to 16 bytes, AES-ECB). When the cloud's copy of the key is
stale, the only honest test of a candidate code is against what the camera actually
sent -- and the parameter sets it sent are in any capture of the stream.

    curl --max-time 20 -o /tmp/probe.ts http://<home-assistant-ip>:8558/<serial>.ts
    .venv/bin/python tools/check_media_key.py /tmp/probe.ts

The code is read with getpass, so it never lands in the shell history, and it is tested
offline: no cloud request, no wake-up, one capture serves every candidate. The tool says
whether the capture is really encrypted, whether the typed code decrypts it, and what
the sets read as when it does.
"""

from __future__ import annotations

import getpass
import sys
from pathlib import Path

from Crypto.Cipher import AES

from ezviz_stream_bridge.decrypt import media_aes_key
from ezviz_stream_bridge.hevc import unit_problem

# The leading bytes of each NAL body that the camera encrypts, and the AES block size:
# the values `decrypt.py` measures its decryptors against.
_NAL_ENCRYPTED_PREFIX = 4096
_AES_BLOCK = 16

_TS_PACKET = 188
_TS_SYNC = 0x47
_START_CODE = b"\x00\x00\x01"
# VPS, SPS and PPS announce themselves as NAL types 32, 33 and 34: the first header byte
# is the type shifted left by one, and the peephole's all carry layer 0, temporal id 1.
_SET_HEADERS = {"vps": b"\x40\x01", "sps": b"\x42\x01", "pps": b"\x44\x01"}
_MAX_SET_BYTES = 128


def _ts_payloads(data: bytes) -> bytes:
    """The concatenated payloads of the most-carrying PID, when `data` is MPEG-TS.

    A parameter set can straddle a TS packet boundary, and the packet header that lands
    inside it would break the extraction -- so the packets are stripped first. The
    payload-only filter keeps the PID that carries the video: it is the one with the
    most bytes, everywhere the bridge serves. Anything that is not a TS file (an
    elementary stream, say) is returned as it is.
    """
    if len(data) < 2 * _TS_PACKET or data[0] != _TS_SYNC or data[_TS_PACKET] != _TS_SYNC:
        return data

    counts: dict[int, int] = {}
    for offset in range(0, len(data) - _TS_PACKET + 1, _TS_PACKET):
        if data[offset] != _TS_SYNC:
            return data
        pid = ((data[offset + 1] & 0x1F) << 8) | data[offset + 2]
        counts[pid] = counts.get(pid, 0) + 1
    # PAT (0) and SDT (0x11) carry tables, never the video. A capture with only
    # those (a truncated probe, say) has no video PID to measure, and max() over
    # an empty generator would traceback instead of failing cleanly.
    candidates = [pid for pid in counts if pid not in (0, 0x11)]
    if not candidates:
        print("no video PID in this capture (only PAT/SDT tables).", file=sys.stderr)
        raise SystemExit(2)
    video_pid = max(candidates, key=lambda p: counts[p])

    out = bytearray()
    for offset in range(0, len(data) - _TS_PACKET + 1, _TS_PACKET):
        pid = ((data[offset + 1] & 0x1F) << 8) | data[offset + 2]
        if pid != video_pid:
            continue
        adaptation = (data[offset + 3] >> 4) & 3
        payload_at = offset + 4
        if adaptation in (2, 3):
            payload_at += 1 + data[offset + 4]
        if adaptation in (1, 3):
            out += data[payload_at : offset + _TS_PACKET]
    return bytes(out)


def _extract_set(payload: bytes, kind: str) -> bytes | None:
    """The first whole parameter set of `kind` in `payload`, without its start code."""
    at = payload.find(_START_CODE + _SET_HEADERS[kind])
    if at < 0:
        return None
    start = at + len(_START_CODE)
    end = payload.find(_START_CODE, start)
    if end < 0 or end - start > _MAX_SET_BYTES:
        end = start + _MAX_SET_BYTES
    return payload[start:end]


def _decrypt_set(unit: bytes, key: bytes) -> bytes:
    """The camera's own encryption, run backwards: the leading whole blocks of the body.

    The two NAL header bytes stay clear, and a body shorter than a whole block is all
    clear -- the same rules the stream decryptors apply forward.
    """
    body = unit[2:]
    blocks = min(_NAL_ENCRYPTED_PREFIX, len(body) - len(body) % _AES_BLOCK)
    return unit[:2] + AES.new(key, AES.MODE_ECB).decrypt(body[:blocks]) + body[blocks:]


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {argv[0]} <capture.ts>", file=sys.stderr)
        return 2

    try:
        data = Path(argv[1]).read_bytes()
    except OSError as err:
        print(f"cannot read {argv[1]}: {err}", file=sys.stderr)
        return 2

    payload = _ts_payloads(data)
    sets: dict[str, bytes] = {}
    for kind in ("vps", "sps", "pps"):
        unit = _extract_set(payload, kind)
        if unit is None:
            print(f"{kind}: not in this capture.", file=sys.stderr)
            return 2
        sets[kind] = unit
        problem = unit_problem(kind, unit)
        print(f"{kind}: {len(unit)} bytes, as captured: " + (problem or "READS (not encrypted)"))

    if all(unit_problem(kind, unit) is None for kind, unit in sets.items()):
        print("This capture is not encrypted; there is no code to test.")
        return 0

    code = getpass.getpass("Camera verification code: ")
    key = media_aes_key(code)
    readable = 0
    for kind, unit in sets.items():
        problem = unit_problem(kind, _decrypt_set(unit, key))
        print(f"{kind} with this code: " + (problem or "READS"))
        readable += problem is None
    if readable == len(sets):
        print("This code decrypts the camera's video: put it in the add-on's "
              "verification_code field and restart the add-on.")
        return 0
    print("This code does not decrypt this capture. Try the code printed on the device "
          "label (or the one the EZVIZ app shows for the camera), and test again.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

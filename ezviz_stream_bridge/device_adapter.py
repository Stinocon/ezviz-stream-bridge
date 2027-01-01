"""The thin protocol `Telemetry` speaks, implemented over the EZVIZ cloud client.

`Telemetry` is kept free of pyezvizapi so its tests run without any network: this
module is the only place the two meet. Every method here maps to one thing the
telemetry needs -- a status mapping, a switch set, a sound mode set -- and nothing
else leaks across the boundary.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

from pyezvizapi.constants import DeviceSwitchType
from pyezvizapi.devices.camera import EzvizCamera
from pyezvizapi.devices.factory import camera_status
from pyezvizapi.exceptions import PyEzvizError

from .token import session_rejected

_LOGGER = logging.getLogger(__name__)


class CameraAdapter(Protocol):
    """What `Telemetry` needs from the cloud side, as one protocol."""

    def status(self, serial: str) -> dict[str, Any] | None:
        """The camera's status mapping, or None when it cannot be read."""
        ...

    def set_switch(self, serial: str, switch: DeviceSwitchType, enable: bool) -> bool:
        """Turn one of the camera's switches on or off."""
        ...

    def set_sound_mode(self, serial: str, code: int) -> bool:
        """Set the camera's alarm sound mode."""
        ...


class CloudCameras:
    """`CameraAdapter` over an authenticated `EzvizClient`.

    One `get_device_infos` call covers every camera on the account, so a poll pass
    is one request plus one alarm-list refresh per camera -- not a page list per
    camera. The device mappings are cached because building a camera to *command*
    it needs one, and a command arriving before the first poll should not have to
    fetch the page list twice.
    """

    def __init__(self, client: Any) -> None:
        self._client = client
        self._devices: dict[str, dict[str, Any]] = {}
        # A serial that is not on the account fails forever, and the poll would
        # otherwise say so every pass: once per serial is the whole diagnosis.
        self._missing_warned: set[str] = set()

    def status(self, serial: str) -> dict[str, Any] | None:
        """One camera's status, for the repoll after a command touched it.

        `get_device_infos(serial)` prices the repoll at that camera's page
        alone, not at the whole account's page list: one camera's worth of
        cloud for one camera's refresh.
        """
        try:
            infos = self._client.get_device_infos(serial)
        except Exception as err:  # noqa: BLE001 - the caller classifies it
            if session_rejected(err):
                raise
            _LOGGER.warning("Camera %s: its status could not be read (%s).", serial, err)
            return None
        # Deliberately unlike `status_all`, which raises on the same shape: this is
        # the per-camera repoll after a command, it touches this camera alone, and
        # marking one camera offline -- rather than failing the whole pass -- is
        # the answer the command's caller is built to show.
        device = infos.get(serial) if isinstance(infos, dict) else None
        if not isinstance(device, dict) or not device:
            self._warn_missing(serial)
            return None
        return self._status_of(serial, device)

    def status_all(self, serials: set[str]) -> dict[str, dict[str, Any] | None]:
        """Every asked-for camera's status, out of ONE account fetch.

        `get_device_infos` covers the whole account in one request: asking it per
        camera would spend one full page-list each, and the poll walks every
        camera on every pass. `refresh=True` also refreshes the alarm list per
        camera, which is what keeps the last-alarm fields current between
        pushes -- and what lets a push-less window still see an alarm that
        happened while nothing was listening. One camera that fails does not
        fail the pass for the others: it goes offline on its own.
        """
        infos = self._client.get_device_infos()
        if not isinstance(infos, dict):
            # A page that is not a mapping -- truncated or hostile -- is a failed
            # fetch, not "every camera went missing": raising hands it to the
            # poll's failure path, which keeps every camera's last state, instead
            # of degrading into a blanket offline that path exists to avoid.
            raise PyEzvizError("the cloud's answer was not a device page")
        statuses: dict[str, dict[str, Any] | None] = {}
        for serial in serials:
            device = infos.get(serial)
            if not isinstance(device, dict) or not device:
                # A serial that is not on the account fails forever; the telemetry
                # marks it offline and moves on, same as a camera that went away.
                self._warn_missing(serial)
                statuses[serial] = None
                continue
            statuses[serial] = self._status_of(serial, device)
        return statuses

    def set_switch(self, serial: str, switch: DeviceSwitchType, enable: bool) -> bool:
        return self._camera(serial).set_switch(switch, enable)

    def set_sound_mode(self, serial: str, code: int) -> bool:
        return self._camera(serial).alarm_sound(code)

    def _status_of(self, serial: str, device: dict[str, Any]) -> dict[str, Any] | None:
        """One camera's status out of its device mapping, isolated from its siblings.

        The alarm-list refresh is a per-camera cloud request of its own, so its
        failure is a per-camera fact: swallowed here (minus the rejected-session
        error, which the caller answers with a fresh login) it costs this camera
        its update, not every camera on the account its availability.
        """
        self._devices[serial] = dict(device)
        try:
            status = camera_status(
                self._client, serial, dict(device), refresh=True, latest_alarm=None
            )
        except Exception as err:  # noqa: BLE001
            if session_rejected(err):
                raise
            _LOGGER.warning("Camera %s: its status could not be read (%s).", serial, err)
            return None
        if status is not None and not isinstance(status, dict):
            # The cloud's answer is untrusted input like any other: a truncated
            # or hostile payload that is not a mapping would crash the telemetry
            # model's .get() calls downstream. A non-mapping is this camera's
            # failed read, same as the warning above -- not a failed pass.
            _LOGGER.warning(
                "Camera %s: the cloud's status answer was not a mapping; treating "
                "this camera as unreadable.",
                serial,
            )
            return None
        return status

    def _warn_missing(self, serial: str) -> None:
        if serial in self._missing_warned:
            return
        self._missing_warned.add(serial)
        _LOGGER.warning("Serial %s is not on this EZVIZ account.", serial)

    def _camera(self, serial: str) -> EzvizCamera:
        """A command-capable camera object, polling first if this is the first touch."""
        device = self._devices.get(serial)
        if device is None:
            self.status(serial)
            device = self._devices.get(serial)
        if device is None:
            raise RuntimeError(f"camera {serial} is not on this EZVIZ account")
        return EzvizCamera(self._client, serial, device)

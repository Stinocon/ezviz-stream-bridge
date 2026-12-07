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

    def status(self, serial: str) -> dict[str, Any] | None:
        """One camera's status, for the repoll after a command touched it."""
        return self.status_all({serial}).get(serial)

    def status_all(self, serials: set[str]) -> dict[str, dict[str, Any] | None]:
        """Every asked-for camera's status, out of ONE account fetch.

        `get_device_infos` covers the whole account in one request: asking it per
        camera would spend one full page-list each, and the poll walks every
        camera on every pass. `refresh=True` also refreshes the alarm list per
        camera, which is what keeps the last-alarm fields current between
        pushes -- and what lets a push-less window still see an alarm that
        happened while nothing was listening.
        """
        infos = self._client.get_device_infos()
        statuses: dict[str, dict[str, Any] | None] = {}
        for serial in serials:
            device = infos.get(serial)
            if not isinstance(device, dict) or not device:
                # A serial that is not on the account fails forever; the telemetry
                # marks it offline and moves on, same as a camera that went away.
                _LOGGER.warning("Serial %s is not on this EZVIZ account.", serial)
                statuses[serial] = None
                continue
            self._devices[serial] = dict(device)
            statuses[serial] = camera_status(
                self._client, serial, dict(device), refresh=True, latest_alarm=None
            )
        return statuses

    def set_switch(self, serial: str, switch: DeviceSwitchType, enable: bool) -> bool:
        return self._camera(serial).set_switch(switch, enable)

    def set_sound_mode(self, serial: str, code: int) -> bool:
        return self._camera(serial).alarm_sound(code)

    def _camera(self, serial: str) -> EzvizCamera:
        """A command-capable camera object, polling first if this is the first touch."""
        device = self._devices.get(serial)
        if device is None:
            self.status(serial)
            device = self._devices.get(serial)
        if device is None:
            raise RuntimeError(f"camera {serial} is not on this EZVIZ account")
        return EzvizCamera(self._client, serial, device)

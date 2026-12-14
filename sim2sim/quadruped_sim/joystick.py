"""Linux joystick polling; no extra package and no required device."""

from __future__ import annotations

import os
import select
import struct
from array import array

import fcntl

import numpy as np


class Joystick:
  """Read ``/dev/input/js*`` events non-blockingly.

  Buttons ``0/1/2`` map to enable/passive/reset in every runner, the left stick
  drives the planar velocity command and the right stick's horizontal axis the
  yaw rate.  Direcional hats show up as ``hat_pressed``.
  """

  def __init__(
    self, path: str, reset_button: int | None = None, debug: bool = False
  ) -> None:
    if reset_button is not None and reset_button < 0:
      raise ValueError("Joystick reset button must be nonnegative")
    self.fd = None
    self.debug = debug
    self._button_map: dict[int, int] = {}
    self.axes = [0.0] * 8
    self.buttons = set()
    self.hat_pressed: set[str] = set()
    self._hat_held: set[str] = set()
    if path:
      try:
        self.fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        print(f"Joystick: {path}")
        self._button_map = self._read_button_map()
        if reset_button is not None:
          if not self._button_map:
            self._button_map = {index: index for index in range(6)}
          # Swap with the device's original X mapping so X/Y retain distinct
          # actions when an unusual driver needs an explicit raw button.
          original = next(
            (raw for raw, logical in self._button_map.items() if logical == 2), 2
          )
          if reset_button != original:
            self._button_map[original] = self._button_map.get(reset_button, reset_button)
          self._button_map[reset_button] = 2
        if self._button_map:
          labels = ("A", "B", "X", "Y", "LB", "RB")
          mapped = {logical: raw for raw, logical in self._button_map.items()}
          print(
            "Joystick buttons: "
            + ", ".join(
              f"{label}={mapped[index]}"
              for index, label in enumerate(labels)
              if index in mapped
            )
          )
      except OSError as exc:
        print(f"Joystick unavailable ({exc}); keyboard remains active")

  def _read_button_map(self) -> dict[int, int]:
    """Translate Linux button codes to the face positions used by the runners."""
    # JSIOCGBTNMAP from linux/joystick.h returns 512 unsigned short key codes.
    codes = array("H", [0] * 512)
    request = (
      0x80000000 | (len(codes) * codes.itemsize << 16) | (ord("j") << 8) | 0x34
    )
    try:
      fcntl.ioctl(self.fd, request, codes, True)
    except OSError:
      return {}  # Old devices and non-joystick files use the legacy indices.
    # Most drivers use physical positions.  The xpad driver uses BTN_X/NORTH
    # for the Xbox X label, so recognize its device name before mapping X/Y.
    name = bytearray(128)
    name_request = 0x80000000 | (len(name) << 16) | (ord("j") << 8) | 0x13
    try:
      fcntl.ioctl(self.fd, name_request, name, True)
      xbox = any(
        marker in name.split(b"\0", 1)[0].lower()
        for marker in (b"xbox", b"x-box", b"xinput")
      )
    except OSError:
      xbox = False
    logical_codes = (
      (0x130, 0x131, 0x133, 0x134, 0x136, 0x137)
      if xbox
      else (0x130, 0x131, 0x134, 0x133, 0x136, 0x137)
    )
    if not all(code in codes for code in logical_codes[:4]):
      return {}
    return {
      codes.index(code): logical
      for logical, code in enumerate(logical_codes)
      if code in codes
    }

  def poll(self) -> set[int]:
    pressed = set()
    self.hat_pressed.clear()
    if self.fd is None:
      return pressed
    while select.select([self.fd], [], [], 0)[0]:
      try:
        event = os.read(self.fd, 8)
      except OSError:
        break
      if len(event) != 8:
        break
      _, value, kind, number = struct.unpack("IhBB", event)
      initial = bool(kind & 0x80)
      kind &= ~0x80
      if kind == 2 and number < len(self.axes):
        self.axes[number] = float(value) / 32768.0
        if number in (6, 7):
          held = self._hat_directions()
          if not initial:
            self.hat_pressed.update(held - self._hat_held)
          self._hat_held = held
      elif kind == 1:
        logical = self._button_map.get(
          number, number if not self._button_map else None
        )
        if value and not initial and self.debug:
          labels = ("A", "B", "X", "Y", "LB", "RB")
          label = (
            labels[logical]
            if logical is not None and logical < len(labels)
            else "unmapped"
          )
          print(f"Joystick button: raw={number} -> {label}")
        if logical is None:
          continue
        if value:
          self.buttons.add(logical)
          if not initial:
            pressed.add(logical)
        else:
          self.buttons.discard(logical)
    return pressed

  def _hat_directions(self) -> set[str]:
    directions = set()
    if self.axes[6] < -0.5:
      directions.add("left")
    elif self.axes[6] > 0.5:
      directions.add("right")
    if self.axes[7] < -0.5:
      directions.add("up")
    elif self.axes[7] > 0.5:
      directions.add("down")
    return directions

  def command(
    self, scale: tuple[float, float, float] = (1.0, 1.0, 0.5)
  ) -> np.ndarray | None:
    """Planar velocity command from the sticks, dead-zoned at 5 %."""
    if self.fd is None:
      return None
    values = np.array([-self.axes[1], -self.axes[0], -self.axes[3]], dtype=np.float32)
    values[np.abs(values) < 0.05] = 0
    return values * np.asarray(scale, dtype=np.float32)

  def close(self) -> None:
    if self.fd is not None:
      os.close(self.fd)

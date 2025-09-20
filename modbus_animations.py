#!/usr/bin/env python3
"""Animated Modbus RGBW driver for the TP RGB nodes."""

import argparse
import colorsys
import math
import random
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import serial

FUNC_WRITE_MULTI = 0x10

REG_STATUS = 0x0002
REG_RED = 0x0010
REG_GREEN = 0x0011
REG_BLUE = 0x0012
REG_WHITE = 0x0013

DEFAULT_SLAVES = tuple(range(1, 9))

Frame = Dict[int, Tuple[int, int, int, int]]


def crc16(data: Iterable[int]) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc & 0xFFFF


def pack_request(slave: int, function: int, payload: bytes) -> bytes:
    body = bytes([slave, function]) + payload
    crc = crc16(body)
    return body + bytes([crc & 0xFF, (crc >> 8) & 0xFF])


def transact(
    ser: serial.Serial,
    slave: int,
    function: int,
    payload: bytes,
    *,
    expected_length: int,
    timeout: float,
) -> bytes:
    request = pack_request(slave, function, payload)
    ser.reset_input_buffer()
    ser.write(request)
    ser.flush()

    prev_timeout = ser.timeout
    ser.timeout = timeout
    try:
        response = ser.read(expected_length)
    finally:
        ser.timeout = prev_timeout

    if len(response) != expected_length:
        raise RuntimeError(f"No response from slave {slave}")

    body, crc_lo, crc_hi = response[:-2], response[-2], response[-1]
    if crc16(body) != (crc_lo | (crc_hi << 8)):
        raise RuntimeError("CRC mismatch in response")
    if body[0] != slave:
        raise RuntimeError(
            f"Unexpected slave address {body[0]} (expected {slave})"
        )
    if body[1] & 0x80:
        raise RuntimeError(f"Modbus exception {body[2]:#04x}")
    return body


def write_registers(
    ser: serial.Serial,
    slave: int,
    start: int,
    values: Sequence[int],
    *,
    timeout: float,
) -> None:
    payload = start.to_bytes(2, "big")
    payload += len(values).to_bytes(2, "big")
    payload += (len(values) * 2).to_bytes(1, "big")
    body = bytearray()
    for value in values:
        if not 0 <= value <= 0xFFFF:
            raise ValueError("Register value out of range")
        body += value.to_bytes(2, "big")
    payload += bytes(body)
    transact(
        ser,
        slave,
        FUNC_WRITE_MULTI,
        payload,
        expected_length=8,
        timeout=timeout,
    )


def clamp_pwm(value: float) -> int:
    if value <= 0:
        return 0
    if value >= 255:
        return 255
    return int(round(value))


def write_registers_retry(
    ser: serial.Serial,
    slave: int,
    start: int,
    values: Sequence[int],
    *,
    timeout: float,
    retries: int,
) -> None:
    attempts = max(1, retries)
    last_exc: Optional[RuntimeError] = None
    for attempt in range(attempts):
        try:
            write_registers(ser, slave, start, values, timeout=timeout)
            return
        except RuntimeError as exc:
            last_exc = exc
            if attempt + 1 == attempts:
                break
            time.sleep(min(0.05 * (attempt + 1), 0.2))
    if last_exc is not None:
        raise last_exc


def send_frame(
    ser: serial.Serial,
    frame: Frame,
    *,
    timeout: float,
    retries: int,
) -> Dict[int, Exception]:
    failures: Dict[int, Exception] = {}
    for slave, (r, g, b, w) in frame.items():
        values = [clamp_pwm(r), clamp_pwm(g), clamp_pwm(b), clamp_pwm(w)]
        try:
            write_registers_retry(
                ser,
                slave,
                REG_RED,
                values,
                timeout=timeout,
                retries=retries,
            )
        except RuntimeError as exc:
            failures[slave] = exc
    return failures


def enable_outputs(
    ser: serial.Serial,
    slaves: Sequence[int],
    enable: bool,
    *,
    timeout: float,
    retries: int,
) -> Dict[int, Exception]:
    value = 0x0001 if enable else 0x0000
    failures: Dict[int, Exception] = {}
    for slave in slaves:
        try:
            write_registers_retry(
                ser,
                slave,
                REG_STATUS,
                [value],
                timeout=timeout,
                retries=retries,
            )
        except RuntimeError as exc:
            failures[slave] = exc
    return failures


def rainbow_frames(slaves: Sequence[int], brightness: int) -> Iterable[Frame]:
    level = max(0, min(255, brightness))
    step = 0.0
    count = len(slaves)
    while True:
        frame: Frame = {}
        for idx, slave in enumerate(slaves):
            hue = (step + idx / max(1, count)) % 1.0
            r_f, g_f, b_f = colorsys.hsv_to_rgb(hue, 1.0, level / 255.0)
            frame[slave] = (
                clamp_pwm(r_f * level),
                clamp_pwm(g_f * level),
                clamp_pwm(b_f * level),
                0,
            )
        yield frame
        step = (step + 0.02) % 1.0


def breathing_frames(slaves: Sequence[int], brightness: int) -> Iterable[Frame]:
    level = max(0, min(255, brightness))
    phase = 0.0
    while True:
        depth = (math.sin(phase) + 1.0) * 0.5
        intensity = clamp_pwm(depth * level)
        accent = clamp_pwm(depth * level * 0.35)
        frame: Frame = {}
        for slave in slaves:
            frame[slave] = (intensity, accent, intensity, intensity)
        yield frame
        phase += 0.15


def sparkle_frames(
    slaves: Sequence[int],
    brightness: int,
    rng: random.Random,
) -> Iterable[Frame]:
    level = max(0, min(255, brightness))
    palette = [
        (255, 90, 20, 0),
        (80, 180, 255, 0),
        (255, 0, 180, 0),
        (0, 0, 0, 255),
        (255, 255, 255, 0),
    ]
    decay = 18
    active = [0] * len(slaves)
    colors = [rng.choice(palette) for _ in slaves]
    while True:
        frame: Frame = {}
        for idx, slave in enumerate(slaves):
            if active[idx] <= 0:
                if rng.random() < 0.25:
                    colors[idx] = rng.choice(palette)
                    active[idx] = rng.randint(max(20, level // 3), max(40, level))
                else:
                    colors[idx] = (0, 0, 0, 0)
                    active[idx] = 0
            else:
                active[idx] = max(0, active[idx] - rng.randint(decay // 2, decay))
            scale = (active[idx] / max(1, level)) if level else 0.0
            base_r, base_g, base_b, base_w = colors[idx]
            frame[slave] = (
                clamp_pwm(base_r * scale),
                clamp_pwm(base_g * scale),
                clamp_pwm(base_b * scale),
                clamp_pwm(base_w * scale),
            )
        yield frame


def wave_frames(slaves: Sequence[int], brightness: int) -> Iterable[Frame]:
    level = max(0, min(255, brightness))
    if not slaves:
        return

    step = 0.45
    persistence = 0.82
    hue_shift_per_frame = 0.018
    hue = 0.0
    position = 0.0
    direction = 1.0

    count = len(slaves)
    max_index = count - 1
    intensities = [0.0] * count
    hues = [0.0] * count

    while True:
        # Fade existing light to keep a trailing tail.
        for idx in range(count):
            intensities[idx] *= persistence
            if intensities[idx] < 0.5:
                intensities[idx] = 0.0

        base_index = int(position)
        frac = position - base_index
        left_weight = 1.0 - frac
        right_weight = frac

        if 0 <= base_index < count:
            target = level * left_weight
            if target > intensities[base_index]:
                intensities[base_index] = target
                hues[base_index] = (hue + base_index * 0.05) % 1.0
        if right_weight > 0 and base_index + 1 < count:
            target = level * right_weight
            if target > intensities[base_index + 1]:
                intensities[base_index + 1] = target
                hues[base_index + 1] = (hue + (base_index + 1) * 0.05) % 1.0

        frame: Frame = {}
        for idx, slave in enumerate(slaves):
            intensity = intensities[idx]
            if intensity <= 0:
                frame[slave] = (0, 0, 0, 0)
                continue
            hue_offset = hues[idx]
            r_f, g_f, b_f = colorsys.hsv_to_rgb(hue_offset, 1.0, 1.0)
            frame[slave] = (
                clamp_pwm(r_f * intensity),
                clamp_pwm(g_f * intensity),
                clamp_pwm(b_f * intensity),
                clamp_pwm(intensity * 0.18),
            )

        yield frame

        position += direction * step
        if position >= max_index:
            position = float(max_index)
            direction = -1.0
        elif position <= 0.0:
            position = 0.0
            direction = 1.0

        hue = (hue + hue_shift_per_frame) % 1.0


def parse_slave_list(raw: str) -> List[int]:
    result: List[int] = []
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start_s, end_s = chunk.split("-", 1)
            start = int(start_s, 0)
            end = int(end_s, 0)
            if start > end:
                start, end = end, start
            result.extend(range(start, end + 1))
        else:
            result.append(int(chunk, 0))
    if not result:
        raise argparse.ArgumentTypeError("Slave list is empty")
    return sorted(dict.fromkeys(result))


def frame_iterator(mode: str, slaves: Sequence[int], brightness: int, rng: random.Random) -> Iterable[Frame]:
    if mode == "rainbow":
        return rainbow_frames(slaves, brightness)
    if mode == "breathing":
        return breathing_frames(slaves, brightness)
    if mode == "sparkle":
        return sparkle_frames(slaves, brightness, rng)
    if mode == "wave":
        return wave_frames(slaves, brightness)
    raise ValueError(f"Unsupported mode {mode}")


def run_animation(args: argparse.Namespace, ser: serial.Serial) -> None:
    slaves = args.slaves or list(DEFAULT_SLAVES)
    rng = random.Random(args.seed)
    retries = max(1, args.retries)

    frames = frame_iterator(args.mode, slaves, args.brightness, rng)

    unresponsive: Set[int] = set()

    if args.enable:
        failures = enable_outputs(
            ser,
            slaves,
            True,
            timeout=args.timeout,
            retries=retries,
        )
        if failures:
            for slave, exc in sorted(failures.items()):
                print(f"Failed to enable outputs on slave {slave}: {exc}", file=sys.stderr)
            if args.strict:
                raise RuntimeError("Strict mode: failed to enable all outputs")
            unresponsive.update(failures)

    iteration = 0
    try:
        for frame in frames:
            failures = send_frame(
                ser,
                frame,
                timeout=args.timeout,
                retries=retries,
            )

            current_failed = set(failures)
            newly_failed = current_failed - unresponsive
            for slave in sorted(newly_failed):
                print(f"Slave {slave} unresponsive: {failures[slave]}", file=sys.stderr)

            recovered = unresponsive - current_failed
            for slave in sorted(recovered):
                print(f"Slave {slave} recovered", file=sys.stderr)

            unresponsive = (unresponsive - recovered) | current_failed

            if args.strict and failures:
                raise RuntimeError(
                    "Strict mode: aborting due to slave error(s) "
                    + ", ".join(str(slave) for slave in sorted(failures))
                )

            iteration += 1
            if args.iterations and iteration >= args.iterations:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("Animation interrupted by user", file=sys.stderr)
    finally:
        if args.clear:
            blank = {slave: (0, 0, 0, 0) for slave in slaves}
            failures = send_frame(
                ser,
                blank,
                timeout=args.timeout,
                retries=retries,
            )
            for slave, exc in sorted(failures.items()):
                print(f"Failed to blank slave {slave}: {exc}", file=sys.stderr)
        if args.enable and args.disable_on_exit:
            failures = enable_outputs(
                ser,
                slaves,
                False,
                timeout=args.timeout,
                retries=retries,
            )
            for slave, exc in sorted(failures.items()):
                print(f"Failed to disable outputs on slave {slave}: {exc}", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Serial port, e.g. /dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate (default: 115200)")
    parser.add_argument("--parity", choices=["none", "even", "odd"], default="none")
    parser.add_argument("--stopbits", type=int, choices=[1, 2], default=1)
    parser.add_argument("--timeout", type=float, default=0.2, help="Serial timeout in seconds")
    parser.add_argument("--slaves", type=parse_slave_list, help="Slave list, e.g. '1-8' or '1,2,5'")
    parser.add_argument(
        "--mode",
        choices=["rainbow", "breathing", "sparkle", "wave"],
        default="rainbow",
        help="Animation mode to run",
    )
    parser.add_argument("--brightness", type=int, default=255, help="Global brightness (0-255)")
    parser.add_argument("--interval", type=float, default=0.15, help="Delay between frames in seconds")
    parser.add_argument("--iterations", type=int, help="Stop after N frames (default: run forever)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for sparkle mode")
    parser.add_argument("--retries", type=int, default=3, help="Write attempts before giving up on a frame")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Abort on the first Modbus error instead of skipping the node",
    )
    parser.add_argument("--no-enable", dest="enable", action="store_false", help="Skip enabling outputs")
    parser.add_argument("--disable-on-exit", action="store_true", help="Clear status register when done")
    parser.add_argument("--no-clear", dest="clear", action="store_false", help="Leave colours as-is on exit")
    parser.set_defaults(enable=True, clear=True)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    parity_map = {
        "none": serial.PARITY_NONE,
        "even": serial.PARITY_EVEN,
        "odd": serial.PARITY_ODD,
    }
    stop_map = {
        1: serial.STOPBITS_ONE,
        2: serial.STOPBITS_TWO,
    }

    try:
        ser = serial.Serial(
            port=args.port,
            baudrate=args.baud,
            bytesize=serial.EIGHTBITS,
            parity=parity_map[args.parity],
            stopbits=stop_map[args.stopbits],
            timeout=args.timeout,
        )
    except serial.SerialException as exc:
        print(f"Failed to open serial port: {exc}", file=sys.stderr)
        return 1

    with ser:
        run_animation(args, ser)

    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

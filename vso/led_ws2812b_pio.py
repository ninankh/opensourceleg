#!/usr/bin/env python3
"""Single-pass WS2812B LED test over the Pi 5 / CM5 RP1 PIO, defaulting to GPIO1.

Same test sequence as led_ws2812b.py, but the data line is driven by an RP1
PIO state machine instead of SPI MOSI, so any PIO-capable GPIO (0-27) works.

Requirements:
    - /dev/pio0 (Raspberry Pi kernel with RP1 PIO support; 6.6.51 lacks it).
    - Nothing else claiming the GPIO (e.g. disable dtoverlay=uart1-pi5 for GPIO1).
    - python3 -m pip install Adafruit-Blinka-Raspberry-Pi5-Neopixel
"""

import argparse
import colorsys
import contextlib
import os
import sys
import time
from types import SimpleNamespace

try:
    from adafruit_raspberry_pi5_neopixel_write import free_pio, neopixel_write
except ImportError:
    neopixel_write = None
    free_pio = None

PIO_DEVICE = "/dev/pio0"


def pixels_to_bytes(pixels, brightness):
    data = bytearray()
    for red, green, blue in pixels:
        red = round(max(0, min(255, red * brightness)))
        green = round(max(0, min(255, green * brightness)))
        blue = round(max(0, min(255, blue * brightness)))
        data.extend((green, red, blue))  # WS2812B color order is GRB.
    return bytes(data)


def show(pin, pixels, brightness):
    # The library enforces the >50 us WS2812B reset gap between writes itself.
    neopixel_write(pin, pixels_to_bytes(pixels, brightness))
    time.sleep(0.001)


def off(pin, count, delay):
    show(pin, [(0, 0, 0)] * count, 0)
    time.sleep(delay)


def solid(color, count):
    return [color] * count


def wheel(pos):
    red, green, blue = colorsys.hsv_to_rgb((pos % 256) / 256, 1, 1)
    return round(red * 255), round(green * 255), round(blue * 255)


def run_tests(pin, count, brightness, delay):
    for name, color in (
        ("red", (255, 0, 0)),
        ("green", (0, 255, 0)),
        ("blue", (0, 0, 255)),
        ("white", (255, 255, 255)),
    ):
        print(f"Testing {name}")
        show(pin, solid(color, count), brightness)
        time.sleep(delay)
        off(pin, count, delay)

    print("Testing single LED chase")
    for index in range(count):
        pixels = solid((0, 0, 0), count)
        pixels[index] = (255, 255, 255)
        show(pin, pixels, brightness)
        time.sleep(delay)
        off(pin, count, delay)

    print("Testing rainbow")
    for offset in range(0, 256, 16):
        show(pin, [wheel(offset + (i * 256 // count)) for i in range(count)], brightness)
        time.sleep(delay)
    off(pin, count, delay)
    print("Done")


def parse_args():
    parser = argparse.ArgumentParser(description="Test WS2812B LEDs driven by the RP1 PIO (default GPIO1).")
    parser.add_argument("--count", type=int, default=1, help="Number of connected LEDs. Default: 1")
    parser.add_argument(
        "--brightness",
        type=float,
        default=0.2,
        help="Brightness multiplier, 0.0 to 1.0. Default: 0.2",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=0.5,
        help="Hold/off delay between test conditions in seconds. Default: 0.5",
    )
    parser.add_argument(
        "--gpio",
        type=int,
        default=1,
        help="BCM GPIO number of the LED data line (0-27). Default: 1",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.count <= 0:
        print("--count must be greater than 0", file=sys.stderr)
        return 2
    if not 0 <= args.brightness <= 1:
        print("--brightness must be between 0.0 and 1.0", file=sys.stderr)
        return 2
    if args.speed < 0:
        print("--speed must be 0 or greater", file=sys.stderr)
        return 2
    if not 0 <= args.gpio <= 27:
        print("--gpio must be between 0 and 27 (RP1 PIO pins)", file=sys.stderr)
        return 2
    if neopixel_write is None:
        print(
            "Missing dependency: install with " "'python3 -m pip install Adafruit-Blinka-Raspberry-Pi5-Neopixel'",
            file=sys.stderr,
        )
        return 1
    if not os.path.exists(PIO_DEVICE):
        print(
            f"{PIO_DEVICE} not found. Update the kernel/firmware for RP1 PIO support.",
            file=sys.stderr,
        )
        return 1
    if not os.access(PIO_DEVICE, os.R_OK | os.W_OK):
        print(
            f"Permission denied for {PIO_DEVICE}. Add the udev rule "
            '\'SUBSYSTEM=="*-pio", GROUP="gpio", MODE="0660"\' or try sudo.',
            file=sys.stderr,
        )
        return 1

    # neopixel_write only reads `.id` from the pin object, so no `board` needed.
    pin = SimpleNamespace(id=args.gpio)
    try:
        print(f"Testing {args.count} LED(s) on GPIO{args.gpio} via {PIO_DEVICE}")
        run_tests(pin, args.count, args.brightness, args.speed)
    except RuntimeError as err:
        print(f"PIO error: {err}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        with contextlib.suppress(Exception):
            off(pin, args.count, 0)
        free_pio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

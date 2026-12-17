#!/usr/bin/env python3
"""Single-pass WS2812B LED test over SPI, defaulting to /dev/spidev5.0."""

import argparse
import colorsys
import contextlib
import sys
import time

try:
    import spidev
except ImportError:
    spidev = None

SPI_SPEED_HZ = 2_400_000
RESET_BYTES = 80


def encode_byte(value):
    encoded = 0
    for bit in range(7, -1, -1):
        encoded = (encoded << 3) | (0b110 if value & (1 << bit) else 0b100)
    return [(encoded >> 16) & 0xFF, (encoded >> 8) & 0xFF, encoded & 0xFF]


def pixels_to_spi(pixels, brightness):
    data = []
    for red, green, blue in pixels:
        red = round(max(0, min(255, red * brightness)))
        green = round(max(0, min(255, green * brightness)))
        blue = round(max(0, min(255, blue * brightness)))
        for value in (green, red, blue):  # WS2812B color order is GRB.
            data.extend(encode_byte(value))
    return data + ([0x00] * RESET_BYTES)


def show(spi, pixels, brightness):
    spi.xfer3(pixels_to_spi(pixels, brightness))
    time.sleep(0.001)


def off(spi, count, delay):
    show(spi, [(0, 0, 0)] * count, 0)
    time.sleep(delay)


def solid(color, count):
    return [color] * count


def wheel(pos):
    red, green, blue = colorsys.hsv_to_rgb((pos % 256) / 256, 1, 1)
    return round(red * 255), round(green * 255), round(blue * 255)


def run_tests(spi, count, brightness, delay):
    for name, color in (
        ("red", (255, 0, 0)),
        ("green", (0, 255, 0)),
        ("blue", (0, 0, 255)),
        ("white", (255, 255, 255)),
    ):
        print(f"Testing {name}")
        show(spi, solid(color, count), brightness)
        time.sleep(delay)
        off(spi, count, delay)

    print("Testing single LED chase")
    for index in range(count):
        pixels = solid((0, 0, 0), count)
        pixels[index] = (255, 255, 255)
        show(spi, pixels, brightness)
        time.sleep(delay)
        off(spi, count, delay)

    print("Testing rainbow")
    for offset in range(0, 256, 16):
        show(spi, [wheel(offset + (i * 256 // count)) for i in range(count)], brightness)
        time.sleep(delay)
    off(spi, count, delay)
    print("Done")


def parse_args():
    parser = argparse.ArgumentParser(description="Test WS2812B LEDs on SPI bus 5, CS 0.")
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
    parser.add_argument("--bus", type=int, default=5, help="SPI bus number. Default: 5")
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="SPI chip select/device number. Default: 0",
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
    if spidev is None:
        print(
            "Missing dependency: install with 'python3 -m pip install spidev'",
            file=sys.stderr,
        )
        return 1

    spi = spidev.SpiDev()
    try:
        spi.open(args.bus, args.device)
        spi.mode = 0
        spi.max_speed_hz = SPI_SPEED_HZ
        spi.bits_per_word = 8
        print(f"Testing {args.count} LED(s) on /dev/spidev{args.bus}.{args.device}")
        run_tests(spi, args.count, args.brightness, args.speed)
    except FileNotFoundError:
        print(
            f"/dev/spidev{args.bus}.{args.device} not found. Enable SPI first.",
            file=sys.stderr,
        )
        return 1
    except PermissionError:
        print(
            f"Permission denied for /dev/spidev{args.bus}.{args.device}. Try sudo.",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        with contextlib.suppress(Exception):
            off(spi, args.count, 0)
        spi.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

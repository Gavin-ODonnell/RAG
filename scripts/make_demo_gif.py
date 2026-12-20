"""Record a terminal session of the ``rag`` command and render it as docs/demo.gif.

Each command is run for real against the current database and Ollama; its
standard output is captured as it streams, with timestamps, and replayed as
terminal frames. Long pauses (model loading, waiting for the first token) are
shortened so the GIF stays watchable. Standard error is not shown.

Run from the repository root after ``rag ingest samples``:

    python scripts/make_demo_gif.py [output.gif] [--font path/to/mono.ttf]
"""

import argparse
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "docs" / "demo.gif"

COMMANDS = [
    ["rag", "ask", "What are the six Functions of the CSF 2.0 Core?"],
    ["rag", "ask", "Who won the 2018 FIFA World Cup?"],
]

COLUMNS = 104
ROWS = 12
FONT_SIZE = 16
PADDING = 16
BACKGROUND = (24, 26, 33)
FOREGROUND = (220, 223, 228)
PROMPT_COLOR = (126, 201, 120)

TYPING_DELAY = 0.035  # seconds per character of a typed command
FRAME_STEP = 0.08  # output arriving within this many seconds shares a frame
MAX_PAUSE = 1.2  # longer pauses are shortened to this
COMMAND_PAUSE = 2.5  # hold after each command's output
FINAL_HOLD = 5.0

FONT_CANDIDATES = [
    Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "CascadiaMono.ttf",
    Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "consola.ttf",
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
    Path("/System/Library/Fonts/Menlo.ttc"),
]


@dataclass
class Event:
    """Terminal text appended at ``time`` seconds into the recording."""

    time: float
    text: str


def quote(arg: str) -> str:
    return f'"{arg}"' if " " in arg else arg


def record(commands: list[list[str]]) -> list[Event]:
    """Type and run each command; returns the terminal output as timed events."""
    events: list[Event] = []
    clock = 0.0
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    for number, command in enumerate(commands):
        events.append(Event(clock, "\n$ " if number else "$ "))
        clock += 0.6
        for ch in " ".join(quote(a) for a in command):
            events.append(Event(clock, ch))
            clock += TYPING_DELAY
        events.append(Event(clock, "\n"))
        clock += 0.3

        chunks: list[tuple[float, str]] = []
        start = time.monotonic()
        # "rag" is shown; the same CLI is run through this interpreter.
        argv = [sys.executable, "-m", "pdfrag.cli", *command[1:]]
        proc = subprocess.Popen(
            argv, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )

        def read(stream=proc.stdout) -> None:
            decoder_buffer = b""
            while data := stream.read1(256):
                decoder_buffer += data
                try:
                    text = decoder_buffer.decode("utf-8")
                except UnicodeDecodeError:
                    continue
                decoder_buffer = b""
                chunks.append((time.monotonic() - start, text.replace("\r\n", "\n")))

        reader = threading.Thread(target=read)
        reader.start()
        proc.wait()
        reader.join()
        if proc.returncode != 0:
            sys.exit(f"{' '.join(command)} exited with {proc.returncode}; is the stack running?")

        previous = 0.0
        for at, text in chunks:
            clock += min(at - previous, MAX_PAUSE)
            previous = at
            events.append(Event(clock, text))
        clock += COMMAND_PAUSE
    events.append(Event(clock, "\n$ "))
    return events


def screen_lines(text: str) -> list[str]:
    """The visible terminal rows: hard-wrapped at ``COLUMNS``, last ``ROWS`` kept."""
    rows: list[str] = []
    for line in text.split("\n"):
        while len(line) > COLUMNS:
            rows.append(line[:COLUMNS])
            line = line[COLUMNS:]
        rows.append(line)
    return rows[-ROWS:]


def load_font(path: Path | None) -> ImageFont.FreeTypeFont:
    for candidate in [path] if path else FONT_CANDIDATES:
        if candidate and candidate.exists():
            return ImageFont.truetype(str(candidate), FONT_SIZE)
    return ImageFont.load_default(FONT_SIZE)


def render(text: str, font: ImageFont.FreeTypeFont, cursor: bool) -> Image.Image:
    cell_w = font.getlength("M")
    ascent, descent = font.getmetrics()
    line_h = ascent + descent + 4
    width = int(PADDING * 2 + cell_w * COLUMNS)
    height = PADDING * 2 + line_h * ROWS
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    rows = screen_lines(text)
    for i, row in enumerate(rows):
        y = PADDING + i * line_h
        if row.startswith("$ "):
            draw.text((PADDING, y), "$", font=font, fill=PROMPT_COLOR)
            draw.text((PADDING + cell_w * 2, y), row[2:], font=font, fill=FOREGROUND)
        else:
            draw.text((PADDING, y), row, font=font, fill=FOREGROUND)
    if cursor:
        x = PADDING + cell_w * len(rows[-1])
        y = PADDING + (len(rows) - 1) * line_h
        draw.rectangle([x, y + 2, x + cell_w - 1, y + ascent + descent], fill=FOREGROUND)
    return image


def build_frames(events: list[Event], font) -> tuple[list[Image.Image], list[int]]:
    """Group events into frames; returns the images and their durations in ms."""
    frames: list[Image.Image] = []
    times: list[float] = []
    text = ""
    i = 0
    while i < len(events):
        frame_time = events[i].time
        while i < len(events) and events[i].time - frame_time < FRAME_STEP:
            text += events[i].text
            i += 1
        frames.append(render(text, font, cursor=True))
        times.append(frame_time)
    durations = [max(20, int((b - a) * 1000)) for a, b in zip(times, times[1:])]
    durations.append(int(FINAL_HOLD * 1000))
    return frames, durations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", nargs="?", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--font", type=Path, help="monospace TrueType font")
    args = parser.parse_args()

    events = record(COMMANDS)
    frames, durations = build_frames(events, load_font(args.font))
    palette = frames[-1].quantize(colors=16)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"wrote {args.output} ({len(frames)} frames, {sum(durations) / 1000:.1f} s)")


if __name__ == "__main__":
    main()

# video-strips

Video Strips turns a local video into timed contact sheets and measures how far picture changes fall from nearby sound hits.

![Timed sheet from the demo: a one-frame flash flagged at 1.00 s, with the tone marked just after it](examples/demo-sheet.jpg)

This is the demo below. The red frame is a single white flash, and the mark under it is a tone that lands 0.1 s late.

## Install

Use Python 3.10+ and FFmpeg with ffprobe and libx264 on your PATH. From this folder run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

To use it as an agent skill, copy this whole folder into your agent's skills folder (for Claude Code, `~/.claude/skills/video-strips`) and run the commands from there.

## Example

```sh
python examples/demo.py
```

To run the demo again, first move or delete `output/`; it does not overwrite files. The demo creates two seconds of teal video, flashes white for one frame at 1.00 s and adds a tone at 1.10 s. Open `output/analysis/hits-01.jpg` for the flash and `report.md` in the same folder for the measured offset. A positive value means the sound comes later.

For your own clip, use a fresh output directory. Times stay relative to the original recording.

```sh
python scripts/strips.py output/flash.mp4 --start 0.5 --end 1.5 --at 1 --out output/detail
```

`sheet-*.jpg` shows the timeline. Yellow borders flag jumps, blue marks motion and red marks flashes. `data.json` contains event times, holds and audio estimates. For untimed sheets without Python, run `bash scripts/strips.sh output/flash.mp4 output/plain`.

## Limits

- Analysis resamples to a constant rate up to 60 fps. Short events can disappear. Fast camera moves can look like cuts, and tempo can be half or double.
- Work in sections of 30 minutes or less. Memory use grows with duration. Long sections may have fewer thumbnails per second.
- Optional speech needs faster-whisper and a local model directory passed with `--speech-model`. Check transcripts before sharing. Output includes the input filename and frames.

## Tests

`python -m unittest discover -s tests` generates test clips with known cuts, flashes, clicks and silent sections.

Built with AI coding tools. MIT licence.

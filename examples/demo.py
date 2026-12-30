"""Put a white frame at 1 s and a tone 100 ms later."""

import subprocess
import sys
from pathlib import Path

folder = Path("output")
folder.mkdir(exist_ok=True)
clip = folder / "flash.mp4"
subprocess.run(
    [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "lavfi",
        "-i",
        "color=0x164653:s=384x216:r=30:d=2,drawbox=color=white:t=fill:enable='eq(n,30)'",
        "-f",
        "lavfi",
        "-i",
        "sine=f=3000:r=48000:d=0.06,adelay=1100:all=1,apad=whole_dur=2",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        str(clip),
    ],
    check=True,
)
script = Path(__file__).resolve().parents[1] / "scripts" / "strips.py"
subprocess.run(
    [
        sys.executable,
        str(script),
        str(clip),
        "--at",
        "1",
        "--out",
        str(folder / "analysis"),
    ],
    check=True,
)

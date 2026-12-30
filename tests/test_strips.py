import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
TMP = Path(tempfile.mkdtemp(prefix="strips-test-"))


def ff(*a):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *a], check=True)


def run(clip, *flags, ok=True):
    out = Path(tempfile.mkdtemp(dir=TMP))
    p = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "strips.py"),
            str(clip),
            "--out",
            str(out),
            *flags,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if ok and p.returncode:
        raise AssertionError(p.stdout + p.stderr)
    data = out / "data.json"
    return p, (json.loads(data.read_text()) if data.exists() else None), out


def near(events, t, tol, kind=None):
    return [
        e
        for e in events
        if abs(e["t"] - t) <= tol and (kind is None or e["kind"] == kind)
    ]


CLIP = TMP / "known it's.mp4"


def setUpModule():
    # 9 s, 60 fps, vertical. Scene A, hard cut at 3.0 to B, ONE-frame white flash at 4.5, still from 5 to 7, cut at 7.0 to C.
    # Clicks at 1.0, 3.0, 4.5 and 7.1 (the last is 100 ms after its cut). Name has a space and a quote on purpose.
    click = "+".join(f"between(t,{t},{t}+0.03)" for t in (1.0, 3.0, 4.5, 7.1))
    ff(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=360x640:r=60:d=3",
        "-f",
        "lavfi",
        "-i",
        "mandelbrot=s=360x640:r=60,trim=duration=2,setpts=PTS-STARTPTS",
        "-f",
        "lavfi",
        "-i",
        "color=c=0x204080:s=360x640:r=60:d=2",
        "-f",
        "lavfi",
        "-i",
        "rgbtestsrc=s=360x640:r=60:d=2",
        "-f",
        "lavfi",
        "-i",
        "sine=f=3000:r=48000:d=9",
        "-filter_complex",
        "[0]format=yuv420p,setsar=1[a];[1]format=yuv420p,setsar=1[b];[2]format=yuv420p,setsar=1[c];[3]format=yuv420p,setsar=1[d];"
        "[a][b][c][d]concat=n=4:v=1:a=0,drawbox=color=white:t=fill:enable='between(n,270,270)'[v];"
        f"[4]volume=0:enable='not({click})'[s]",
        "-map",
        "[v]",
        "-map",
        "[s]",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        str(CLIP),
    )


class Known(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.d, cls.out = run(CLIP)

    def test_cuts_found_on_the_frame(self):
        for t in (3.0, 7.0):
            self.assertTrue(
                near(self.d["events"], t, 0.018, "jump"), (t, self.d["events"])
            )

    def test_one_frame_flash_is_not_lost(self):
        self.assertTrue(near(self.d["events"], 4.5, 0.02, "flash"), self.d["events"])

    def test_hold_reported(self):
        self.assertTrue(
            any(
                abs(h["from"] - 5) < 0.1 and abs(h["to"] - 7) < 0.1
                for h in self.d["holds"]
            ),
            self.d["holds"],
        )

    def test_clicks_timed(self):
        for t in (1.0, 3.0, 4.5, 7.1):
            self.assertTrue(
                any(abs(h - t) < 0.015 for h in self.d["audio"]["hits"]),
                (t, self.d["audio"]["hits"]),
            )

    def test_no_invented_clicks(self):
        self.assertLessEqual(len(self.d["audio"]["hits"]), 8, self.d["audio"]["hits"])

    def test_sync_offset(self):
        on, late = (
            near(self.d["events"], 3.0, 0.02)[0],
            near(self.d["events"], 7.0, 0.02)[0],
        )
        self.assertLess(abs(on["to_sound_ms"]), 25)
        self.assertAlmostEqual(late["to_sound_ms"], 100, delta=25)

    def test_pictures_cover_everything(self):
        self.assertEqual(self.d["pictures"], 72)
        self.assertEqual(self.d["fps_used"], 8)
        self.assertEqual(len(list(self.out.glob("sheet-*.jpg"))), len(self.d["sheets"]))
        self.assertTrue(list(self.out.glob("hits-*.jpg")))

    def test_image_sizes_stay_readable(self):
        from PIL import Image

        for p in self.out.glob("*.jpg"):
            with Image.open(p) as im:
                w, h = im.size
            self.assertLessEqual(max(w, h), 1998, p.name)


class Edges(unittest.TestCase):
    def test_beat_under_a_long_bass_note(self):
        # 120 BPM kicks (60 Hz, 80 ms) over a steady 45 Hz note; from 6 s everything is three times louder.
        c = TMP / "beat.mp4"
        ff(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x180:r=30:d=12",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc='(1+2*gte(t,6))*(0.05*sin(2*PI*45*t)+0.25*sin(2*PI*60*mod(t,0.5))*lt(mod(t,0.5),0.08))':s=48000:d=12",
            "-pix_fmt",
            "yuv420p",
            "-b:a",
            "256k",
            str(c),
        )
        _, d, out = run(c)
        a = d["audio"]
        self.assertAlmostEqual(a["bpm"], 120, delta=1)
        off = [min(t % 0.5, 0.5 - t % 0.5) for t, _ in a["low"]]
        self.assertGreaterEqual(sum(o < 0.03 for o in off), 22, a["low"])
        self.assertLessEqual(sum(o >= 0.03 for o in off), 2, a["low"])
        self.assertAlmostEqual(a["jump"]["t"], 6, delta=0.06)
        self.assertIn("often the drop", (out / "report.md").read_text())

    def test_no_sound_track(self):
        c = TMP / "mute.mp4"
        ff(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=640x360:r=30:d=2",
            "-pix_fmt",
            "yuv420p",
            str(c),
        )
        _, d, out = run(c)
        self.assertIsNone(d["audio"])
        self.assertIn("no sound track", (out / "report.md").read_text().lower())

    def test_silent_track(self):
        c = TMP / "silent.mp4"
        ff(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=640x360:r=30:d=2",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000",
            "-shortest",
            "-pix_fmt",
            "yuv420p",
            str(c),
        )
        _, d, out = run(c)
        self.assertEqual(d["audio"]["hits"], [])
        self.assertIn("sound track is silent", (out / "report.md").read_text())

    def test_black_background_edit(self):
        # Small bright shapes on black. Hard cut at 1.5, small pop at 2.5 while digits spin, slide from 3.5 to 3.7, hold.
        c = TMP / "black.mp4"
        ff(
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=360x640:r=60:d=5",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=80x40:r=60:d=5",
            "-f",
            "lavfi",
            "-i",
            "color=c=white:s=120x60:r=60:d=5",
            "-filter_complex",
            "[0]drawbox=x=60:y=100:w=240:h=50:color=white:t=fill:enable='lt(t,1.5)',drawbox=x=90:y=300:w=180:h=120:color=red:t=fill:enable='between(t,1.5,3.499)'[a];"
            "[a][1]overlay=x=140:y=460:enable='between(t,1.5,3.499)'[b];[b]drawbox=x=100:y=180:w=160:h=40:color=yellow:t=fill:enable='between(t,2.5,3.499)'[c];"
            "[c][2]overlay=x='if(lt(t,3.4),-200,if(lt(t,3.7),-120+(t-3.4)/0.3*(t-3.4)/0.3*240,120))':y=300:enable='gte(t,3.5)'[v]",
            "-map",
            "[v]",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            str(c),
        )
        _, d, _ = run(c)
        ev = d["events"]
        cut = near(ev, 1.5, 0.018, "jump")
        self.assertTrue(cut and cut[0]["big"], ev)
        self.assertTrue(near(ev, 2.5, 0.018, "jump"), ev)
        self.assertTrue(near(ev, 3.5, 0.018, "jump"), ev)
        self.assertLessEqual(len(ev), 8, ev)

    def test_big_pictures_fit(self):
        from PIL import Image

        _, d, out = run(CLIP, "--big", "--start", "2", "--end", "5")
        self.assertEqual(d["pictures"], 24)
        for f in out.glob("*.jpg"):
            with Image.open(f) as im:
                self.assertLessEqual(max(im.size), 1998)
                self.assertGreater(im.size[0], 1100)

    def test_other_files_in_the_folder_are_left_alone(self):
        out = Path(tempfile.mkdtemp(dir=TMP))
        mine = out / "sheet-99.jpg"
        mine.write_text("someone else's")
        p = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "strips.py"),
                str(CLIP),
                "--out",
                str(out),
                "--end",
                "1",
            ],
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(mine.read_text(), "someone else's")

    def test_very_short(self):
        c = TMP / "short.mp4"
        ff(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=640x360:r=30:d=0.2",
            "-pix_fmt",
            "yuv420p",
            str(c),
        )
        _, d, _ = run(c)
        self.assertGreaterEqual(d["pictures"], 1)

    def test_long_video_says_it_got_sparser(self):
        c = TMP / "long.mp4"
        ff(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x180:r=10:d=400",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "ultrafast",
            str(c),
        )
        _, d, out = run(c)
        self.assertLess(d["fps_used"], 8)
        self.assertIn("sparser", (out / "report.md").read_text())
        self.assertLessEqual(len(d["sheets"]), 12)

    def test_part_of_a_video_keeps_real_times(self):
        _, d, _ = run(CLIP, "--start", "2.5", "--end", "4")
        self.assertTrue(near(d["events"], 3.0, 0.02, "jump"), d["events"])
        self.assertTrue(
            any(abs(h - 3.0) < 0.015 for h in d["audio"]["hits"]), d["audio"]["hits"]
        )

    def test_rotated_phone_video(self):
        a, c = TMP / "land.mp4", TMP / "rot.mp4"
        ff(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=640x360:r=30:d=1",
            "-pix_fmt",
            "yuv420p",
            str(a),
        )
        ff("-display_rotation", "90", "-i", str(a), "-c", "copy", str(c))
        _, d, _ = run(c)
        self.assertGreater(d["height"], d["width"])

    def test_bad_inputs_fail_clearly(self):
        for bad in (TMP / "missing.mp4", __file__):
            p, _, _ = run(bad, ok=False)
            self.assertNotEqual(p.returncode, 0)
            self.assertNotIn("Traceback", p.stderr)


class Shell(unittest.TestCase):
    def test_plain_version(self):
        out = TMP / "sh out"
        p = subprocess.run(
            ["/bin/bash", str(SCRIPTS / "strips.sh"), str(CLIP), str(out)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(list(out.glob("sheet-*.jpg")))
        self.assertTrue(list(out.glob("sound-*.png")))
        self.assertIn("3.0", (out / "report.txt").read_text())
        p = subprocess.run(
            ["/bin/bash", str(SCRIPTS / "strips.sh"), str(CLIP), str(out), "3.0"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue((out / "hit-3.0.jpg").exists())


if __name__ == "__main__":
    unittest.main(verbosity=1)

#!/bin/bash
# The plain version of strips.py: only ffmpeg and ffprobe, no Python.
#   strips.sh VIDEO OUT_FOLDER           sheets (8 pictures a second), sound pictures and a cut list
#   strips.sh VIDEO OUT_FOLDER 12.4      every frame around 12.4 s
# No times on the pictures (Homebrew ffmpeg has no text drawing), so read them by position: see report.txt.
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,5p' "$0" | cut -c3-; exit 2; }
video=$1 out=$2 at=${3:-}
[ -f "$video" ] || { echo "strips: no such file: $video" >&2; exit 1; }
case $video in /*) ;; *) video=$PWD/$video ;; esac
mkdir -p "$out"

size=$(ffmpeg -hide_banner -i "$video" -frames:v 1 -vf showinfo -f null - 2>&1 | sed -nE 's/.* s:([0-9]+)x([0-9]+) .*/\1 \2/p' | head -1)
[ -n "$size" ] || { echo "strips: can't read any picture in $video" >&2; exit 1; }
w=${size% *} h=${size#* }
if [ "$h" -gt "$w" ]; then cell=150 rows=6; else cell=200 rows=10; fi

if [ -n "$at" ]; then
  [[ $at =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "strips: give the time in seconds, like 12.4" >&2; exit 2; }
  from=$(awk -v t="$at" 'BEGIN{f=t-0.2; if(f<0)f=0; printf "%.3f", f}')
  ffmpeg -v error -n -ss "$from" -i "$video" -an -vf "scale=$cell:-2,tile=8x4:padding=3:color=gray" -fps_mode passthrough -frames:v 1 "$out/hit-$at.jpg"
  echo "$out/hit-$at.jpg: every frame, left to right, starting at $from s"
  exit 0
fi

if [ -e "$out/report.txt" ] || compgen -G "$out/sheet-*.jpg" >/dev/null; then echo "choose a fresh output folder" >&2; exit 2; fi
ffmpeg -v error -n -i "$video" -an -vf "fps=8,scale=$cell:-2,tile=8x$rows:padding=3:color=gray" "$out/sheet-%02d.jpg"
has_sound=$(ffprobe -v error -select_streams a:0 -show_entries stream=index -of csv=p=0 "$video")
if [ -n "$has_sound" ]; then
  n=0
  for s in "$out"/sheet-*.jpg; do
    # Top: loudness over time. Bottom: low sounds at the bottom, high sounds at the top.
    ffmpeg -v error -n -ss $((n * rows)) -t "$rows" -i "$video" -filter_complex \
      "[0:a:0]aresample=async=1:first_pts=0,aformat=channel_layouts=mono,apad=whole_dur=$rows,asplit[a][b];[a]showwavespic=s=1200x140:colors=orange[w];[b]showspectrumpic=s=1200x260:legend=0:scale=log:fscale=log[p];[w][p]vstack" \
      -frames:v 1 "$out/sound-$(printf %02d $((n + 1))).png"
    n=$((n + 1))
  done
fi
{
  echo "Each sheet is $rows seconds. Each row is 1 second. Each picture is 0.125 s after the one on its left."
  echo "Sheet 2 starts at $rows s, sheet 3 at $((rows * 2)) s, and so on. sound-NN.png is the sound of sheet NN, left to right."
  [ -n "$has_sound" ] || echo "This video has no sound track."
  echo "Shorter things than 0.125 s can be missing here: run it again with a time to see every frame."
  echo; echo "Biggest picture changes, in seconds (misses many cuts, above all on black backgrounds; check the Python report for smaller changes):"
  ffmpeg -hide_banner -i "$video" -an -vf "scale=320:-2,select='gt(scene,0.25)',showinfo" -f null - 2>&1 | sed -nE 's/.*pts_time:([0-9.]+).*/  \1/p'
  if [ -n "$has_sound" ]; then
    echo; echo "Loudness:"
    ffmpeg -hide_banner -nostats -i "$video" -vn -af ebur128=peak=true -f null - 2>&1 | sed -nE '/Summary/,$p' | grep -E 'I:|LRA:|Peak:' || true
  fi
} > "$out/report.txt"
cat "$out/report.txt"; ls "$out"/sheet-*.jpg "$out"/sound-*.png 2>/dev/null || true

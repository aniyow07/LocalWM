#!/bin/bash
# The long training run on a rented Linux machine. Inside tmux, from the project folder:
#
#   bash tools/night.sh AE_FOLDER STEPS WINDOWS [off]
#
# WINDOWS is how many it learns from at once (--mb). The model is saved every 10 minutes. After 1, 3 and 6 hours and at
# the end it dreams, so that there is something to look at. "off" then shuts the machine down, so that it stops
# costing money. The run ends by itself after HOURS at the latest, even if it crashes.
#
# Settings, written in front of the command:
#   OUT=runs/wm   HOURS=13   PY=.venv/bin/python
#   MORE="--place --init runs/wm/model.pt"     more options for training

ae_folder=$1
steps=$2
windows=$3
when_done=$4
OUT=${OUT:-runs/wm}
HOURS=${HOURS:-13}
PY=${PY:-.venv/bin/python}
mkdir -p "$OUT/dreams"

dream() { # name, more options
  local name=$1
  shift
  $PY -m lastlocal.train --data "$ae_folder" --out "$OUT" --dream 12 --seconds 10 --split val "$@" \
    > "$OUT/dreams/$name.txt" 2>&1
  for video in "$OUT"/dream-*.mp4; do
    [ -e "$video" ] && mv "$video" "$OUT/dreams/$name-$(basename "$video")"
  done
}

dream_on_the_way() {
  local last=0
  for hour in 1 3 6; do
    sleep $(((hour - last) * 3600))
    last=$hour
    dream "hour$hour"
  done
}

dream_on_the_way &
dreamer=$!

end=$(($(date +%s) + HOURS * 3600))
for try in 1 2 3; do # after a crash it continues from the last save
  left=$((end - $(date +%s)))
  [ $left -gt 60 ] || break
  # $MORE stays without quotes: it is several options
  timeout --signal=INT $left $PY -m lastlocal.train --data "$ae_folder" --out "$OUT" \
    --steps "$steps" --mb "$windows" --compile $MORE >> "$OUT/train.log" 2>&1
  code=$?
  echo "training ended with code $code" >> "$OUT/train.log"
  if [ $code -eq 0 ] || [ $code -eq 124 ]; then # finished, or out of time
    break
  fi
done

kill $dreamer 2>/dev/null
dream end
dream end-near --near
dream end-refs --refs
dream end-12-passes --denoise 12
sync
[ "$when_done" = off ] && sudo shutdown -h now

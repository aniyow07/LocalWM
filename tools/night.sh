#!/bin/bash
# The long run on the VM. Usage, inside tmux from the project folder:  bash tools/night.sh AE_FOLDER STEPS WINDOWS [off]
# Trains, lets the model dream after 1, 3 and 6 hours and at the end, and with "off" shuts the VM down so that it stops costing money.
# Ends by itself after HOURS (13) at the latest, crashes included; the model is saved every 10 minutes.
# Settings: OUT=runs/wm, HOURS=13, MORE="--place --init runs/wm/model.pt" for further training options.
AE=$1; STEPS=$2; MB=$3; OUT=${OUT:-runs/wm}; HOURS=${HOURS:-13}; PY=${PY:-.venv/bin/python}
mkdir -p $OUT/dreams
dream() {   # name, extra arguments
  $PY -m lastlocal.train --data $AE --out $OUT --dream 12 --seconds 10 --split val "${@:2}" > $OUT/dreams/$1.txt 2>&1
  for f in $OUT/dream-*.mp4; do [ -e "$f" ] && mv "$f" "$OUT/dreams/$1-$(basename "$f")"; done
}
(last=0; for h in 1 3 6; do sleep $(((h - last) * 3600)); last=$h; dream hour$h; done) &
watcher=$!
end=$(($(date +%s) + HOURS * 3600))
for try in 1 2 3; do                      # a crash continues from the last save
  left=$((end - $(date +%s))); [ $left -gt 60 ] || break
  timeout --signal=INT $left $PY -m lastlocal.train --data $AE --out $OUT --steps $STEPS --mb $MB --compile $MORE >> $OUT/train.log 2>&1
  code=$?; echo "training ended with code $code" >> $OUT/train.log
  [ $code -eq 0 ] || [ $code -eq 124 ] && break
done
kill $watcher 2>/dev/null
dream end; dream end-near --near; dream end-no-recall --recall 0; dream end-12-passes --denoise 12
sync
[ "$4" = off ] && sudo shutdown -h now

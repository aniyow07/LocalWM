# The dataset

Made only by the simulator in `lastlocal/`. No photographs or footage of real places or people.

```
# 1,002 clips, 300,600 pictures at 15 a second
python -m lastlocal.record --out data_v2 --split train --rides 334 --jobs 4
python -m lastlocal.record --out data_v2 --split val --rides 20 --jobs 4
python -m lastlocal.record --out data_v2 --split test --rides 20 --jobs 4

# a report, videos of a few rides, and sheets of many coaches, in review/
python -m lastlocal.review --data data_v2
```

The rides are played by a script (`lastlocal/driver.py`), not by a person. A ride is three 20-second
clips. Within a clip the lights are on and nothing lasting changes. Between clips the lights fail,
and people, bags, doors and the man may change. Pictures are never dark: code fades the finished
picture. The three splits use different seeds, so no coach appears in two of them.

`clip.npz`, for T pictures:

| Name | Shape | Meaning |
| --- | --- | --- |
| `move` | T, 4 | what really moved since the previous picture: metres forward, metres right, radians turned, radians tilted |
| `threat` | 3, 9, 16 each | his outline in the view, how near he is, whether he stands (from the game state) |
| `fan`, `doors` | T, 2 and 2 | fan angle as sine and cosine; how far each door pair is open |
| `pose` | T, 5 | where each picture is seen from: x, z, yaw, pitch, eye height |
| `pixels` | T, 9 | how many pixels show each kind of thing (`render.KINDS`). For checking only |
| `kinds` | T/5, 144, 256 | what each pixel shows, for every fifth picture |
| `state`, `keys`, `doing`, `tick` | 601 rows | the run at 30 ticks a second, and which tick each picture shows |
| `view_pose`, `view_fan` | 28 rows | where each picture in `views.mkv` was taken (the first 8 are the reference views) |

To draw the same rides at 10 pictures a second, record again with `--fps 10` and another `--out`.

## Tools

Besides the commands in the README:

| File | What it does |
| --- | --- |
| `tools/night.sh` | a long training run on a rented Linux machine that ends by itself |
| `tools/playtest.py` | scripted players; compares the network with the 3D version |
| `tools/replay.py` | feeds recorded clips through the play window's code |
| `tools/forget.py` | looks away and back, and measures what the network forgot |
| `tools/film.py` | films a whole round with its sound; a script plays, not a person |

Each file starts with how to run it. `python -m pytest -q tests` runs the tests, which need `ffmpeg` too.

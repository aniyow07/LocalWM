# Last Local

A first-person horror game in one Mumbai local train coach at midnight. A neural network draws it, picture by picture, from
its own past pictures, your movement and the state of the game. There is also a plain 3D version, which made the footage that
the network learned from.

## Play

You need Python 3.12 and a graphics card with OpenGL 3.3. On Windows, from this folder:

    python -m venv .venv
    .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
    .venv\Scripts\python -m pip install -r requirements.txt

Then double-click `play.bat`, or run `python -m lastlocal.play`, for the 3D version.

`play-ai.bat` starts the version that the network draws. It needs an NVIDIA card and two trained files that are too large for
this repository: `runs/wm3/model.pt` and `runs/ae_c/ae.pt`. Train them as described below. On a laptop with an RTX 5050
a picture takes about 40 ms, enough for the game's 15 pictures a second.

WASD to walk, the mouse to look, R starts again, M turns the sound off and on, F1 shows numbers, Esc gives the mouse back and
then quits. `python -m lastlocal.play --free` has no rules: walk about for as long as you like.

## The round

It lasts three minutes. He moves only when the lights fail. If you were looking at him just before, he stays where he is, but
only twice in a row; otherwise he comes nearer, and if he was already beside you, he takes you. The fans slow and the light
sinks before every failure that counts. When the display names a doorway, stand in it and he goes back. At the last stop the
open doors are behind him. The rules and all their numbers are in `lastlocal/game.py`.

## What the network does, and what it does not

- Plain code decides the rules, the movement, who is where, the fades to black, the words and the sounds.
- The network is told the game state: where the camera is, where people, bags and lamps are, and what they look like.
- After every failure of the lights the 3D version draws the first picture, and eight reference views if the coach changed.
  The network draws every other picture.
- It makes mistakes: smearing, faces that wobble, and now and then a person drawn badly.

## Train it

Needs `ffmpeg` on the path, an NVIDIA card and `pip install lpips torchvision`. The long runs took hours on a rented card.

    python -m lastlocal.record --out data_v2 --split train --rides 334 --jobs 4        # the footage; also val and test, see DATASET.md
    python -m lastlocal.review --data data_v2                                          # videos, sheets and a report
    python -m lastlocal.autoencoder train --data data_v2 --out runs/ae_c --channels 32 --short --edges 1 --heads .5 --noise .05 --steps 16000
    python -m lastlocal.autoencoder encode --data data_v2 --out runs/ae_c              # every clip as small codes
    python -m lastlocal.clips --data data_v2 --ae runs/ae_c                            # who is where in every clip
    python -m lastlocal.train --data runs/ae_c --out runs/wm --steps 40000 --compile   # draws the next picture
    python -m lastlocal.train --data runs/ae_c --out runs/wm3 --init runs/wm/model.pt --people --light --drift 0.3 --fade 0.4 --steps 13500 --compile
    python -m lastlocal.train --data runs/ae_c --out runs/wm3 --dream 12               # let it draw 10 seconds on its own

The model that I play went from the first `train` line to the second through a few shorter runs that added one option at a time.

## Tools

| File | What it does |
| --- | --- |
| `tools/night.sh` | a long training run on a rented Linux machine that ends by itself |
| `tools/playtest.py` | scripted players; compares the network with the 3D version |
| `tools/replay.py` | feeds recorded clips through the play window's code |
| `tools/forget.py` | looks away and back, and measures what the network forgot |
| `tools/film.py` | films a whole round with its sound; a script plays, not a person |
| `tools/make_people.py`, `make_man.py`, `glb.py` | make `lastlocal/people.npz` |

`python -m pytest -q tests` runs the tests. They need `ffmpeg` too.

To make the people again you need Blender and MakeHuman's free models. The man has his own script; run it from an empty folder
beside or above `makehuman`, then add him to the others:

    blender --background --python tools/make_people.py -- <makehuman>/makehuman/data lastlocal/people.npz
    blender --background --factory-startup --python <this folder>/tools/make_man.py
    python tools/glb.py <that empty folder> lastlocal/people.npz

## Credits

The network follows the design of [noclip](https://github.com/Yelar/noclip) (Apache License 2.0). The people come from
[MakeHuman](https://github.com/makehumancommunity/makehuman)'s CC0 models. All sounds are made in code. Details are in `NOTICE`.

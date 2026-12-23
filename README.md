# LocalWM

A horror game on a Mumbai local at midnight, except what you see isn't really there. A neural net makes up the frames while you play.

https://github.com/user-attachments/assets/c7944ac3-1b95-4d39-a911-df49780c903c

(scripted run, cut together from two rides)

There's a man in a wet white shirt on the train. He only moves when the lights go out. Get off before he gets to you.

I just wanted to train a world model, and this is where it ended up. It's 27M parameters and runs at 15 FPS on my laptop (RTX 5050).

## How it works

I made a rough 3D version of the coach and recorded about 6 hours of walking around in it. Then I trained a small diffusion model on that to guess the next frame from the last 23 and whatever you're pressing.

The model only draws. The rules, the blackouts and the man are normal code, and the model gets told where everything is.

If it runs too long it starts to lose the plot, so every blackout is secretly a reset. While it's dark, the 3D version slips in one clean frame and the model carries on from there.

Faces are still smeary and sometimes a passenger just disappears. Kind of works for a horror game.

## Play

Windows, Python 3.12:

```
git clone https://github.com/aniyow07/LocalWM
cd LocalWM
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
```

Run `play.bat` for the 3D version. `play-ai.bat` is the real thing, but it needs an NVIDIA card and the trained models, and those are too big for GitHub. You can train your own below.

WASD and mouse. R restarts, M mutes, Esc lets go of the mouse.

Tip: he can't move if you were looking at him right before the lights went out. That only works twice in a row.

<details>
<summary>Train your own</summary>

Needs an NVIDIA card, `ffmpeg`, and `pip install lpips torchvision`. Use the Python in `.venv`. My long runs cost about $15 on a rented L4.

```
# record the footage
python -m lastlocal.record --out data_v2 --split train --rides 334 --jobs 4
python -m lastlocal.record --out data_v2 --split val --rides 20 --jobs 4
python -m lastlocal.record --out data_v2 --split test --rides 20 --jobs 4

# autoencoder
python -m lastlocal.autoencoder train --data data_v2 --out runs/ae_c --channels 32 --short --edges 1 --heads .5 --noise .05 --steps 16000
python -m lastlocal.autoencoder encode --data data_v2 --out runs/ae_c
python -m lastlocal.clips --data data_v2 --ae runs/ae_c

# world model
python -m lastlocal.train --data runs/ae_c --out runs/wm --steps 40000 --compile
python -m lastlocal.train --data runs/ae_c --out runs/wm3 --init runs/wm/model.pt --people --light --drift 0.3 --fade 0.4 --steps 13500 --compile
```

I did a few shorter runs in between those last two, so yours won't come out exactly the same. More about the footage in [DATASET.md](DATASET.md).

</details>

Built on ideas and some code from [noclip](https://github.com/Yelar/noclip) (Apache 2.0, see [NOTICE](NOTICE)). The people are [MakeHuman](https://github.com/makehumancommunity/makehuman) bodies.

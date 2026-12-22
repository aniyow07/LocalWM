# Last Local

A first-person horror game in one Mumbai local train coach at midnight, drawn by a neural network from past pictures and
the player's movement. So far: the simulator that makes the training footage, and the code that trains the networks.

    python -m lastlocal.record --rides 334 --jobs 4    # the dataset, see DATASET.md
    python -m lastlocal.review                         # videos, sheets and a report
    python -m lastlocal.bench                          # how fast the planned network would play here (untrained)
    python -m lastlocal.autoencoder train --data data_v2 --out runs/ae     # pictures to small codes and back
    python -m lastlocal.autoencoder encode --data data_v2 --out runs/ae
    python -m lastlocal.train --data runs/ae --out runs/wm --compile       # the network that draws the next picture
    python -m lastlocal.train --data runs/ae --out runs/wm --dream 12      # let it draw 10 seconds on its own
    python -m lastlocal.play                                               # walk through the coach (or double-click play.bat)
    python -m pytest -q tests

Training also needs `pip install lpips torchvision`. Only trainable on an NVIDIA card in reasonable time.

The people are in `lastlocal/people.npz`. To make them again with Blender, from MakeHuman's free models:

    blender --background --python tools/make_people.py -- <makehuman>/makehuman/data lastlocal/people.npz

The man has his own script, first written by Codex. Run it from an empty folder beside or above `makehuman`, then add him:

    blender --background --factory-startup --python tools/make_man.py
    python tools/glb.py <that folder> lastlocal/people.npz

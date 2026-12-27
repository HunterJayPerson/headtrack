# Helping out

The most useful thing is to say how it went, in an issue: which camera, which game, what worked and what didn't.
`headtrack.log` in the install folder has the details. It holds no pictures, but read it before you post it.
Please don't post `profile.npz`: it contains pictures of your face.

This repository is a copy. The work happens in a private one, and each change is checked and copied here
automatically, so a pull request can't be merged directly. They're still welcome: one that's accepted is
applied there, with credit to you, and appears here in the next copy.

To try a change: `Install.cmd` once, then `python install.py update` after each edit. Tests that run anywhere:
`pip install -r tests/requirements.txt`, then `pytest tests/test_solver.py`.

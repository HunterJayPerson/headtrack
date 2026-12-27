"""An installed copy on a computer with no camera and no NPU. Windows only: set HEADTRACK_HOME to the install folder."""
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

HOME = pathlib.Path(os.environ.get("HEADTRACK_HOME", "-"))
pytestmark = pytest.mark.skipif(not (HOME / "app").exists(), reason="HEADTRACK_HOME isn't an installed copy")


def test_the_networks_load_and_find_no_face_in_an_empty_picture():
    sys.path.insert(0, str(HOME / "app"))
    from headtrack.tracker import Tracker
    t = Tracker(HOME / "models", HOME / "app/headtrack/canonical_face_model.obj", 640, 480)
    empty = np.full((480, 640, 3), 90, np.uint8)
    assert t.rough(empty, empty[:, :, 0]) is None


def test_without_a_camera_it_says_so_and_closes_properly():
    if (HOME / "profile.npz").exists():
        pytest.skip("somebody uses this copy")
    r = subprocess.run([sys.executable, "-m", "headtrack", "--cameras"], cwd=HOME / "app", capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    if "==" in r.stdout:
        pytest.skip("this computer has a camera")
    r = subprocess.run([sys.executable, "-m", "headtrack", "--seconds", "12"], cwd=HOME / "app", capture_output=True, text=True, timeout=90)
    log = (HOME / "headtrack.log").read_text("utf-8")
    assert r.returncode == 0, r.stderr + log
    assert "no camera is connected" in log
    assert json.loads((HOME / "config.json").read_text())["output"] == "trackir"

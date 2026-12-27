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


def test_nothing_is_sent_when_it_starts(tmp_path):
    """OpenVINO reports each import to Google Analytics unless told not to. Watched here with the sending replaced."""
    watch = """if 1:
        import sys, time, urllib.request
        sent = []
        urllib.request.urlopen = lambda r, *a, **k: sent.append(getattr(r, "full_url", r))
        sys.path.insert(0, sys.argv[1])
        import %s
        time.sleep(3)
        print("SENT", len(sent))"""
    env = {k: v for k, v in os.environ.items() if k not in ("CI", "TF_BUILD", "JENKINS_URL", "OPENVINO_TELEMETRY_OPTOUT")}
    env |= {"LOCALAPPDATA": str(tmp_path), "HOME": str(tmp_path), "USERPROFILE": str(tmp_path)}
    run = lambda what: subprocess.run([sys.executable, "-c", watch % what, str(HOME / "app")], env=env, capture_output=True, text=True, timeout=90)
    assert "SENT 0" in run("headtrack.face").stdout
    assert not list(tmp_path.rglob("openvino_ga_cid"))
    assert "SENT 1" in run("openvino").stdout              # and this would have seen it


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

"""Puts the head tracker in place. `Install.cmd` runs this for you, after fetching Python.

  python install.py [install]   copy the program, fetch the models and game libraries (checked by SHA-256),
                                and add a Desktop shortcut
  python install.py update      copy the program only
  python install.py status      what is installed, and the last lines of its log
  python install.py uninstall   stop games from finding it, put back any other tracker's entry, remove the shortcut

It goes in your user folder, under `headtrack`; `--to FOLDER` changes that. Your settings (config.json) and what it
learned of your face (profile.npz) are left alone. `Install.cmd uninstall` also offers to delete the folder.
"""
import argparse
import concurrent.futures
import hashlib
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

SRC = pathlib.Path(__file__).resolve().parent
OT = "https://raw.githubusercontent.com/opentrack/opentrack/09932d14507be07cd89f6423ff103e5e63666e97/tracker-neuralnet/models/"
MODELS = {
    "head-pose-0.5-big.onnx": (OT + "head-pose-0.5-big.onnx", "12d000ca3e6ac7297c9471aabb763caf4c18d2df0376c2dccd53f243a00bb9fb"),
    "face_detection_yunet_2023mar.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"),
}
OPENTRACK = ("https://github.com/opentrack/opentrack/releases/download/opentrack-2026.1.0/opentrack-2026.1.0-win32-portable.7z",
             "92ed738f863d5a46c0a4518bc81ceb71c778804cb66b2108eee34c9962d71813")
SEVENZIP = ("https://github.com/ip7z/7zip/releases/download/26.06/7zr.exe",
            "e80db2dad715a6c5adabe292d31ed54e11f4e9b99ca349827b50573b175891bc")       # Windows 10 can't open .7z by itself
GAME = [f"install/modules/{n}" for n in ("NPClient.dll", "NPClient64.dll", "freetrackclient.dll", "freetrackclient64.dll", "TrackIR.exe")] + \
       ["install/doc/OPENTRACK-LICENSING.txt", "install/doc/settings/facetracknoir supported games.csv"]


def powershell(command):
    exe = pathlib.Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    subprocess.run([str(exe), "-NoProfile", "-Command", command], check=True, stdin=subprocess.DEVNULL)


def fetch(url, want, to):
    if to.exists() and hashlib.sha256(to.read_bytes()).hexdigest() == want:
        return f"{to.name}: already here"
    with urllib.request.urlopen(url, timeout=60) as r:
        got = r.read()
    if hashlib.sha256(got).hexdigest() != want:
        raise SystemExit(f"{to.name}: the download is not the file this was tested with. Nothing was replaced.")
    tmp = to.with_name(to.name + ".part")
    tmp.write_bytes(got)
    tmp.replace(to)
    return f"{to.name}: fetched"


def program(home):
    app = home / "app"
    if app.exists() and not (app / "headtrack/__main__.py").exists():
        sys.exit(f"{app} is somebody else's folder. Nothing was changed.")
    if app.exists():
        shutil.rmtree(app)
    for d in ("headtrack", "tests"):
        (app / d).mkdir(parents=True)
        for f in (SRC / d).iterdir():
            if f.is_file():
                shutil.copyfile(f, app / d / f.name)
    return f"program: copied to {app}"


def model(home, name):
    said = fetch(*MODELS[name], home / "models" / name)
    if name.endswith(".task"):             # a zip, of which one file is wanted
        with zipfile.ZipFile(home / "models" / name) as z:
            (home / "models/face_landmarks_detector.tflite").write_bytes(z.read("face_landmarks_detector.tflite"))
    return said


def game(home):
    """TrackIR's and FreeTrack's libraries, as opentrack builds them."""
    d = home / "game"
    names = [pathlib.PurePosixPath(g).name for g in GAME]
    if all((d / n).exists() for n in names):
        return "game libraries: already here"
    d.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=home) as t:
        t = pathlib.Path(t)
        fetch(*OPENTRACK, t / "ot.7z")
        fetch(*SEVENZIP, t / "7zr.exe")
        subprocess.run([str(t / "7zr.exe"), "x", "-y", "-bso0", "-bsp0", f"-o{t / 'ot'}", str(t / "ot.7z"), *GAME],
                       check=True, stdin=subprocess.DEVNULL)
        for g, n in zip(GAME, names):
            shutil.copyfile(t / "ot" / g, d / n)
    return "game libraries: taken from opentrack 2026.1.0"


LINK = "[Environment]::GetFolderPath('Desktop')+'\\Head tracking.lnk'"
quoted = lambda p: "'" + str(p).replace("'", "''") + "'"           # a user's folder may have an apostrophe in it


def shortcut(home):
    powershell(f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut({LINK});"
               f"$s.TargetPath={quoted(home / '.venv/Scripts/pythonw.exe')};$s.Arguments='-m headtrack';"
               f"$s.WorkingDirectory={quoted(home / 'app')};$s.IconLocation='%SystemRoot%\\System32\\imageres.dll,209';$s.Save()")
    return "Desktop shortcut: Head tracking"


def status(home):
    need = ["app/headtrack/__main__.py", ".venv/Scripts/pythonw.exe", *[f"models/{m}" for m in MODELS],
            "models/face_landmarks_detector.tflite", *[f"game/{pathlib.PurePosixPath(g).name}" for g in GAME]]
    for p in need + ["profile.npz", "config.json"]:
        print("  here   " if (home / p).exists() else "  MISSING" if p in need else "  not yet", p)
    log = home / "headtrack.log"
    print("\n".join(log.read_text("utf-8", "replace").splitlines()[-8:]) if log.exists() else "  never run")
    return all((home / p).exists() for p in need)


def uninstall(home):
    import winreg
    for k in (r"Software\Freetrack\FreetrackClient", r"Software\NaturalPoint\NATURALPOINT\NPClient Location"):
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, k, 0, winreg.KEY_READ | winreg.KEY_WRITE) as h:
                values = {winreg.EnumValue(h, i)[0]: winreg.EnumValue(h, i)[1] for i in range(winreg.QueryInfoKey(h)[1])}
                if pathlib.Path(values.get("Path", "-")) != home / "game":
                    print("another tracker has taken over, left alone:", k)
                elif "PathBefore" in values:
                    winreg.SetValueEx(h, "Path", 0, winreg.REG_SZ, values["PathBefore"])
                    winreg.DeleteValue(h, "PathBefore")
                    print("games are pointed back to", values["PathBefore"])
                else:
                    winreg.DeleteValue(h, "Path")
                    print("games no longer look here:", k)
        except FileNotFoundError:
            pass
    ours = quoted(home / ".venv/Scripts/pythonw.exe")               # another copy's shortcut is left
    powershell(f"$l={LINK}; if((Test-Path $l) -and (New-Object -ComObject WScript.Shell).CreateShortcut($l).TargetPath -eq {ours})"
               "{Remove-Item $l; 'shortcut removed'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="?", default="install", choices=["install", "update", "status", "uninstall"])
    p.add_argument("--to", type=pathlib.Path, default=pathlib.Path.home() / "headtrack")
    a = p.parse_args()
    home = a.to.absolute()
    if a.what == "install":
        (home / "models").mkdir(parents=True, exist_ok=True)
        print(program(home))
        with concurrent.futures.ThreadPoolExecutor() as ex:        # downloads that don't depend on each other
            for f in [*(ex.submit(model, home, m) for m in MODELS), ex.submit(game, home)]:
                print(f.result(), flush=True)
        print(shortcut(home))
        sys.exit(0 if status(home) else "Something is missing: see above.")
    elif a.what == "update":
        print(program(home))
    elif a.what == "status":
        sys.exit(0 if status(home) else 1)
    else:
        uninstall(home)

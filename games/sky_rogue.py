"""Head tracking in Sky Rogue, which has none of its own.

  python sky_rogue.py             add it to the game (close the game first)
  python sky_rogue.py uninstall   take out everything this put there

It fetches BepInEx 5, a widely used mod loader for Unity games (checked by SHA-256), builds SkyRogue.cs with the C#
compiler that comes with Windows, and puts both in the game's folder. None of the game's own files are changed.
`--to FOLDER` if it isn't found by itself.
"""
import argparse
import hashlib
import io
import json
import pathlib
import re
import subprocess
import sys
import urllib.request
import zipfile

LOADER = ("https://github.com/BepInEx/BepInEx/releases/download/v5.4.23.6/BepInEx_win_x86_5.4.23.6.zip",
          "a4024dafaca5d3784097e34b3c2921415030c0b461e52f30053ed8914be9622d")
PLUGIN = "BepInEx/plugins/HeadTracking.dll"
LIST = "headtrack-files.json"                  # what this put in the game's folder
MADE = "BepInEx/LogOutput.log*", "BepInEx/config/BepInEx.cfg", "BepInEx/cache/*"       # the loader writes these as the game runs


def find():
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as k:
        steam = pathlib.Path(winreg.QueryValueEx(k, "SteamPath")[0])
    text = (steam / "steamapps" / "libraryfolders.vdf").read_text(encoding="utf-8", errors="replace")
    for lib in [steam, *(pathlib.Path(p.replace("\\\\", "\\")) for p in re.findall(r'"path"\s+"([^"]+)"', text))]:
        if (lib / "steamapps/common/Sky Rogue/skyrogue.exe").exists():
            return lib / "steamapps/common/Sky Rogue"
    raise SystemExit("Sky Rogue isn't in any of your Steam libraries. Give its folder with --to.")


def install(game):
    if (game / "BepInEx/core/BepInEx.dll").exists() and not (game / LIST).exists():
        ours = {}                              # someone's own BepInEx: use it, and leave it alone
    else:
        data = urllib.request.urlopen(LOADER[0], timeout=60).read()
        if hashlib.sha256(data).hexdigest() != LOADER[1]:
            raise SystemExit("BepInEx isn't the file it should be, so nothing was changed.")
        z = zipfile.ZipFile(io.BytesIO(data))
        ours = {n: z.read(n) for n in z.namelist() if not n.endswith(("/", ".xml"))}
        if taken := [n for n in ours if (game / n).exists()] if not (game / LIST).exists() else []:
            raise SystemExit("Another mod's files are there already, so nothing was changed: " + ", ".join(taken))
    (game / LIST).write_text(json.dumps([*ours, PLUGIN], indent=1))
    for n, b in ours.items():
        (game / n).parent.mkdir(parents=True, exist_ok=True)
        (game / n).write_bytes(b)
    build(game)
    print("Added to", game, "\nSet \"output\" to \"trackir\" in the head tracker's config.json, start it, then the game.")


def build(game):
    csc = next(pathlib.Path(r"C:\Windows\Microsoft.NET").glob("Framework*/v4.0.30319/csc.exe"))
    managed, core = game / "skyrogue_Data/Managed", game / "BepInEx/core"
    refs = [managed / n for n in ("mscorlib.dll", "System.dll", "System.Core.dll", "UnityEngine.dll", "UnityEngine.CoreModule.dll", "Assembly-CSharp.dll")]
    refs += [core / n for n in ("BepInEx.dll", "0Harmony.dll")]
    out = game / PLUGIN
    out.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([str(csc), "/nologo", "/noconfig", "/nostdlib+", "/target:library", "/optimize+", f"/out:{out}",
                        *(f"/r:{p}" for p in refs), str(pathlib.Path(__file__).with_name("SkyRogue.cs"))], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("The plugin didn't build:\n" + r.stdout)


def uninstall(game):
    if not (game / LIST).exists():
        raise SystemExit("It isn't in " + str(game))
    ours = json.loads((game / LIST).read_text())
    if [p for p in (game / "BepInEx/plugins").rglob("*.dll") if p != game / PLUGIN]:
        ours = [PLUGIN]                        # other mods need the loader now, so it stays
    elif len(ours) > 1:
        ours += [p.relative_to(game) for m in MADE for p in game.glob(m)]
    for n in [*ours, LIST]:
        (game / n).unlink(missing_ok=True)
    for n in ("plugins", "config", "patchers", "cache", "core", "."):      # only if nothing else is in them
        try:
            (game / "BepInEx" / n).rmdir()
        except OSError:
            pass
    print("Taken out of", game)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="?", default="install", choices=["install", "uninstall"])
    p.add_argument("--to", type=pathlib.Path)
    a = p.parse_args()
    if sys.platform != "win32":
        raise SystemExit("Run this with Windows' Python.")
    globals()[a.what](a.to or find())

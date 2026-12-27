"""Handing the pose to games.

Most flight and driving sims read either TrackIR or FreeTrack. Both arrive here through the same
small block of shared memory, using opentrack's client libraries (ISC licence) in `game/`.
Games with neither can be given mouse movement instead.
"""
import ctypes
import mmap
import socket
import struct
import subprocess

import numpy as np


class Games:
    """FreeTrack 2.0 and TrackIR. Layout: opentrack's freetrackclient/fttypes.h."""
    SIZE, GAME_ID, KEY, GAME_ID2 = 108, 92, 96, 104

    def __init__(self, folder, registry=True, size_name="FT_SharedMem"):
        self.m = mmap.mmap(-1, self.SIZE, tagname=size_name)
        self.n, self.game, self.name, self.helper = 1, 0, None, None
        self.keys = {}
        with open(folder / "facetracknoir supported games.csv", encoding="utf-8", errors="replace") as f:
            for line in f:
                p = line.strip().split(";")
                if len(p) == 8 and p[6].isdigit():
                    self.keys[int(p[6])] = (p[1], p[3], p[7])
        struct.pack_into("<Iii", self.m, 0, 1, 100, 250)
        struct.pack_into("<8si", self.m, self.KEY, b"\0" * 8, 0)
        if registry:
            import winreg
            where = str(folder).replace("\\", "/").rstrip("/") + "/"
            for k in (r"Software\Freetrack\FreetrackClient", r"Software\NaturalPoint\NATURALPOINT\NPClient Location"):
                with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, k, 0, winreg.KEY_READ | winreg.KEY_WRITE) as h:
                    try:                   # another tracker's? Keep it, for `install.py uninstall` to put back
                        old = winreg.QueryValueEx(h, "Path")[0]
                        if old and old != where:
                            winreg.SetValueEx(h, "PathBefore", 0, winreg.REG_SZ, old)
                    except FileNotFoundError:
                        pass
                    winreg.SetValueEx(h, "Path", 0, winreg.REG_SZ, where)
            self.helper = subprocess.Popen([str(folder / "TrackIR.exe")])       # some games look for this program

    def send(self, yaw, pitch, roll, x, y, z):
        """Degrees and cm: yaw right, pitch up, roll right, x right, y up, z back.
        Games expect yaw left, pitch down, roll left, x left, y up, z back: radians and mm."""
        r = np.radians
        pose = (-r(yaw), -r(pitch), -r(roll), -x * 10, y * 10, z * 10)
        struct.pack_into("<12f", self.m, 12, *pose, *pose)
        game, = struct.unpack_from("<i", self.m, self.GAME_ID)
        if game != self.game:              # a game has connected: some want a key before they'll listen
            self.name, version, code = self.keys.get(game, (f"game {game}", "", ""))
            key = bytes(8)
            if version != "V160" and len(code) == 22:
                b = bytes.fromhex(code)
                key = bytes([b[5], b[4], b[3], b[2], b[9], b[8], b[7], b[6]])
            struct.pack_into("<8si", self.m, self.KEY, key, game)
            self.game, self.n = game, 0
        self.n = (self.n + 1) & 0x1FFFFFFF
        struct.pack_into("<I", self.m, 0, self.n)

    def close(self):
        if self.helper:
            self.helper.kill()
        self.m.close()


class Opentrack:
    """To opentrack's 'UDP over network' input, for anyone who prefers its curves and outputs."""

    def __init__(self, port=4242):
        self.s, self.to = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), ("127.0.0.1", port)

    def send(self, yaw, pitch, roll, x, y, z):
        """opentrack's own directions: x left, y up, z back, yaw right, pitch up, roll left."""
        self.s.sendto(struct.pack("<6d", -x, y, z, yaw, pitch, -roll), self.to)

    def close(self):
        self.s.close()


class Mouse:
    """Turns the view by moving the mouse, for games where the mouse looks around."""

    def __init__(self, per_degree=12.0):
        self.k, self.last, self.rest = per_degree, None, np.zeros(2)

    def send(self, yaw, pitch, *_):
        now = np.array([yaw, -pitch]) * self.k
        if self.last is not None:
            d = now - self.last + self.rest
            whole = np.trunc(d)
            self.rest = d - whole
            if whole.any():
                ctypes.windll.user32.mouse_event(1, int(whole[0]), int(whole[1]), 0, 0)
        self.last = now

    def pause(self):
        self.last = None

    def close(self):
        pass


def curve(x, full_in, full_out, bend=1.7, dead=0.6):
    """Small head turn, big view turn: gentle near the middle so aiming ahead is steady, then steeper,
    so you can look over your shoulder while your eyes stay on the screen."""
    a = max(0.0, abs(x) - dead) / (full_in - dead)
    return float(np.sign(x) * full_out * (0.35 * a + 0.65 * a ** bend if a < 1 else a ** 0.5))

"""Does what we send come out of the libraries a game loads, the right way round? Run on Windows:
python output_windows.py <game folder>. Leaves the registry alone.

Which way round is not ours to choose. These are what opentrack sends (proto-ft and tracker-neuralnet, Dec 2026), and
what games with public code expect: FreeFalcon, FreeSpace 2 Open, Orbiter, KerbTrack and the Unity plugin."""
import ctypes, pathlib, socket, struct, sys
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from headtrack.output import Games, Opentrack, curve

folder = pathlib.Path(sys.argv[1])
g = Games(folder, registry=False)


class FT(ctypes.Structure):
    _fields_ = [("id", ctypes.c_uint32), ("w", ctypes.c_int32), ("h", ctypes.c_int32)] + [(n, ctypes.c_float) for n in
                ("yaw", "pitch", "roll", "x", "y", "z", "ryaw", "rpitch", "rroll", "rx", "ry", "rz", "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4")]


ft, d = ctypes.CDLL(str(folder / "freetrackclient64.dll")), FT()
HEAD = 30, 10, 5, 1, 2, 3                 # looking right and up, tilted right, shifted right, up and back
g.send(*HEAD)
ft.FTGetData(ctypes.byref(d)); g.send(*HEAD); ok = ft.FTGetData(ctypes.byref(d))
deg = 57.29578
got = [round(v, 2) for v in (d.yaw * deg, d.pitch * deg, d.roll * deg, d.x, d.y, d.z)]
print("FreeTrack: ok", ok, "id", d.id, got)
assert got == [-30, -10, -5, -10, 20, 30]

np_ = ctypes.CDLL(str(folder / "NPClient64.dll"))


class TIR(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("status", ctypes.c_int16), ("frame", ctypes.c_int16), ("cksum", ctypes.c_uint32)] + [(n, ctypes.c_float) for n in
                ("roll", "pitch", "yaw", "tx", "ty", "tz")] + [("rest", ctypes.c_float * 9)]


print("TrackIR setup:", np_.NP_RegisterWindowHandle(0), np_.NP_RegisterProgramProfileID(1001), np_.NP_RequestData(119), np_.NP_StartDataTransmission())
t = TIR()
for _ in range(4):
    g.send(*HEAD); r = np_.NP_GetData(ctypes.byref(t), 0)
got = [round(v * 180 / 16383, 1) for v in (t.yaw, t.pitch, t.roll)] + [round(v * 500 / 16383) for v in (t.tx, t.ty, t.tz)]
print("TrackIR: result", r, "frame", t.frame, got, "| game seen:", g.game, g.name)
assert got == [-30, -10, -5, -10, 20, 30]

with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
    s.bind(("127.0.0.1", 0)); s.settimeout(5)
    o = Opentrack(s.getsockname()[1]); o.send(*HEAD); o.close()
    got = struct.unpack("<6d", s.recv(99))
print("opentrack, over UDP (x, y, z, yaw, pitch, roll):", got)
assert got == (-1, 2, 3, 30, 10, -5)
print("curve, head to view:", [(x, round(curve(x, 35, 150))) for x in (0, 1, 5, 10, 20, 30, 35, 45)])
g.close()

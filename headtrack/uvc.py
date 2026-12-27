"""The camera driver's own controls, through DirectShow. To list them: python -m headtrack --cameras"""
import ctypes as C

import comtypes
import comtypes.automation
from comtypes import COMMETHOD, GUID, HRESULT, IUnknown, client

L, PL, IN, OUT = C.c_long, C.POINTER(C.c_long), ["in"], ["out"]
PIU = C.POINTER(C.POINTER(IUnknown))


def _control(iid):
    class Control(IUnknown):
        _iid_ = GUID(iid)
        _methods_ = [COMMETHOD([], HRESULT, "GetRange", (IN, L), *[(OUT, PL)] * 5),
                     COMMETHOD([], HRESULT, "Set", (IN, L), (IN, L), (IN, L)),
                     COMMETHOD([], HRESULT, "Get", (IN, L), (OUT, PL), (OUT, PL))]
    return Control


Cam = _control("{C6E13370-30AC-11d0-A18C-00A0C9118956}")            # IAMCameraControl
Amp = _control("{C6E13360-30AC-11d0-A18C-00A0C9118956}")            # IAMVideoProcAmp


class Bag(IUnknown):
    _iid_ = GUID("{55272A00-42CB-11CE-8135-00AA004BB851}")
    _methods_ = [COMMETHOD([], HRESULT, "Read", (IN, C.c_wchar_p), (["in", "out"], C.POINTER(comtypes.automation.VARIANT)), (IN, C.c_void_p))]


class Moniker(IUnknown):
    _iid_ = GUID("{0000000F-0000-0000-C000-000000000046}")
    _methods_ = [COMMETHOD([], HRESULT, n) for n in "abcde"] + [
        COMMETHOD([], HRESULT, n, (IN, C.c_void_p), (IN, C.c_void_p), (IN, C.POINTER(GUID)), (OUT, PIU)) for n in ("Bind", "Store")]


class Monikers(IUnknown):
    _iid_ = GUID("{00000102-0000-0000-C000-000000000046}")
    _methods_ = [COMMETHOD([], HRESULT, "Next", (IN, C.c_ulong), (OUT, C.POINTER(C.POINTER(Moniker))), (OUT, C.POINTER(C.c_ulong)))]


class Devices(IUnknown):
    _iid_ = GUID("{29840822-5B84-11D0-BD3B-00A0C911CE86}")
    _methods_ = [COMMETHOD([], HRESULT, "Make", (IN, C.POINTER(GUID)), (OUT, C.POINTER(C.POINTER(Monikers))), (IN, C.c_ulong))]


def cameras():
    """(name, driver) for every camera, without starting any."""
    make = client.CreateObject(GUID("{62BE5D10-60EB-11d0-BD3B-00A0C911CE86}"), interface=Devices)
    every = make.Make(GUID("{860BB310-5D01-11d0-BD3B-00A0C911CE86}"), 0)
    while every:                           # None if the computer has no camera at all
        try:
            m, n = every.Next(1)
        except (comtypes.COMError, ValueError):
            return
        if not n:
            return
        try:
            v = comtypes.automation.VARIANT()
            r = m.Store(None, None, Bag._iid_).QueryInterface(Bag).Read("FriendlyName", v, None)
            name = r.value if hasattr(r, "value") else r or v.value
            yield name, m.Bind(None, None, GUID("{56A86895-0AD4-11CE-B03A-0020AF0BA770}"))
        except comtypes.COMError:
            continue                       # a virtual camera whose program is gone, say


class Settings:
    """Changes a camera's settings and remembers how they were, for `restore`. Only this camera's: by name."""

    def __init__(self, name):
        comtypes.CoInitialize()
        self.name, self.was = name, {}

    def _each(self, kind):
        for name, f in cameras():
            if name == self.name:
                try:
                    yield f.QueryInterface(kind)
                except comtypes.COMError:
                    pass

    def set(self, kind, what, value):
        """value: a number, or max. True if the camera has that setting and took it."""
        done = False
        for c in self._each(kind):
            try:
                low, high, *_ = c.GetRange(what)
                self.was.setdefault((kind, what), c.Get(what))
                c.Set(what, high if value is max else value, 2)
                done = True
            except comtypes.COMError:
                pass
        return done

    def restore(self, kind=None, what=None):
        for (k, w), (value, mode) in list(self.was.items()):
            if kind in (None, k) and what in (None, w):
                for c in self._each(k):
                    try:
                        c.Set(w, value, mode)
                    except comtypes.COMError:
                        pass
                del self.was[k, w]


def show():
    names = {Cam: dict(enumerate("pan tilt roll zoom exposure iris focus scanmode privacy".split())) | {19: "AUTO EXPOSURE PRIORITY"},
             Amp: dict(enumerate("brightness contrast hue saturation sharpness gamma colour whitebalance backlight GAIN".split())) | {13: "powerline"}}
    comtypes.CoInitialize()
    for name, f in cameras():
        print("==", name)
        for kind, label in ((Cam, "camera"), (Amp, "picture")):
            try:
                c = f.QueryInterface(kind)
            except comtypes.COMError:
                print("  no", label, "settings")
                continue
            for i in range(24):
                try:
                    print(f"  {label} {i:2} {names[kind].get(i, '?'):24} min/max/step/default/modes {c.GetRange(i)}  now {c.Get(i)}")
                except comtypes.COMError:
                    pass

"""The webcam, with as little delay as Windows allows.

In ordinary room light many webcams quietly slow down, some to 10 frames a second, to brighten the
picture. Setting the shutter by hand keeps 30 but can turn the picture black, because the camera then
drops its amplification too. The way out is a standard webcam setting Windows doesn't show,
"auto-exposure priority": at 0 the camera keeps its frame rate and brightens as far as it can.
It is set here on the way in and put back on the way out. (Measured on one laptop: 10.0 fps at
brightness 80 before, 29.9 fps at 41 after.)
"""
import asyncio
import threading
import warnings
from math import log

import cv2
import numpy as np

from .motion import Clock

warnings.filterwarnings("ignore", category=DeprecationWarning)

PLAIN = ["NV12", "YUY2", "I420", "YV12", "RGB24", "RGB32"]         # uncompressed: no time lost, no smearing


def choose(formats, width=1280):
    """The best of [(kind, width, height, frames a second)]: as near 30 a second as it has without going under,
    then nearest `width` across, then uncompressed. Everything else here was measured at 1280 across and 30 a second."""
    def worth(f):
        kind, w, h, fps = f
        rate = -fps if fps < 29 else -30 - abs(fps - 30) / 100     # 30 is best, 60 will do, 15 is a last resort
        return (fps >= 29, -abs(fps - 30) if fps < 29 else 0, -round(abs(log(w / width)), 1), kind.upper() in PLAIN, kind.upper() == "NV12", rate, -h)
    good = [f for f in formats if f[1] >= 320 and f[2] >= 240 and f[3] > 0]
    if not good:
        raise RuntimeError("this camera offers no picture size that can be used")
    return max(good, key=worth)


def unpack(raw, stride, w, h, at=0, uv_at=None, uv_stride=None):
    """The brightness and colour planes of an NV12 picture whose rows may be padded."""
    uv_at, uv_stride = stride * h if uv_at is None else uv_at, uv_stride or stride
    y = np.lib.stride_tricks.as_strided(raw[at:], (h, w), (stride, 1)).copy()
    uv = np.lib.stride_tricks.as_strided(raw[uv_at:], (h // 2, w // 2, 2), (uv_stride, 2, 1)).copy()
    return y, uv


class Camera:
    """Holds only the newest frame: `wait()` gives (time taken, BGR, grey) and never a stale one."""

    def __init__(self, name=None):
        self.name, self.label, self.names, self.w, self.h = name, "", [], 0, 0
        self.new, self.frame, self.taken, self.error = threading.Condition(), None, 0.0, None
        self.steady, self.clock, self.lift, self.lifted = None, Clock(), None, False
        self.quit = threading.Event()
        self.ready = threading.Event()
        self.thread = threading.Thread(target=lambda: asyncio.run(self._run()), daemon=True)

    def __enter__(self):
        self.thread.start()
        self.ready.wait(15)
        if self.error or not self.ready.is_set():
            self.quit.set()
            raise RuntimeError(f"The camera didn't start: {self.error or 'no picture in 15 seconds'}. Is another program using it, is its "
                               "privacy cover closed, or are cameras switched off in Windows (Settings, Privacy & security, Camera)? "
                               f"Cameras found: {', '.join(self.names) or 'none'}")
        return self

    def __exit__(self, *_):
        self.quit.set()
        self.thread.join(5)

    def brighter(self, on=True):
        """Ask for more light on the face than the room as a whole would get (backlight compensation), or stop asking."""
        self.lift = on

    async def _run(self):
        from winrt.windows.media.capture import (MediaCapture, MediaCaptureInitializationSettings, MediaCaptureMemoryPreference,
                                                 MediaCaptureSharingMode, StreamingCaptureMode)
        from winrt.windows.media.capture.frames import MediaFrameReaderAcquisitionMode, MediaFrameSourceGroup, MediaFrameSourceKind

        from . import uvc
        mc = own = None
        try:
            groups = [g for g in await MediaFrameSourceGroup.find_all_async()
                      if any(i.source_kind == MediaFrameSourceKind.COLOR for i in g.source_infos)]
            groups.sort(key=lambda g: len(g.source_infos))         # plain cameras before ones paired with an infrared one
            self.names = list(dict.fromkeys(g.display_name for g in groups))
            if not groups:
                raise RuntimeError("no camera is connected")
            g = next((g for g in groups if self.name and self.name.lower() in g.display_name.lower()), groups[0])
            self.label = g.display_name
            mc = MediaCapture()
            st = MediaCaptureInitializationSettings()
            st.source_group, st.sharing_mode = g, MediaCaptureSharingMode.EXCLUSIVE_CONTROL
            st.memory_preference, st.streaming_capture_mode = MediaCaptureMemoryPreference.CPU, StreamingCaptureMode.VIDEO
            await mc.initialize_with_settings_async(st)
            src = next(s for s in mc.frame_sources.values() if s.info.source_kind == MediaFrameSourceKind.COLOR)
            fits = {}
            for f in src.supported_formats:
                if f.video_format and f.frame_rate.denominator:
                    fits.setdefault((f.subtype, f.video_format.width, f.video_format.height,
                                     round(f.frame_rate.numerator / f.frame_rate.denominator, 2)), f)
            best = choose(list(fits))
            kind, self.w, self.h, fps = best
            await src.set_format_async(fits[best])
            self.clock = Clock(1 / fps)
            try:
                src.controller.video_device_controller.exposure.try_set_auto(True)
            except OSError:
                pass                       # it has no exposure setting
            native = kind.upper() == "NV12"                        # else Windows converts it
            r = await (mc.create_frame_reader_async(src) if native else mc.create_frame_reader_with_subtype_async(src, "NV12"))
            r.acquisition_mode = MediaFrameReaderAcquisitionMode.REALTIME
            r.add_frame_arrived(self._arrived)
            await r.start_async()
            self.kind = f"{self.w}x{self.h} {kind} {fps:g} fps"
            own = uvc.Settings(self.label)
            self.steady = own.set(uvc.Cam, 19, 0)
            while not self.quit.is_set():
                if self.lift is not None:
                    want, self.lift = self.lift, None
                    self.lifted = own.set(uvc.Amp, 8, max) if want else bool(own.restore(uvc.Amp, 8))
                await asyncio.sleep(0.05)
            await r.stop_async()
        except Exception as e:
            self.error = str(e) or repr(e)
        finally:
            if own:
                own.restore()              # other programs expect the camera as it was
            if mc:
                mc.close()
            self.ready.set()

    def _arrived(self, reader, _):
        from winrt.windows.graphics.imaging import BitmapBufferAccessMode
        f = reader.try_acquire_latest_frame()
        if not f or not f.video_media_frame or not f.video_media_frame.software_bitmap:
            return
        lock = f.video_media_frame.software_bitmap.lock_buffer(BitmapBufferAccessMode.READ)
        a, b = lock.get_plane_description(0), lock.get_plane_description(1)
        ref = lock.create_reference()
        raw = np.frombuffer(memoryview(ref), np.uint8)
        got = unpack(raw, a.stride, self.w, self.h, a.start_index, b.start_index, b.stride)
        del raw
        ref.close()
        lock.close()
        with self.new:
            self.frame, self.taken = got, self.clock(f.system_relative_time.total_seconds())
            self.new.notify_all()
        if self.steady is not None:        # the first picture can beat the last of the setting up
            self.ready.set()

    def wait(self, timeout=1.0):
        with self.new:
            if self.frame is None and not self.new.wait_for(lambda: self.frame is not None, timeout):
                return None
            (y, uv), taken, self.frame = self.frame, self.taken, None
        return taken, cv2.cvtColorTwoPlane(y, uv, cv2.COLOR_YUV2BGR_NV12), y

"""Average colour of the main display: the light the monitor throws on the face.

macOS scales the picture down to 16x16 pixels before it reaches this process, so no
readable screen content is ever available here, and only the average is kept.
"""

from __future__ import annotations

import logging
import sys
import threading
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

_SIZE = 16
_FPS = 30
_BGRA = int.from_bytes(b"BGRA", "big")
_output_class = None


def linear_rgb(pixels: np.ndarray) -> np.ndarray:
    """Mean emitted light (R, G, B) in 0-1 of sRGB `pixels` with B, G, R channels."""
    encoded = pixels[..., 2::-1].reshape(-1, 3) / 255.0
    linear = np.where(
        encoded <= 0.04045, encoded / 12.92, ((np.maximum(encoded, 0) + 0.055) / 1.055) ** 2.4
    )
    return linear.mean(axis=0)


def has_permission() -> bool:
    if sys.platform != "darwin":
        return False
    import Quartz

    return bool(Quartz.CGPreflightScreenCaptureAccess())


def request_permission() -> bool:
    """Let macOS ask once; a new permission applies after a restart of the app."""
    if sys.platform != "darwin":
        return False
    import Quartz

    return bool(Quartz.CGRequestScreenCaptureAccess())


def _make_output(monitor: "ScreenLight") -> object:
    # An Objective-C class may be registered only once per process.
    global _output_class
    if _output_class is None:
        import objc
        from Foundation import NSObject

        protocols = [objc.protocolNamed(name) for name in ("SCStreamOutput", "SCStreamDelegate")]

        class BioHudScreenOutput(NSObject, protocols=protocols):
            def stream_didOutputSampleBuffer_ofType_(self, _stream, sample, _kind) -> None:
                self.monitor.receive(sample)

            def stream_didStopWithError_(self, _stream, error) -> None:
                self.monitor.on_stopped(error)

        _output_class = BioHudScreenOutput
    output = _output_class.alloc().init()
    output.monitor = monitor
    return output


class ScreenLight:
    """Start and stop from any one thread; `latest` may be read from another."""

    def __init__(self) -> None:
        self._stream: Optional[object] = None
        self._output: Optional[object] = None
        self._latest: Optional[np.ndarray] = None
        self._wanted = threading.Event()

    @property
    def running(self) -> bool:
        return self._wanted.is_set()

    def latest(self) -> Optional[np.ndarray]:
        """Linear RGB now on the display; None until the first picture."""
        return self._latest

    def start(self) -> bool:
        if self.running:
            return True
        if not has_permission():
            return False
        import ScreenCaptureKit

        self._wanted.set()
        ScreenCaptureKit.SCShareableContent.getShareableContentWithCompletionHandler_(
            self._on_content
        )
        return True

    def stop(self) -> None:
        self._wanted.clear()
        stream, self._stream = self._stream, None
        self._latest = None
        if stream is not None:
            stream.stopCaptureWithCompletionHandler_(lambda _error: None)

    def _on_content(self, content: object, error: object) -> None:
        try:
            if error is not None or not content.displays():
                raise RuntimeError(str(error))
            if self._wanted.is_set():
                self._open(content.displays())
        except Exception:
            # An exception must not unwind into the Objective-C caller.
            log.exception("Screen light is unavailable")
            self._wanted.clear()

    def _open(self, displays: list) -> None:
        import CoreMedia
        import Quartz
        import ScreenCaptureKit as Kit

        main = Quartz.CGMainDisplayID()
        display = next((d for d in displays if d.displayID() == main), displays[0])
        content_filter = Kit.SCContentFilter.alloc().initWithDisplay_excludingWindows_(display, [])
        settings = Kit.SCStreamConfiguration.alloc().init()
        settings.setWidth_(_SIZE)
        settings.setHeight_(_SIZE)
        settings.setScalesToFit_(True)
        settings.setPreservesAspectRatio_(False)
        settings.setShowsCursor_(False)
        settings.setPixelFormat_(_BGRA)
        settings.setColorSpaceName_(Quartz.kCGColorSpaceSRGB)
        settings.setMinimumFrameInterval_(CoreMedia.CMTimeMake(1, _FPS))
        self._output = _make_output(self)
        stream = Kit.SCStream.alloc().initWithFilter_configuration_delegate_(
            content_filter, settings, self._output
        )
        added, error = stream.addStreamOutput_type_sampleHandlerQueue_error_(
            self._output, Kit.SCStreamOutputTypeScreen, None, None
        )
        if not added:
            raise RuntimeError(str(error))
        self._stream = stream
        stream.startCaptureWithCompletionHandler_(self._on_started)

    def _on_started(self, error: object) -> None:
        if error is not None:
            log.warning("Screen light could not start: %s", error)
            self._stream = None
            self._wanted.clear()
        elif not self._wanted.is_set():
            self.stop()

    def on_stopped(self, error: object) -> None:
        """The system ended the stream, e.g. because the display went to sleep."""
        log.info("Screen light stopped: %s", error)
        self._stream = None
        self._latest = None
        self._wanted.clear()

    def receive(self, sample: object) -> None:
        import CoreMedia
        import Quartz

        try:
            buffer = CoreMedia.CMSampleBufferGetImageBuffer(sample)
            # Frames without new content carry no picture; the last colour still holds.
            if buffer is None or not self._wanted.is_set():
                return
            Quartz.CVPixelBufferLockBaseAddress(buffer, Quartz.kCVPixelBufferLock_ReadOnly)
            try:
                stride = Quartz.CVPixelBufferGetBytesPerRow(buffer)
                height = Quartz.CVPixelBufferGetHeight(buffer)
                width = Quartz.CVPixelBufferGetWidth(buffer)
                address = Quartz.CVPixelBufferGetBaseAddress(buffer)
                raw = np.frombuffer(address.as_buffer(stride * height), np.uint8)
                pixels = raw.reshape(height, stride)[:, : width * 4].reshape(height, width, 4)
                self._latest = linear_rgb(pixels.astype(np.float64))
            finally:
                Quartz.CVPixelBufferUnlockBaseAddress(buffer, Quartz.kCVPixelBufferLock_ReadOnly)
        except Exception:
            log.exception("Screen light frame failed")
            self._wanted.clear()

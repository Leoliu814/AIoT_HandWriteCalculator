"""Minimal V4L2 MJPEG capture for the stock 32-bit ARM Linux on UnitV2.

Only a pre-opened camera descriptor is accepted. Driver buffers are requeued as
soon as their compressed payload has been copied, before doing any image work.
See https://docs.kernel.org/userspace-api/media/v4l/mmap.html
"""

import errno
import fcntl
import mmap
import os
import select
import struct
import sys
import time

CAPTURE = 1
MMAP = 1
MJPG = int.from_bytes(b"MJPG", "little")


def _request(fd, nr, data, write_only=False):
    # _IOWR('V', nr, data) or _IOW for stream control on the Linux ARM EABI.
    code = (0x40000000 if write_only else 0xC0000000) | len(data) << 16 | 0x5600 | nr
    fcntl.ioctl(fd, code, data, True)
    return data


def _words(length, *values):
    buf = bytearray(length)
    struct.pack_into("<%dI" % len(values), buf, 0, *values)
    return buf


def _buffer(index=0):
    # v4l2_buffer, 32-bit with the native 32-bit timeval.
    b = _words(68, index, CAPTURE)
    struct.pack_into("<I", b, 48, MMAP)
    return b


class NativeCamera:
    """One owner, one reader. No privileged operations after opening the fd."""

    def __init__(self, fd):
        self.fd = fd
        self.slots = []
        self.streaming = False
        try:
            if sys.byteorder != "little" or struct.calcsize("P") != 4:
                raise RuntimeError("unsupported_camera_abi")
            fmt = _request(fd, 5, _words(204, CAPTURE, 1280, 720, MJPG, 0))
            width, height, fourcc = struct.unpack_from("<III", fmt, 4)
            if (width, height, fourcc) != (1280, 720, MJPG):
                raise RuntimeError("unsupported_camera_format")
            _request(fd, 22, _words(204, CAPTURE, 0, 0, 1, 30))
            request = _request(fd, 8, _words(20, 3, CAPTURE, MMAP))
            count = struct.unpack_from("<I", request)[0]
            if count < 2 or count > 8:
                raise RuntimeError("camera_buffers")
            for i in range(count):
                buf = _request(fd, 9, _buffer(i))
                offset, length = struct.unpack_from("<II", buf, 52)
                slot = mmap.mmap(
                    fd,
                    length,
                    flags=mmap.MAP_SHARED,
                    prot=mmap.PROT_READ | mmap.PROT_WRITE,
                    offset=offset,
                )
                self.slots.append(slot)
                _request(fd, 15, _buffer(i))
            _request(fd, 18, _words(4, CAPTURE), write_only=True)
            self.streaming = True
        except Exception:
            self.close()
            raise

    def read(self, timeout=0.35):
        if not select.select([self.fd], [], [], timeout)[0]:
            return None
        try:
            buf = _request(self.fd, 17, _buffer())
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EINTR, errno.EIO):
                return None
            raise
        idx, _, used, flags, _, secs, micros = struct.unpack_from("<7I", buf)
        seq = struct.unpack_from("<I", buf, 44)[0]
        try:
            if flags & 0x40 or used < 12 or used > len(self.slots[idx]):
                return None
            data = self.slots[idx][:used]
            if data[:2] != b"\xff\xd8":
                return None
            # V4L2 timestamps can use another clock on older kernels.
            now = time.monotonic()
            stamp = secs + micros / 1e6
            if not flags & 0x2000 or not 0 <= now - stamp < 2.0:
                stamp = now
            return (seq, stamp, data)
        finally:
            _request(self.fd, 15, _buffer(idx))

    def close(self):
        if self.streaming:
            try:
                _request(self.fd, 19, _words(4, CAPTURE), write_only=True)
            except OSError:
                pass
            self.streaming = False
        for slot in self.slots:
            slot.close()
        self.slots.clear()
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

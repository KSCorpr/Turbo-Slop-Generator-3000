"""Create model-sized fixtures with real headers and a sparse zero payload."""
from __future__ import annotations

import os
from typing import BinaryIO


def sparse_truncate(stream: BinaryIO, size: int) -> None:
    if os.name == "nt" and size >= 1024 * 1024:
        # Windows needs the sparse flag before the file is extended. Without
        # it the placement suite can physically allocate hundreds of GiB.
        import ctypes
        import msvcrt
        from ctypes import wintypes

        fsctl_set_sparse = 0x000900C4
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
        returned = wintypes.DWORD()
        # A filesystem without sparse support keeps normal truncate semantics.
        ctypes.windll.kernel32.DeviceIoControl(
            handle, fsctl_set_sparse, None, 0, None, 0, ctypes.byref(returned), None
        )
    stream.truncate(size)

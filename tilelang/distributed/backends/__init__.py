# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Backend-private distributed runtime implementations."""

from .ipc import IpcAllocator

__all__ = ["IpcAllocator"]

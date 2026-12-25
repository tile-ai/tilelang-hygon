# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""CPU-only dispatch regressions for fresh and disk-cached TVM FFI adapters."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from tilelang.distributed import host, metadata
from tilelang.jit.adapter import tvm_ffi
from tilelang.jit.adapter.base import CachedTextSource


class _Module:
    def __init__(self, helper=None, imports=()):
        self.imports = imports
        self.get_function = Mock(return_value=helper)
        self.run = Mock()
        self.jit = Mock(return_value=self)

    def __call__(self, *args):
        return self.run(*args)


class _Adapter(tvm_ffi.TVMFFIKernelAdapter):
    @property
    def prim_func(self):
        return SimpleNamespace(params=[], buffer_map={})


def _adapter(monkeypatch, module, target, *, cached, source=""):
    monkeypatch.setattr(tvm_ffi, "Target", lambda value: value)
    monkeypatch.setattr(tvm_ffi, "determine_target", lambda value, **kwargs: value)
    monkeypatch.setattr(tvm_ffi.runtime, "load_module", Mock(return_value=module))
    monkeypatch.setattr(tvm_ffi.runtime, "Executable", lambda rt_mod: module)
    monkeypatch.setattr(tvm_ffi, "COMPILE_ARGS", {})
    kwargs = dict(params=[], result_idx=[], target=target, func_or_mod=object())
    if cached:
        return _Adapter.from_database(
            **kwargs, kernel_lib_path="kernel.so", device_kernel_source=CachedTextSource(text=source), host_kernel_source=CachedTextSource()
        )
    return _Adapter(**kwargs, rt_mod=module, device_kernel_source=source)


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("kind", ["hcu", "cuda"])
def test_plain_launch_does_not_probe_distributed_metadata(monkeypatch, cached, kind):
    module = _Module()
    target = SimpleNamespace(kind=SimpleNamespace(name=kind), attrs={} if kind == "hcu" else {"dist_backend": "ipc"})
    for name in ("validate_artifact_source", "requirements_for_target", "load_library_requirements"):
        monkeypatch.setattr(metadata, name, Mock(side_effect=AssertionError(name)))
    adapter = _adapter(monkeypatch, module, target, cached=cached)
    assert adapter.initialize_distributed_metadata(None) is False
    assert adapter.distributed_requirements is None
    assert adapter._make_launch_getter() == adapter._get_executable
    for _ in range(3):
        adapter()
    module.get_function.assert_not_called()
    assert module.run.call_count == 3


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("mode", ["plain", "marked", "legacy"])
def test_distributed_selection_is_once_per_adapter(monkeypatch, cached, mode):
    target = SimpleNamespace(kind=SimpleNamespace(name="hcu"), attrs={"dist_backend": "ipc"})
    requirements = {"init_spec": {"initialize": {"name": "__tilelang_init_distributed_metadata"}}}
    monkeypatch.setattr(metadata, "requirements_for_target", lambda target: requirements)
    monkeypatch.setattr(metadata, "load_library_requirements", lambda path, target: requirements)
    validate = Mock(return_value=mode == "marked")
    monkeypatch.setattr(metadata, "validate_artifact_source", validate)
    device = _Module(helper=None if mode == "plain" else object())
    module = _Module(imports=[device])
    adapter = _adapter(monkeypatch, module, target, cached=cached)
    allocator = SimpleNamespace(device=0)
    if mode == "plain":
        assert adapter.initialize_distributed_metadata(allocator) is False
    else:
        with pytest.raises(RuntimeError, match="initialized before launch"):
            adapter()
        initializer = adapter._distributed_initializer
        bridge = Mock(side_effect=lambda *args: nullcontext())
        monkeypatch.setattr(host, "tvm_hcu_stream", bridge)
        registration = host.get_distributed_backend_registration("ipc")
        allocator.backend_registration = registration
        allocator.backend_id = registration.backend_id
        allocator.backend_name = "ipc"
        allocator.group = object()
        allocator.generation = 1
        allocator._require_open = Mock()
        binding = host._DistributedMetadataBinding(device, allocator, allocator.group, 0, "ipc", 1, None, registration)
        monkeypatch.setitem(host._module_bindings, (device, 0), binding)
        assert adapter.initialize_distributed_metadata(allocator, stream=1) is False
        assert adapter.initialize_distributed_metadata(allocator, stream=1) is False
        assert adapter.backend_id == registration.backend_id
        monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
        bridge.reset_mock()
        streams = iter((2, 3, 2))
        monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=next(streams)))
        monkeypatch.setattr(host, "get_distributed_backend_registration", Mock(side_effect=AssertionError("registry lookup on launch")))
        assert initializer.binding is binding
    for _ in range(3):
        adapter()
    if mode != "plain":
        assert bridge.call_args_list == [call(0, 2), call(0, 3), call(0, 2)]
        allocator.generation += 1
        with pytest.raises(RuntimeError, match="generation changed"):
            adapter()
        allocator._require_open.side_effect = RuntimeError("closed")
        with pytest.raises(RuntimeError, match="closed"):
            adapter()
    validate.assert_called_once()
    module.get_function.assert_called_once()
    device.get_function.assert_called_once()
    assert module.run.call_count == 3


def test_bad_distributed_abi_is_rejected_before_load(monkeypatch):
    target = SimpleNamespace(kind=SimpleNamespace(name="hcu"), attrs={"dist_backend": "ipc"})
    with pytest.raises(metadata.DistributedABIError, match="missing its versioned"):
        _adapter(monkeypatch, _Module(), target, cached=True, source="// tilelang_distributed_metadata: 1")
    tvm_ffi.runtime.load_module.assert_not_called()

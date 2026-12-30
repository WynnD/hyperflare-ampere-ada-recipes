# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank- and process-independent FlashInfer FA2 wrapper slots and shared-workspace checks.

Dynamo specializes ``attention._wrapper_id`` into a static guard and bakes it into the
traced graph as the ``wrapper_id`` argument of ``ampere_ada::flashinfer_fa2_run``. Ignition
compiles each forward once and loads the saved artifact on every tensor-parallel rank and
on later launches, so a slot derived from ``id(wrapper)`` fails the guard off the rank that
compiled it (``BindingMismatch``) and on every restore. These tests bind CPU wrapper stubs
in two workspaces, which stands in for two ranks (or two launches), and compile, save and
reload a forward through the real custom op.
"""

from __future__ import annotations


import pytest

# torch, FlashInfer and the FA2 component load inside the autouse fixture, not at
# collection, so ``tests/test_cli_and_registry.py`` still proves the offline imports
# never load torch when the whole suite runs in one process.
torch = None
fa2 = None
FlashInferFA2PagedAttention = None
FlashInferFA2RaggedAttention = None
FlashInferFA2Workspace = None
_Layer = None

HEAD_DIM = 128
PAGE_TOKENS = 64


class _FlashInferPagedWrapperStub:
    """CPU stand-in for flashinfer's BatchPrefillWithPagedKVCacheWrapper (plan info all zero)."""

    workspace_needs: tuple[int, int] | None = None

    def __init__(self, float_workspace_buffer, kv_layout, **kwargs):
        self._int_workspace_buffer = None
        self._float_workspace_buffer = float_workspace_buffer
        self._pin_memory_int_workspace_buffer = None
        self._plan_info = (0,) * 15
        self.plan_calls = 0

    def reset_workspace_buffer(self, float_workspace_buffer, int_workspace_buffer):
        self._float_workspace_buffer = float_workspace_buffer
        self._int_workspace_buffer = int_workspace_buffer
        self._pin_memory_int_workspace_buffer = int_workspace_buffer.clone()

    def plan(self, *args, **kwargs):
        self.plan_calls += 1
        return None

    def run(self, *args, **kwargs):
        return None

    def workspace_size(self, qo_indptr, kv_indptr, kv_indices, kv_last_len, **geometry):
        if self.workspace_needs is None:
            return (0, 0)
        return self.workspace_needs


class _FlashInferRaggedWrapperStub(_FlashInferPagedWrapperStub):
    def workspace_size(self, *args, **kwargs):
        raise NotImplementedError


class _RegistryStub:
    """CPU stand-in for the FlashInfer wrapper behind a registry slot."""

    def __init__(self, tag: float):
        self.tag = tag
        self.calls = []

    def run(self, q, *args, **kwargs):
        self.calls.append(kwargs)
        out = kwargs["out"] if "out" in kwargs else args[-1]
        out.copy_(q[..., : out.shape[-1]] + self.tag)


@pytest.fixture(autouse=True)
def cpu_flashinfer(monkeypatch):
    """Load the FA2 component and let the real wrapper constructors run without a GPU."""
    global torch, fa2, FlashInferFA2PagedAttention, FlashInferFA2RaggedAttention, FlashInferFA2Workspace
    import torch as _torch
    import flashinfer.prefill

    from hyperflare_ampere_ada_recipes.components import flashinfer_attention as _fa2
    from hyperflare_ampere_ada_recipes.components.flashinfer_attention import (
        FlashInferFA2PagedAttention as _Paged,
        FlashInferFA2RaggedAttention as _Ragged,
        FlashInferFA2Workspace as _Workspace,
    )

    torch, fa2 = _torch, _fa2
    FlashInferFA2PagedAttention, FlashInferFA2RaggedAttention, FlashInferFA2Workspace = (
        _Paged, _Ragged, _Workspace,
    )
    monkeypatch.setattr(
        flashinfer.prefill, "BatchPrefillWithPagedKVCacheWrapper", _FlashInferPagedWrapperStub
    )
    monkeypatch.setattr(
        flashinfer.prefill, "BatchPrefillWithRaggedKVCacheWrapper", _FlashInferRaggedWrapperStub
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    # Built here so torch is absent at collection; the class itself is module-level for
    # ``save_compiled_function``, which refuses classes defined in a local scope.
    globals()["_Layer"] = type(
        "_Layer", (torch.nn.Module,), {"__module__": __name__, "__init__": _layer_init}
    )
    yield


@pytest.fixture
def fresh_process(monkeypatch):
    """Simulate a fresh rank process by resetting the wrapper registries."""

    def _reset():
        monkeypatch.setattr(fa2, "_FLASHINFER_PAGED_WRAPPERS", {})
        monkeypatch.setattr(fa2, "_FLASHINFER_RAGGED_WRAPPERS", {})
        monkeypatch.setattr(fa2, "_FLASHINFER_PAGED_OWNERS", {})
        monkeypatch.setattr(fa2, "_FLASHINFER_RAGGED_OWNERS", {})

    return _reset


def _cache():
    return torch.zeros((16, PAGE_TOKENS, 1, HEAD_DIM), dtype=torch.bfloat16)


def _paged(workspace, **overrides):
    settings = dict(
        num_qo_heads=16,
        num_kv_heads=1,
        head_dim_qk=HEAD_DIM,
        head_dim_vo=HEAD_DIM,
        page_size=PAGE_TOKENS,
        max_tokens=4,
        batch_size=1,
        max_pages=16,
        workspace=workspace,
        k_cache_sample=_cache(),
        v_cache_sample=_cache(),
    )
    settings.update(overrides)
    return FlashInferFA2PagedAttention(**settings)


def _ragged(workspace, **overrides):
    settings = dict(
        num_qo_heads=16,
        num_kv_heads=1,
        head_dim=HEAD_DIM,
        max_tokens=4,
        workspace=workspace,
    )
    settings.update(overrides)
    return FlashInferFA2RaggedAttention(**settings)


class _SlotCaller:
    """Traced caller of the real FA2 op: the FA2 wrapper's slot and workspace buffers."""

    def __init__(self, slot: int, wrapper):
        self._wrapper_id = slot
        self._int_buf = wrapper._int_buf
        self._float_buf = wrapper._float_buf
        self.qo_indptr_buf = wrapper.qo_indptr_buf
        self.paged_kv_indptr_buf = wrapper.paged_kv_indptr_buf
        self.paged_kv_indices_buf = wrapper.paged_kv_indices_buf
        self.paged_kv_last_page_len_buf = wrapper.paged_kv_last_page_len_buf

    def __call__(self, q, k_cache, v_cache, output):
        fa2._op_flashinfer_fa2_run(
            self._wrapper_id, q, k_cache, v_cache, output,
            self._int_buf, self._float_buf, self.qo_indptr_buf,
            self.paged_kv_indptr_buf, self.paged_kv_indices_buf, self.paged_kv_last_page_len_buf,
        )
        return output


def _layer_init(self, caller):
    torch.nn.Module.__init__(self)
    self.attention = caller


def _execute(layer, q, k, v, output):
    return layer.attention(q, k, v, output)


def _inputs():
    q = torch.zeros((4, 16, HEAD_DIM), dtype=torch.bfloat16)
    k = torch.zeros((16, PAGE_TOKENS, 1, HEAD_DIM), dtype=torch.bfloat16)
    return q, k, k, torch.empty_like(q)


def _compile(layer, inputs):
    return torch.compile(_execute, backend="aot_eager", fullgraph=True, dynamic=False).aot_compile(
        ((layer, *inputs), {})
    )


def test_wrapper_slots_derive_from_kind_and_configuration(fresh_process):
    fresh_process()
    workspace = FlashInferFA2Workspace(torch.device("cpu"))
    first = [_paged(workspace), _ragged(workspace), _paged(workspace, max_tokens=8), _ragged(workspace)]
    slots = [wrapper._wrapper_id for wrapper in first]
    assert len(set(slots)) == 4
    assert all(slot > 0 for slot in slots)
    for wrapper in first:
        assert wrapper._wrapper_id != id(wrapper.wrapper)
    assert fa2._FLASHINFER_PAGED_WRAPPERS[slots[0]] is first[0].wrapper
    assert fa2._FLASHINFER_RAGGED_WRAPPERS[slots[1]] is first[1].wrapper
    # Two wrappers of one kind and configuration are distinct occurrences.
    extra = _paged(workspace)
    assert extra._wrapper_id not in slots
    del first, extra, workspace, wrapper
    # A later rank or launch builds the same configurations and binds the same slots to its
    # own wrappers, whether or not other configurations were built in between.
    other = FlashInferFA2Workspace(torch.device("cpu"))
    _paged(other, max_pages=32)
    second = [_paged(other), _ragged(other), _paged(other, max_tokens=8), _ragged(other)]
    assert [wrapper._wrapper_id for wrapper in second] == slots
    assert fa2._FLASHINFER_PAGED_WRAPPERS[slots[0]] is second[0].wrapper


@pytest.mark.parametrize("build", (_paged, _ragged))
def test_two_live_attentions_do_not_bind_one_slot(fresh_process, build):
    fresh_process()
    first_workspace = FlashInferFA2Workspace(torch.device("cpu"))
    first = build(first_workspace)
    del first_workspace
    # The attention object, not its workspace, owns the registration.
    second_workspace = FlashInferFA2Workspace(torch.device("cpu"))
    with pytest.raises(RuntimeError, match="two live FA2 attention objects"):
        build(second_workspace)
    registry = (
        fa2._FLASHINFER_PAGED_WRAPPERS if build is _paged else fa2._FLASHINFER_RAGGED_WRAPPERS
    )
    assert registry[first._wrapper_id] is first.wrapper
    # A refused registration does not consume the occurrence: the retry gets the same slot.
    slot = first._wrapper_id
    del first
    second = build(second_workspace)
    assert second._wrapper_id == slot
    assert registry[second._wrapper_id] is second.wrapper


@pytest.mark.parametrize("build", (_paged, _ragged))
def test_slot_uses_the_resolved_configuration(fresh_process, build):
    fresh_process()
    workspace = FlashInferFA2Workspace(torch.device("cpu"))
    default = build(workspace)
    slot, scale = default._wrapper_id, default.sm_scale
    split = default.disable_split_kv
    del default, workspace
    # Stating the resolved defaults explicitly is the same configuration.
    other = FlashInferFA2Workspace(torch.device("cpu"))
    again = build(other, sm_scale=scale, disable_split_kv=split)
    assert again._wrapper_id == slot


def test_workspace_collection_keeps_a_live_attention_bound(fresh_process, tmp_path):
    fresh_process()
    workspace = FlashInferFA2Workspace(torch.device("cpu"))
    owner = _paged(workspace)
    del workspace
    fa2._FLASHINFER_PAGED_WRAPPERS[owner._wrapper_id] = _RegistryStub(1.0)

    def execute(layer, q, k, v, output):
        return layer.attention(
            q, k, v,
            torch.zeros((1, 16), dtype=torch.int32),
            torch.zeros((1,), dtype=torch.int32),
            torch.tensor([0, 4], dtype=torch.int32),
            output, already_planned=True,
        )

    layer = _Layer(owner)
    inputs = _inputs()
    artifact = torch.compile(
        execute, backend="aot_eager", fullgraph=True, dynamic=False
    ).aot_compile(((layer, *inputs), {}))
    with pytest.raises(RuntimeError, match="two live FA2 attention objects"):
        _paged(FlashInferFA2Workspace(torch.device("cpu")))
    output = artifact(layer, *inputs)
    assert (output == 1).all()


def test_registry_entry_is_released_with_its_wrapper_unless_replaced(fresh_process):
    fresh_process()
    wrapper = _paged(FlashInferFA2Workspace(torch.device("cpu")))
    slot = wrapper._wrapper_id
    assert fa2._FLASHINFER_PAGED_WRAPPERS[slot] is wrapper.wrapper
    del wrapper
    assert slot not in fa2._FLASHINFER_PAGED_WRAPPERS
    first_workspace = FlashInferFA2Workspace(torch.device("cpu"))
    first = _paged(first_workspace)
    del first, first_workspace
    second = _paged(FlashInferFA2Workspace(torch.device("cpu")))
    assert second._wrapper_id == slot
    assert fa2._FLASHINFER_PAGED_WRAPPERS[slot] is second.wrapper


def test_slot_bound_forward_compiled_and_restored_with_fresh_registry(fresh_process, tmp_path):
    fresh_process()
    owner = _paged(FlashInferFA2Workspace(torch.device("cpu")))
    slot = owner._wrapper_id
    fa2._FLASHINFER_PAGED_WRAPPERS[slot] = _RegistryStub(1.0)
    inputs = _inputs()
    layer = _Layer(_SlotCaller(slot, owner))
    artifact = _compile(layer, inputs)
    output = torch.empty_like(inputs[0])
    artifact(layer, *inputs[:-1], output)
    assert (output == 1).all()
    path = str(tmp_path / "forward.bin")
    artifact.save_compiled_function(path)
    with open(path, "rb") as file:
        restored = torch.compiler.load_compiled_function(file)

    # A simulated fresh process: its own workspace and wrapper in the same slot, its own registry entry.
    fresh_process()
    other = _paged(FlashInferFA2Workspace(torch.device("cpu")))
    assert other._wrapper_id == slot
    fa2._FLASHINFER_PAGED_WRAPPERS[slot] = _RegistryStub(2.0)
    layer = _Layer(_SlotCaller(other._wrapper_id, other))
    assert restored.guard_check(layer, *inputs)
    output = torch.empty_like(inputs[0])
    restored(layer, *inputs[:-1], output)
    # The baked slot resolved through this process's registry, not the compiling one's.
    assert (output == 2).all()


def test_address_keyed_wrapper_id_reproduces_the_binding_mismatch(fresh_process, tmp_path):
    fresh_process()
    owner = _paged(FlashInferFA2Workspace(torch.device("cpu")))
    # The pre-fix key: the wrapper's heap address.
    owner._wrapper_id = id(owner.wrapper)
    fa2._FLASHINFER_PAGED_WRAPPERS[owner._wrapper_id] = _RegistryStub(1.0)
    inputs = _inputs()
    layer = _Layer(_SlotCaller(owner._wrapper_id, owner))
    artifact = _compile(layer, inputs)
    path = str(tmp_path / "forward.bin")
    artifact.save_compiled_function(path)
    with open(path, "rb") as file:
        restored = torch.compiler.load_compiled_function(file)

    fresh_process()
    other = _paged(FlashInferFA2Workspace(torch.device("cpu")))
    other._wrapper_id = id(other.wrapper)
    assert other._wrapper_id != owner._wrapper_id
    layer = _Layer(_SlotCaller(other._wrapper_id, other))
    assert not restored.guard_check(layer, *inputs)
    reason = restored._artifacts.guard_manager.check_verbose(
        restored.prepare_f_locals(layer, *inputs)
    )
    parts = [part for part in reason.verbose_code_parts if "_wrapper_id" in part]
    assert len(parts) == 1
    assert parts[0].startswith(f"L['layer'].attention._wrapper_id == {owner._wrapper_id}")


def test_traced_graph_carries_the_wrapper_slot_as_a_constant(fresh_process):
    fresh_process()
    captured = []

    def record(gm, example_inputs):
        for node in gm.graph.nodes:
            if node.op == "call_function" and node.target == torch.ops.ampere_ada.flashinfer_fa2_run.default:
                captured.append(node.args[0])
        return gm.forward

    wrapper = _paged(FlashInferFA2Workspace(torch.device("cpu")))
    layer = _Layer(_SlotCaller(wrapper._wrapper_id, wrapper))
    q, k, v, output = _inputs()
    fa2._FLASHINFER_PAGED_WRAPPERS[wrapper._wrapper_id] = _RegistryStub(3.0)
    torch.compile(_execute, backend=record, fullgraph=True, dynamic=False)(
        layer, q, k, v, output
    )
    assert captured == [wrapper._wrapper_id]



def test_ops_route_through_the_registry_slot_of_their_kind(fresh_process):
    fresh_process()
    workspace = FlashInferFA2Workspace(torch.device("cpu"))
    paged = _paged(workspace)
    lse_owner = _paged(workspace)
    ragged = _ragged(workspace)
    paged_registry = _RegistryStub(1.0)
    lse_registry = _RegistryStub(2.0)
    ragged_registry = _RegistryStub(3.0)
    fa2._FLASHINFER_PAGED_WRAPPERS[paged._wrapper_id] = paged_registry
    fa2._FLASHINFER_PAGED_WRAPPERS[lse_owner._wrapper_id] = lse_registry
    fa2._FLASHINFER_RAGGED_WRAPPERS[ragged._wrapper_id] = ragged_registry

    q, k_cache, v_cache, output = _inputs()
    zeros = torch.zeros(1, dtype=torch.int32)
    page_table = torch.zeros((1, 16), dtype=torch.int32)
    paged(q, k_cache, v_cache, page_table, zeros, zeros, output, already_planned=True)
    assert [sorted(call) for call in paged_registry.calls] == [["out"]]
    assert paged_registry.calls[0]["out"] is output

    lse = torch.zeros((16, 4), dtype=torch.float32)
    lse_owner(q, k_cache, v_cache, page_table, zeros, zeros, output, lse=lse, already_planned=True)
    assert [sorted(call) for call in lse_registry.calls] == [["lse", "out", "return_lse"]]
    assert lse_registry.calls[0]["lse"] is lse
    assert lse_registry.calls[0]["return_lse"] is True

    key = torch.zeros((4, 1, HEAD_DIM), dtype=torch.bfloat16)
    ragged_output = torch.empty_like(q)
    ragged(q, key, key, torch.zeros(5, dtype=torch.int32), ragged_output, already_planned=True)
    assert [sorted(call) for call in ragged_registry.calls] == [["out"]]
    assert (output == 2).all()
    assert (ragged_output == 3).all()


def test_shared_workspace_rebinds_through_the_flashinfer_api():
    workspace = FlashInferFA2Workspace(torch.device("cpu"), float_bytes=4096, int_bytes=4096)
    wrapper = _paged(workspace)
    # The pinned host mirror follows the shared buffer instead of the wrapper's own allocation.
    assert wrapper.wrapper._int_workspace_buffer is workspace.int_buf
    assert wrapper.wrapper._float_workspace_buffer is workspace.float_buf
    assert wrapper.wrapper._pin_memory_int_workspace_buffer.shape == workspace.int_buf.shape
    assert wrapper._int_buf is workspace.int_buf
    assert wrapper._float_buf is workspace.float_buf


def test_wrappers_share_one_host_copy_of_the_int_workspace():
    workspace = FlashInferFA2Workspace(torch.device("cpu"), float_bytes=4096, int_bytes=4096)
    first = _paged(workspace)
    second = _paged(workspace, max_tokens=8)
    ragged = _ragged(workspace)
    mirror = workspace.pinned_int_mirror()
    assert first.wrapper._pin_memory_int_workspace_buffer is mirror
    assert second.wrapper._pin_memory_int_workspace_buffer is mirror
    assert ragged.wrapper._pin_memory_int_workspace_buffer is mirror
    assert mirror.shape == workspace.int_buf.shape



def test_ragged_shared_workspace_rebinds_through_the_flashinfer_api():
    workspace = FlashInferFA2Workspace(torch.device("cpu"), float_bytes=4096, int_bytes=4096)
    wrapper = _ragged(workspace)
    assert wrapper.wrapper._int_workspace_buffer is workspace.int_buf
    assert wrapper.wrapper._float_workspace_buffer is workspace.float_buf
    assert wrapper.wrapper._pin_memory_int_workspace_buffer.shape == workspace.int_buf.shape
    assert wrapper._int_buf is workspace.int_buf
    assert wrapper._float_buf is workspace.float_buf


def test_workspace_capacity_check_rejects_missing_workspace_size():
    class _MissingWrapper(_FlashInferPagedWrapperStub):
        workspace_size = None

    import flashinfer.prefill

    original = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper
    flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper = _MissingWrapper
    try:
        with pytest.raises(ValueError, match="workspace_size is unavailable"):
            _paged(FlashInferFA2Workspace(torch.device("cpu")))
    finally:
        flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper = original


def test_workspace_capacity_check_rejects_unsupported_workspace_size():
    class _UnsupportedWrapper(_FlashInferPagedWrapperStub):
        def workspace_size(self, *args, **kwargs):
            raise NotImplementedError

    import flashinfer.prefill

    original = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper
    flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper = _UnsupportedWrapper
    try:
        with pytest.raises(ValueError, match="workspace_size is unsupported"):
            _paged(FlashInferFA2Workspace(torch.device("cpu")))
    finally:
        flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper = original


@pytest.mark.parametrize("needs", [(16, (8 << 20) + 1), ((32 << 20) + 1, 8)])
def test_workspace_capacity_check_fails_closed_when_the_plan_needs_more(needs):
    class _NeedyWrapper(_FlashInferPagedWrapperStub):
        workspace_needs = needs
        last = None

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            type(self).last = self

    import flashinfer.prefill

    original = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper
    flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper = _NeedyWrapper
    try:
        with pytest.raises(ValueError, match="FlashInfer FA2 plan needs"):
            _paged(FlashInferFA2Workspace(torch.device("cpu")))
        assert _NeedyWrapper.last.plan_calls == 0
    finally:
        flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper = original


def test_workspace_capacity_check_passes_when_the_plan_fits():
    class _FittingWrapper(_FlashInferPagedWrapperStub):
        workspace_needs = (1024, 1024)

    import flashinfer.prefill

    original = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper
    flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper = _FittingWrapper
    try:
        wrapper = _paged(FlashInferFA2Workspace(torch.device("cpu")))
    finally:
        flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper = original
    assert wrapper.wrapper.plan_calls == 1


def test_real_attention_call_compiles_and_restores_by_slot(fresh_process, tmp_path):
    fresh_process()
    owner = _paged(FlashInferFA2Workspace(torch.device("cpu")))
    fa2._FLASHINFER_PAGED_WRAPPERS[owner._wrapper_id] = _RegistryStub(1.0)

    def execute(layer, q, k, v, output, lse):
        return layer.attention(
            q, k, v,
            torch.zeros((1, 16), dtype=torch.int32),
            torch.zeros((1,), dtype=torch.int32),
            torch.tensor([0, 4], dtype=torch.int32),
            output, lse=lse, already_planned=True,
        )

    inputs = (*_inputs(), torch.zeros((16, 4), dtype=torch.float32))
    artifact = torch.compile(
        execute, backend="aot_eager", fullgraph=True, dynamic=False
    ).aot_compile(((_Layer(owner), *inputs), {}))
    output, lse = artifact(_Layer(owner), *inputs)
    assert (output == 1).all()
    path = str(tmp_path / "attention.bin")
    artifact.save_compiled_function(path)
    with open(path, "rb") as file:
        restored = torch.compiler.load_compiled_function(file)
    # A later rank binds the same slot to its own wrapper through the real attention call.
    fresh_process()
    other = _paged(FlashInferFA2Workspace(torch.device("cpu")))
    assert other._wrapper_id == owner._wrapper_id
    fa2._FLASHINFER_PAGED_WRAPPERS[other._wrapper_id] = _RegistryStub(2.0)
    layer = _Layer(other)
    assert restored.guard_check(layer, *inputs)
    output, lse = restored(layer, *inputs)
    assert (output == 2).all()


def test_real_ragged_call_compiles_and_restores_by_slot(fresh_process, tmp_path):
    fresh_process()
    owner = _ragged(FlashInferFA2Workspace(torch.device("cpu")))
    fa2._FLASHINFER_RAGGED_WRAPPERS[owner._wrapper_id] = _RegistryStub(1.0)

    def execute(layer, q, k, v, output):
        return layer.attention(
            q, k, v, torch.tensor([0, 4], dtype=torch.int32), output, already_planned=True
        )

    inputs = _inputs()
    artifact = torch.compile(
        execute, backend="aot_eager", fullgraph=True, dynamic=False
    ).aot_compile(((_Layer(owner), *inputs), {}))
    assert (artifact(_Layer(owner), *inputs) == 1).all()
    path = str(tmp_path / "ragged.bin")
    artifact.save_compiled_function(path)
    with open(path, "rb") as file:
        restored = torch.compiler.load_compiled_function(file)
    fresh_process()
    other = _ragged(FlashInferFA2Workspace(torch.device("cpu")))
    assert other._wrapper_id == owner._wrapper_id
    fa2._FLASHINFER_RAGGED_WRAPPERS[other._wrapper_id] = _RegistryStub(2.0)
    layer = _Layer(other)
    assert restored.guard_check(layer, *inputs)
    assert (restored(layer, *inputs) == 2).all()


@pytest.mark.parametrize("build", (_paged, _ragged))
def test_post_plan_int_workspace_check_raises_for_a_small_buffer(monkeypatch, build):
    class _WideWrapper(_FlashInferPagedWrapperStub):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # A padded batch of eight rows needs at least 32 int bytes past offset zero.
            self._plan_info = (8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, False, False)

    from flashinfer import prefill

    monkeypatch.setattr(prefill, "BatchPrefillWithPagedKVCacheWrapper", _WideWrapper)
    monkeypatch.setattr(prefill, "BatchPrefillWithRaggedKVCacheWrapper", _WideWrapper)
    workspace = FlashInferFA2Workspace(torch.device("cpu"), float_bytes=4096, int_bytes=16)
    with pytest.raises(ValueError, match="int workspace requires"):
        build(workspace)

"""Check HCU ABarrier cleanup at the lowering boundary without running a GPU."""

import pytest
from tilelang import tvm
from tilelang.hcu import language as T
from tilelang.hcu import transform


def lower_cleanup(make_body, *, wdra=False):
    tir = tvm.tirx
    tx = tir.Var("tx", "int32")
    threads = 512 if wdra else 128
    iv = tir.IterVar(tvm.ir.Range(0, threads), tx, tir.IterVar.ThreadIndex, "threadIdx.x")
    body = tir.AttrStmt(iv, "thread_extent", threads, make_body(tx))
    target = tvm.target.Target({"kind": "hcu", "mcpu": "gfx946"})
    func = tir.PrimFunc([], body).with_attr({"target": target, "tirx.is_global_func": 1})
    with tvm.transform.PassContext(config={"tl.enable_hcu_wdra": wdra}):
        return transform.LowerAndValidateHcuWdra()(tvm.IRModule({"main": func}))["main"].body.body


def test_cleanup_collects_unrolled_barrier_ids():
    tir = tvm.tirx
    i = tir.Var("i", "int32")
    # The original loop initializes IDs 3 and 7, and skips 5.
    loop = tir.For(
        i,
        1,
        5,
        tir.ForKind.UNROLLED,
        tir.IfThenElse(i != 3, tir.Evaluate(T.abarrier_init(2 + i, 4)), None),
        step=2,
    )
    original = tir.SeqStmt([tir.Evaluate(T.abarrier_init(3, 4)), loop])
    lowered = lower_cleanup(lambda tx: original)
    assert lowered.seq[1].same_as(loop)
    assert lowered.seq[2].value.op.name == "tirx.tvm_storage_sync"
    invalidations = [stmt.value for stmt in lowered.seq[3:]]
    assert [call.op.name for call in invalidations] == ["tl.abarrier_inv"] * 2
    assert [int(call.args[0]) for call in invalidations] == [3, 7]


@pytest.mark.parametrize("dynamic_id", ["thread", "serial", "unrolled_extent"])
def test_cleanup_rejects_dynamic_ids(dynamic_id):
    tir = tvm.tirx

    def make_body(tx):
        if dynamic_id == "thread":
            return tir.Evaluate(T.abarrier_init(tx, 4))
        i = tir.Var("i", "int32")
        if dynamic_id == "serial":
            return tir.For(i, 0, tx, tir.ForKind.SERIAL, tir.Evaluate(T.abarrier_init(i, 4)))
        return tir.For(i, 0, tx, tir.ForKind.UNROLLED, tir.Evaluate(T.abarrier_init(i, 4)))

    with pytest.raises(tvm.error.InternalError, match="HCU abarrier cleanup requires"):
        lower_cleanup(make_body)


@pytest.mark.parametrize("wdra", [False, True])
@pytest.mark.parametrize("has_sync", [False, True])
def test_cleanup_normalizes_explicit_exit(wdra, has_sync):
    tir = tvm.tirx
    init = [tir.Evaluate(T.abarrier_init(i, 4)) for i in range(3)]
    sync = tir.Evaluate(tir.call_intrin("int32", "tirx.tvm_storage_sync", "shared"))

    def make_body(tx):
        if wdra:
            producer = tir.Evaluate(T.set_max_nreg(24, 0))
            consumer = tir.Evaluate(T.set_max_nreg(232, 0))
        else:
            producer = tir.Evaluate(T.abarrier_arrive(0))
            consumer = tir.Evaluate(T.abarrier_try_wait(0, 0))
        fork = tir.IfThenElse(tx < (256 if wdra else 64), producer, consumer)
        return tir.SeqStmt([*init, fork, *([sync] if has_sync else []), tir.Evaluate(T.abarrier_inv(0))])

    lowered = lower_cleanup(make_body, wdra=wdra)
    assert isinstance(lowered.seq[-5], tir.IfThenElse)
    assert lowered.seq[-4].value.op.name == "tirx.tvm_storage_sync"
    if has_sync:
        assert lowered.seq[-4].same_as(sync)
    assert [int(stmt.value.args[0]) for stmt in lowered.seq[-3:]] == [0, 1, 2]
    assert all(stmt.value.op.name == "tl.abarrier_inv" for stmt in lowered.seq[-3:])


@pytest.mark.parametrize("wdra", [False, True])
@pytest.mark.parametrize("owner", [0, 1])
@pytest.mark.parametrize("remaining", [False, True])
def test_cleanup_preserves_wave_owned_exit(wdra, owner, remaining):
    tir = tvm.tirx
    wave = tir.call_extern("int32", "__builtin_hcu_get_wave_id")
    i = tir.Var("i", "int32")
    release = tir.For(i, 0, 2, tir.ForKind.UNROLLED, tir.Evaluate(T.abarrier_inv(i)))
    if owner:
        release = tir.SeqStmt([tir.Evaluate(T.abarrier_try_wait(0, 1)), release])
    guarded = tir.IfThenElse(wave == owner, release, None)

    def make_body(tx):
        body = [tir.Evaluate(T.abarrier_init(i, 4)) for i in range(2 + int(remaining))]
        if wdra:
            body.append(tir.IfThenElse(tx < 256, tir.Evaluate(T.set_max_nreg(24, 0)), tir.Evaluate(T.set_max_nreg(232, 0))))
        return tir.SeqStmt([*body, guarded])

    lowered = lower_cleanup(make_body, wdra=wdra)
    tail = int(wdra or remaining) + int(remaining)
    assert lowered.seq[-1 - tail].same_as(guarded)
    if wdra or remaining:
        assert lowered.seq[-tail].value.op.name == "tirx.tvm_storage_sync"
    if remaining:
        assert lowered.seq[-1].value.op.name == "tl.abarrier_inv"
        assert int(lowered.seq[-1].value.args[0]) == 2


def test_cleanup_keeps_wave_wait_and_reopens_reinitialized_slot():
    tir = tvm.tirx
    wave = tir.call_intrin("int32", tir.op.Op.get("tl.get_wave_id"))
    init = tir.Evaluate(T.abarrier_init(0, 4))
    release = tir.SeqStmt([tir.Evaluate(T.abarrier_try_wait(0, 1)), tir.Evaluate(T.abarrier_inv(0))])
    guarded = tir.IfThenElse(tir.IntImm("int32", 1) == wave, release, None)
    lowered = lower_cleanup(lambda tx: tir.SeqStmt([init, guarded]))
    assert len(lowered.seq) == 2 and lowered.seq[-1].same_as(guarded)
    reopened = lower_cleanup(lambda tx: tir.SeqStmt([init, guarded, init]))
    assert reopened.seq[1].same_as(guarded)
    assert [stmt.value.op.name for stmt in reopened.seq[2:]] == ["tl.abarrier_init", "tirx.tvm_storage_sync", "tl.abarrier_inv"]


def test_cleanup_preserves_local_protocol_under_unit_thread_axes():
    tir = tvm.tirx
    wave = tir.call_intrin("int32", tir.op.Op.get("tl.get_wave_id"))
    init = tir.IfThenElse(wave == 1, tir.Evaluate(T.abarrier_init(0, 1)), None)
    sync = tir.Evaluate(tir.call_intrin("int32", "tirx.tvm_storage_sync", "shared"))
    release = tir.SeqStmt([tir.Evaluate(T.abarrier_try_wait(0, 1)), tir.Evaluate(T.abarrier_inv(0))])
    body = tir.SeqStmt([init, sync, tir.IfThenElse(wave == 1, release, None)])
    for axis in ("z", "y"):
        iv = tir.IterVar(tvm.ir.Range(0, 1), tir.Var(axis, "int32"), tir.IterVar.ThreadIndex, "threadIdx." + axis)
        body = tir.AttrStmt(iv, "thread_extent", 1, body)
    assert lower_cleanup(lambda tx: body).same_as(body)


def test_cleanup_preserves_multiple_wave_waits_and_partial_reinitialization():
    tir = tvm.tirx
    wave = tir.call_extern("int32", "__builtin_hcu_get_wave_id")
    init = [tir.Evaluate(T.abarrier_init(i, 4)) for i in range(2)]
    local = []
    for i in range(2):
        local.extend([tir.Evaluate(T.abarrier_try_wait(i, 1)), tir.Evaluate(T.abarrier_inv(i))])
    guarded = tir.IfThenElse(wave == 1, tir.SeqStmt([*local, init[0]]), None)
    lowered = lower_cleanup(lambda tx: tir.SeqStmt([*init, guarded]))
    assert len(lowered.seq) == 5 and lowered.seq[2].same_as(guarded)
    assert lowered.seq[3].value.op.name == "tirx.tvm_storage_sync"
    assert lowered.seq[4].value.op.name == "tl.abarrier_inv"
    assert int(lowered.seq[4].value.args[0]) == 0


@pytest.mark.parametrize("explicit", [False, True])
def test_cleanup_reuses_sync_before_wave_only_invalidation(explicit):
    tir = tvm.tirx
    wave = tir.call_extern("int32", "__builtin_hcu_get_wave_id")
    sync = tir.Evaluate(tir.call_intrin("int32", "tirx.tvm_storage_sync", "shared"))
    guarded = tir.IfThenElse(wave == 0, tir.Evaluate(T.abarrier_inv(0)), None)
    init = [tir.Evaluate(T.abarrier_init(i, 4)) for i in range(2)]
    tail = [tir.Evaluate(T.abarrier_inv(1))] if explicit else []
    lowered = lower_cleanup(lambda tx: tir.SeqStmt([*init, sync, guarded, *tail]))
    assert len(lowered.seq) == 5
    assert lowered.seq[2].same_as(sync) and lowered.seq[3].same_as(guarded)
    assert lowered.seq[4].value.op.name == "tl.abarrier_inv"
    assert int(lowered.seq[4].value.args[0]) == 1


@pytest.mark.parametrize("owner", [-1, 2, "dynamic"])
def test_cleanup_does_not_assume_conditional_or_missing_owner(owner):
    tir = tvm.tirx
    wave = tir.call_extern("int32", "__builtin_hcu_get_wave_id")

    def make_body(tx):
        cond = wave == (tx if owner == "dynamic" else owner)
        guarded = tir.IfThenElse(cond, tir.Evaluate(T.abarrier_inv(0)), None)
        return tir.SeqStmt([tir.Evaluate(T.abarrier_init(0, 4)), guarded])

    lowered = lower_cleanup(make_body)
    assert [stmt.value.op.name for stmt in lowered.seq[-2:]] == ["tirx.tvm_storage_sync", "tl.abarrier_inv"]


def test_cleanup_preserves_explicit_slot_without_visible_init():
    tir = tvm.tirx
    wave = tir.call_extern("int32", "__builtin_hcu_get_wave_id")
    guarded_inv = tir.IfThenElse(wave == 0, tir.Evaluate(T.abarrier_inv(3)), None)
    assert lower_cleanup(lambda tx: guarded_inv).same_as(guarded_inv)
    unguarded = lower_cleanup(lambda tx: tir.Evaluate(T.abarrier_inv(3)))
    assert [stmt.value.op.name for stmt in unguarded.seq] == ["tirx.tvm_storage_sync", "tl.abarrier_inv"]
    assert int(unguarded.seq[-1].value.args[0]) == 3


def test_cleanup_keeps_exit_invalidation_after_slot_reinitialization():
    tir = tvm.tirx
    init = tir.Evaluate(T.abarrier_init(0, 4))
    reset = tir.SeqStmt([tir.Evaluate(T.abarrier_inv(0)), init])
    iteration = tir.Var("iteration", "int32")
    loop = tir.For(iteration, 0, 2, tir.ForKind.SERIAL, reset)
    lowered = lower_cleanup(lambda tx: tir.SeqStmt([init, loop]))
    assert lowered.seq[1].same_as(loop)
    assert [stmt.value.op.name for stmt in lowered.seq[2:]] == [
        "tirx.tvm_storage_sync",
        "tl.abarrier_inv",
    ]
    assert int(lowered.seq[-1].value.args[0]) == 0

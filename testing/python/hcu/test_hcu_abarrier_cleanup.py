"""Check HCU ABarrier cleanup at the lowering boundary without running a GPU."""

import pytest
from tilelang import tvm
from tilelang.hcu import language as T
from tilelang.hcu import transform


def lower_cleanup(make_body, *, wdra=False):
    tir = tvm.tirx
    tx = tir.Var("tx", "int32")
    threads = 512 if wdra else 64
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
@pytest.mark.parametrize("guarded_unroll", [False, True])
def test_cleanup_normalizes_explicit_exit(wdra, has_sync, guarded_unroll):
    tir = tvm.tirx
    # Cover explicit cleanup of every slot and explicit cleanup of a subset.
    slot_count = 2 if guarded_unroll else 3
    init = [tir.Evaluate(T.abarrier_init(i, 4)) for i in range(slot_count)]
    sync = tir.Evaluate(tir.call_intrin("int32", "tirx.tvm_storage_sync", "shared"))
    user_inv = tir.Evaluate(T.abarrier_inv(0))
    if guarded_unroll:
        wave = tir.call_extern("int32", "__builtin_hcu_get_wave_id")
        i = tir.Var("i", "int32")
        loop = tir.For(i, 0, 2, tir.ForKind.UNROLLED, tir.Evaluate(T.abarrier_inv(i)))
        user_inv = tir.IfThenElse(wave == 0, loop, None)

    def make_body(tx):
        if wdra:
            producer = tir.Evaluate(T.set_max_nreg(24, 0))
            consumer = tir.Evaluate(T.set_max_nreg(232, 0))
        else:
            producer = tir.Evaluate(T.abarrier_arrive(0))
            consumer = tir.Evaluate(T.abarrier_try_wait(0, 0))
        fork = tir.IfThenElse(tx < (256 if wdra else 32), producer, consumer)
        return tir.SeqStmt([*init, fork, *([sync] if has_sync else []), user_inv])

    lowered = lower_cleanup(make_body, wdra=wdra)
    calls = [stmt.value for stmt in lowered.seq if isinstance(stmt, tir.Evaluate)]
    sync_calls = [
        call for call in calls if call.op.name == "tirx.tvm_storage_sync"
    ]
    assert len(sync_calls) == 1
    tail = len(lowered.seq) - slot_count - 1
    assert isinstance(lowered.seq[tail - 1], tir.IfThenElse)
    assert lowered.seq[tail].value.same_as(sync_calls[0])
    if has_sync:
        assert lowered.seq[tail].same_as(sync)
    invalidations = [stmt.value for stmt in lowered.seq[tail + 1 :]]
    assert [call.op.name for call in invalidations] == ["tl.abarrier_inv"] * slot_count
    assert [int(call.args[0]) for call in invalidations] == list(range(slot_count))


def test_cleanup_preserves_explicit_slot_without_visible_init():
    tir = tvm.tirx
    wave = tir.call_extern("int32", "__builtin_hcu_get_wave_id")
    guarded_inv = tir.IfThenElse(wave == 0, tir.Evaluate(T.abarrier_inv(3)), None)
    lowered = lower_cleanup(lambda tx: guarded_inv)
    assert [stmt.value.op.name for stmt in lowered.seq] == [
        "tirx.tvm_storage_sync",
        "tl.abarrier_inv",
    ]
    assert int(lowered.seq[1].value.args[0]) == 3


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

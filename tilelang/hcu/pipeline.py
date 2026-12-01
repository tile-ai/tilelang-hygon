from __future__ import annotations

from tvm import IRModule, s_tir, tirx
from tvm.target import Target

import tilelang
from tilelang.backend.pass_pipeline import PassPipeline
from tilelang.backend.pass_pipeline.pipeline_utils import (
    LayoutVisual,
    allow_vectorize,
    should_disable_shared_memory_reuse,
    should_enable_aggressive_merge,
    should_enable_race_check,
    should_force_let_inline,
)


def HCUPassPipelineBody(mod: IRModule, target: Target) -> IRModule:
    mod = tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.MaterializeKernelLaunch(
        lower_grid_binding=True,
        lower_thread_binding=True,
        default_threads=128,
        unsupported_annotations=["cluster_dims"],
    )(mod)
    pass_ctx = tilelang.transform.get_pass_context()

    if should_force_let_inline():
        mod = tilelang.transform.LetInline()(mod)
    mod = tilelang.transform.AddWrapperForSingleBufStore()(mod)
    mod = tilelang.transform.LegalizeNegativeIndex()(mod)
    if should_enable_race_check():
        mod = tilelang.transform.VerifyParallelLoop()(mod)
    mod = tilelang.transform.InjectAssumes()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.CanonicalizeLegacyReducer()(mod)
    mod = tilelang.transform.VerifyReducerEpoch()(mod)
    mod = tilelang.transform.VerifyBufferInit()(mod)
    mod = tilelang.hcu.transform.AnnotateMlsGemmDep()(mod)
    mod = tilelang.hcu.transform.AnnotateScaleGemmDep()(mod)

    mod = tilelang.transform.IfStmtBinding()(mod)
    mod = tilelang.transform.PipelinePlanning()(mod)
    # Two-phase HCU GEMM LDS strategy: AnnotateMlsGemmDep only parks pending
    # layouts on plain T.copy. This pass must run after PipelinePlanning so
    # async-producer selection is known, then rewrite AN/BT S2R copies to
    # ds_read_m32x16.
    mod = tilelang.hcu.transform.MaterializeHcuGemmLdsStrategy()(mod)
    mod = tilelang.hcu.transform.RegisterPipelinePlanning()(mod)
    mod = tilelang.hcu.transform.InjectRegisterSoftwarePipeline()(mod)
    # Give every rotated register slot its own rank-2 buffer while the slots
    # are still statically known, so the shared lowering never sees a versioned
    # fragment.
    mod = tilelang.hcu.transform.MaterializeRegisterPipelineStages()(mod)
    mod = tilelang.transform.InjectSoftwarePipeline()(mod)
    # Pipelines own their groups; standalone/stage0 async loads retain per-op
    # commits and need a wait before LDS consumption. ThreadSync adds barriers.
    mod = tilelang.hcu.transform.InjectAsyncCopyWait()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.hcu.transform.PlanScaleBufferLayout()(mod)
    # MatrixLoad producers use the pipeline async-group path. Keep the legacy
    # MLS waitcnt planner disabled while this path owns commit/wait placement.
    mod = tilelang.hcu.transform.InsertScaleBufferSync()(mod)

    mod = tilelang.transform.LayoutInference()(mod)
    mod = tilelang.transform.ReducerPlanAndMaterialize()(mod)
    LayoutVisual(mod)
    mod = tilelang.hcu.transform.AllocateScaleBuffer()(mod)
    mod = tilelang.transform.LowerTileOp()(mod)
    mod = tilelang.transform.VerifyReducerConsumed()(mod)

    mod = tilelang.transform.DecoupleTypeCast()(mod)
    mod = tilelang.transform.LegalizeVectorizedLoop()(mod)
    mod = tilelang.transform.LegalizeSafeMemoryAccess()(mod)
    mod = tilelang.transform.LowerAccessPtr()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.HoistNonRestrictParams()(mod)

    mod = tilelang.transform.PlanAndUpdateBufferAllocationLocation()(mod)
    mod = tilelang.transform.HoistGlobalBufferAllocations()(mod)
    mod = tilelang.hcu.transform.LowerHcuBlockAnnotations()(mod)
    mod = tilelang.transform.LowerOpaqueBlock()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tirx.transform.NarrowDataType(32)(mod)
    mod = tilelang.transform.FlattenBuffer()(mod)
    mod = tilelang.transform.ConfigIndexBitwidth()(mod)
    mod = tirx.transform.Simplify()(mod)
    mod = tilelang.transform.VectorizeLoop(enable_vectorize=allow_vectorize(pass_ctx=pass_ctx))(mod)
    mod = tilelang.transform.StorageRewrite()(mod)
    mod = tilelang.transform.LoopUnswitching()(mod)
    mod = tilelang.transform.UnrollLoop()(mod)
    mod = s_tir.transform.RenormalizeSplitPattern()(mod)
    mod = tirx.transform.Simplify()(mod)
    mod = tirx.transform.RemoveNoOp()(mod)
    mod = s_tir.transform.HoistIfThenElse()(mod)
    # Normalize scalar scale/control arguments after vectorization and cleanup,
    # before the common final HoistBroadcastValues pass.
    mod = tilelang.hcu.transform.LowerHcuScaledCast()(mod)
    mod = tilelang.hcu.transform.InjectHcuCopyIdxen()(mod)

    mod = tirx.transform.VerifyMemory()(mod)
    mod = tirx.transform.AnnotateEntryFunc()(mod)
    mod = s_tir.transform.InferFragment()(mod)
    mod = tilelang.transform.LowerThreadAllreduce()(mod)

    mod = tilelang.transform.AnnotateDeviceRegions()(mod)
    mod = tilelang.transform.SplitHostDevice()(mod)
    mod = tilelang.hcu.transform.MaterializeHcuDeviceAttrs()(mod)
    mod = tilelang.transform.AnnotateReadOnlyParams()(mod)
    mod = tilelang.hcu.transform.PrepareMlsSharedMemoryAllocation()(mod)

    enable_aggressive_merge = should_enable_aggressive_merge(pass_ctx=pass_ctx, target=target)
    disable_reuse = should_disable_shared_memory_reuse(pass_ctx=pass_ctx)
    mod = tilelang.transform.MergeSharedMemoryAllocations(enable_aggressive_merge=enable_aggressive_merge, disable_reuse=disable_reuse)(mod)

    mod = tilelang.hcu.transform.HoistMlsResource()(mod)
    mod = tilelang.hcu.transform.HoistTlsResource()(mod)
    mod = tilelang.hcu.transform.MarkFencePlannerOwnership()(mod)
    mod = tilelang.transform.ThreadSync("shared")(mod)
    mod = tilelang.transform.ThreadSync("shared.dyn")(mod)
    mod = tilelang.hcu.transform.ResolveHcuEBarrier()(mod)
    mod = tilelang.transform.MergeIfStmt()(mod)
    mod = tilelang.hcu.transform.LowerAndValidateHcuWdra()(mod)
    mod = tilelang.transform.MakePackedAPI()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.LowerDeviceKernelLaunch()(mod)
    mod = tilelang.hcu.transform.InjectAsyncGlobalLoadFence()(mod)
    mod = tilelang.hcu.transform.LowerAsyncCommitWait()(mod)
    mod = tilelang.hcu.transform.InjectAsyncMmaFence()(mod)
    mod = tilelang.hcu.transform.InjectWarpDivergence()(mod)
    mod = tilelang.hcu.transform.InjectRegisterPipelineSchedBarrier()(mod)
    mod = tilelang.hcu.transform.VerifyPipelineSync()(mod)
    return mod


HCU_PIPELINE = PassPipeline("hcu", HCUPassPipelineBody)

# GEMM + Dequant + AllReduce: 通信Block Push

入口: [gemm_dequant_allreduce_int8_int32_fp32_bf16_nk.py](gemm_dequant_allreduce_int8_int32_fp32_bf16_nk.py).

## 实现简介

`gemm_dequant_allreduce_int8_int32_fp32_bf16_nk.py` 将 INT8 (W8A8) 缩放 GEMM、FP32类型scale反量化与 BF16 SUM AllReduce 融合到一个持久化 kernel 中，并通过单次下发完成端到端计算（默认 80 个 CTA、512 线程）：

- **Kernel 分工**：`BLOCKS=80` 个 block 分为计算块（`--compute-blocks`，默认 64，可选 56/64/72）与通信块（剩余块）。计算块负责 GEMM 并写局部结果，通信块负责消费 `ready` 信号、跨 rank 推送贡献、在 owner 上归约并广播。
- **GEMM 部分**：`BM=BN=256`、`BK=BLOCK_K(64)`，A/B 按 `transpose_B=True`（NT）读取，INT8 输入以 `K_PACK` 打包后用 `T.gemm` 累加到 INT32。采用两级流水（ping/pong 双共享内存 + 双寄存器 fragment），前 4 个 warp 与后 4 个 warp 交替承担 `async_copy` 与 MMA，配合 `ptx_wait_group`、`s_waitcnt`、`sched_barrier` 和优先级提升掩盖访存延迟；尾部单独处理 `k_tiles` 为奇数时的最后一个 K tile。
- **反量化与输出**：对每个 tile 在 FP32 中按 `A_scale[M,1] * B_scale[N,1]` 做逐 token/逐通道缩放，转换为 BF16 写入 `partial[tiles, BM, BN]`（位于普通显存），随后 `__threadfence_system` 并由 CTA leader 递增 `ready[tile]` 发布。
- **通信（owner-push）**：输出 tile 按 `tile = q * world + rank` 归属到 rank。通信块以 `tile_parts=2` 条带、`chunk_rows×chunk_cols` 块为单位，把每个非本地 tile 的贡献通过 IPC 地址直接写对端 `receive` 区，用 `arrived` 完成握手；owner 将本地 `partial` 与各 rank 的 BF16 贡献在 FP32 中求和，转 BF16 后广播写回所有 rank 的 `output`，并置位 `done` 供完成等待 kernel 检查。
- **同步与可复用性**：`ready`/`arrived`/`done` 使用 IPC 共享内存中的计数器，`comm_completed`/`consumed` 由消费者推进，计数器只初始化一次并单调递增，因此支持连续多次调用与 CUDA Graph 捕获/回放；脚本在每个调用后通过 `wait_for_owner_push` 等待全部 tile 完成，并用 stream 顺序的 RCCL barrier 保护下一轮写入，避免复用竞争。
- **测试与基准流程**：`torchrun --nproc_per_node={2,4,8}` 启动，脚本用 gloo 建立进程组、RCCL（nccl backend）用于 barrier/参考 all_reduce，并通过 `IpcAllocator` 分配 `output/receive/ready/done/arrived` 等 IPC 内存、以 IPC 指针表 `peers` 实现跨卡访问。默认校验 eager 与 CUDA Graph 两种模式下的本地 GEMM 结果（与 `torch._int_mm` 精确一致）和 AllReduce 结果（含 20 次排队调用与异步乱序检查）；`--benchmark` 额外计时 TileLang 路径（eager/graph）并与 PyTorch、可选 LightOp hipBLASLt 基线比较输出加速比；`--dump-source` 可导出生成的 HIP 源码。

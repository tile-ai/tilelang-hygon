# GEMM + AllReduce（block push，两阶段 ping-pong 流水线，BF16，B 为 N×K 布局）性能数据

入口：[example_gemm_allreduce_block_push_bf16_nk_2stage.py](example_gemm_allreduce_block_push_bf16_nk_2stage.py)。语义与 Torch `all_reduce(SUM)` 一致：每个 rank 输入 BF16 `A[M, K]`、`B[N, K]`（`B` 为转置布局，`K` 为每卡本地 K），每卡输出完整的 `[M, N]` 规约结果。

## 实现要点

- **GEMM**：`BM=BN=256`、`BK=32`，计算 `A @ B.T`，FP32 累加；两阶段 ping-pong 共享内存流水线（`BK=32` 的 tile 装载 + 双缓冲交替），输出 tile 写回本卡 `partial` 后发布 `ready`。
- **通信**：owner Push。16 个通信 Block 等待各 rank 的 tile 就绪，将贡献读入寄存器后按 `16×256` chunk 写入 owner 的 IPC 接收缓冲区（`tile_parts=2`，即每个 tile 拆成两个 `128×256` 条带）；owner 用 FP32 累加本卡与各 rank 的贡献，转 BF16 后广播到所有 rank。
- **调度**：80 个 Block = 64 计算 + 16 通信；tile 按行优先生成，编号 `s` 的 owner 为 `s % world`。
- **调用间同步**：`ready / arrived / done` 等设备端计数器区分调用轮次，仅初始化时清零；调用顺序为融合 Kernel → 完成等待 Kernel → 流上 RCCL barrier。

## 测试环境

| 项目 | 内容 |
| :--- | :--- |
| 容器 | `yyt-gemm` |
| 加速卡 | BW（`gfx936`），80 CU，单卡 63 GB |
| 卡数 | 4（`torchrun --nproc_per_node=4`） |
| Torch | 2.11.0 |
| Kernel 配置 | `BM=BN=256`、`BK=32`、`BLOCKS=80`、`--compute-blocks 64`（计算/通信 Block = 64/16） |
| 数据精度 | 输入/输出 BF16，累加 FP32 |

## 复现命令

```bash
docker exec -it yyt-gemm bash -lc '
  cd /wksp/tilelang-hygon &&
  export PYTHONPATH=/wksp/tilelang-hygon &&
  for S in 4096 6144 8192; do
    torchrun --standalone --nproc_per_node=4 \
      examples/distributed/gemm_allreduce_2stage/example_gemm_allreduce_block_push_bf16_nk_2stage.py \
      --M $S --N $S --K $S --compute-blocks 64 --benchmark --repeats 30
  done'
```

## 正确性

三个尺寸在 4 卡上均通过：eager 3 轮随机输入校验、20 次连续入队校验、CUDA Graph 3 轮校验与 20 次 Graph 连续 replay 校验（`queued-graph-check calls=20 checked=20 passed`），以及计时后复检。判据为 `atol=4e-2, rtol=2e-2`。

## 性能

时间单位为 **ms**，取 30 次 GPU Event 测量的中位数，各 rank 取最大值；融合路径包含完成等待 Kernel 与复用前 RCCL barrier。Torch 基线为 `torch.mm(a, b.T)` + RCCL `all_reduce`（预分配输出，不加复用 barrier）。加速比 = Torch / TileLang，大于 1 表示融合更快。

| M=N=K（每卡） | 卡数 | 计算/通信 Block | 模式 | TileLang 融合 | Torch 串行 | 加速比 |
| ---: | ---: | :---: | :---: | ---: | ---: | ---: |
| 4096 | 4 | 64/16 | eager | 0.6318 | 1.0146 | 1.606× |
| 4096 | 4 | 64/16 | graph | 0.6086 | 0.9931 | 1.632× |
| 6144 | 4 | 64/16 | eager | 1.7151 | 2.6246 | 1.530× |
| 6144 | 4 | 64/16 | graph | 1.6950 | 2.5929 | 1.530× |
| 8192 | 4 | 64/16 | eager | 5.5548 | 5.0667 | 0.912× |
| 8192 | 4 | 64/16 | graph | 5.3027 | 5.0518 | 0.953× |

各 rank 时间高度一致（rank 间差异 < 1%）。

## 与四阶段流水线（BF16 NK）对比（同样 4 卡、64/16）

| M=N=K | 四阶段 4stage（eager/graph） | 两阶段 2stage（eager/graph） | 相对变化 |
| ---: | :--- | :--- | :--- |
| 4096 | 0.7282 / 0.7070 | 0.6318 / 0.6086 | 快约 13%~14% |
| 6144 | 2.0022 / 1.9821 | 1.7151 / 1.6950 | 快约 14% |
| 8192 | 5.9074 / 5.8782 | 5.5548 / 5.3027 | 快约 6%~10% |

两阶段版本把 `BK` 从 16 提升到 32 并采用 ping-pong 双缓冲，三个尺寸都有收益；但 8192 下仍略慢于 Torch 串行基线（eager 0.912×、graph 0.953×），说明大尺寸时 NK 转置读取与 push 广播开销仍是瓶颈。

注：四阶段对比数据取自 [../gemm_allreduce_new_4stage/gemm_allreduce_block_push_4stage_bf16_nk.md](../gemm_allreduce_new_4stage/gemm_allreduce_block_push_4stage_bf16_nk.md)。

## 补充测试：M=N=K=8192，计算/通信 Block = 56/24

在 8192 大尺寸下提高通信 Block 占比（计算 56、通信 24，总 Block 仍为 80），其余配置不变：`BM=BN=256`、`BK=32`、两阶段 ping-pong、4 卡、`--repeats 30`。

```bash
docker exec -it yyt-gemm bash -lc '
  cd /wksp/tilelang-hygon &&
  export PYTHONPATH=/wksp/tilelang-hygon &&
  torchrun --standalone --nproc_per_node=4 \
    examples/distributed/gemm_allreduce_2stage/example_gemm_allreduce_block_push_bf16_nk_2stage.py \
    --M 8192 --N 8192 --K 8192 --compute-blocks 56 --benchmark --repeats 30'
```

正确性：eager 与 Graph 各 20 次连续调用校验全部通过（`queued-graph-check calls=20 checked=20 passed`，`atol=4e-2, rtol=2e-2`）。

| M=N=K | 卡数 | 计算/通信 Block | 模式 | TileLang 融合 | Torch 串行 | 加速比 |
| ---: | ---: | :---: | :---: | ---: | ---: | ---: |
| 8192 | 4 | 56/24 | eager | 5.2669 | 5.0689 | 0.962× |
| 8192 | 4 | 56/24 | graph | 5.1908 | 5.0538 | 0.974× |

与同尺寸 64/16 配置对比：

| 配置 | eager 融合 | graph 融合 | eager 加速比 | graph 加速比 |
| :---: | ---: | ---: | ---: | ---: |
| 64/16 | 5.5548 | 5.3027 | 0.912× | 0.953× |
| 56/24 | 5.2669 | 5.1908 | 0.962× | 0.974× |
| 变化 | 快 5.2% | 快 2.1% | +0.050 | +0.021 |

把 8 个计算 Block 改为通信 Block 后，8192 融合耗时下降 2%~5%，说明该尺寸下通信侧（push 广播 + owner 规约）确实是瓶颈之一；但 eager 与 graph 仍分别落后 Torch 串行基线 3.8% 与 2.6%，尚未反超。

"""Turn ncu's raw CSV into the two presentations. Both read only the metrics in RAW_METRICS, so F2-raw and F2-processed
differ in presentation and not in what was measured. Standard library only.
"""
import csv
import io

csv.field_size_limit(10 ** 8)
MAX_KERNELS = 3
MAX_PROCESSED_CHARS = 850    # keeps the summary under 300 tokens; the run checks the real count on the model's tokenizer
RIDGE_FMA, RIDGE_TENSOR = 20.0, 148.0    # H100 FP32: about 67 TFLOP/s on the FMA pipes and 495 on tensor cores (TF32), over 3.35 TB/s

STALLS = ["barrier", "branch_resolving", "dispatch_stall", "drain", "gmma", "imc_miss", "lg_throttle", "long_scoreboard", "math_pipe_throttle",
          "membar", "mio_throttle", "misc", "no_instruction", "short_scoreboard", "tex_throttle", "wait"]
STALL_METRICS = [f"smsp__average_warps_issue_stalled_{s}_per_issue_active.ratio" for s in STALLS]
TENSOR_METRICS = ['sm__ops_path_tensor_op_hgmma_src_bf16_dst_fp32_sparsity_off.sum', 'sm__ops_path_tensor_op_hgmma_src_tf32_dst_fp32_sparsity_off.sum', 'sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.sum', 'sm__ops_path_tensor_op_hmma_src_tf32_dst_fp32_sparsity_off.sum']
FP32_METRIC = "sm__sass_thread_inst_executed_op_fp32_pred_on.sum"
EXTRA_METRICS = TENSOR_METRICS + [FP32_METRIC, "sm__inst_executed.sum", "dram__bytes_read.sum", "dram__bytes_write.sum"]

RAW_METRICS = [
    "gpu__time_duration.sum", "launch__grid_size", "launch__block_size", "launch__thread_count",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed", "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed", "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__throughput.avg.pct_of_peak_sustained_active", "l1tex__t_sector_hit_rate.pct", "lts__t_sector_hit_rate.pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active", "sm__inst_executed.sum.per_cycle_active", "sm__instruction_throughput.avg.pct_of_peak_sustained_active",
    "sm__memory_throughput.avg.pct_of_peak_sustained_elapsed", "smsp__average_warp_latency_per_inst_issued.ratio",
    "launch__occupancy_limit_barriers", "launch__occupancy_limit_blocks", "launch__occupancy_limit_registers",
    "launch__occupancy_limit_shared_mem", "launch__occupancy_limit_warps", "launch__registers_per_thread", "launch__shared_mem_per_block",
    "launch__stack_size", "launch__waves_per_multiprocessor", "derived__local_spilling_requests", "derived__local_spilling_requests_pct",
] + EXTRA_METRICS + STALL_METRICS


def parse_raw(text):
    """Rows of the raw page, one per profiled launch: {kernel name: {metric: text value}}."""
    rows = [r for r in csv.reader(io.StringIO(text)) if r]
    if len(rows) < 3:
        return {}
    head = rows[0]
    if "Kernel Name" not in head:
        return {}
    out = {}
    for r in rows[2:]:
        d = dict(zip(head, r))
        name = d.get("Kernel Name", "")
        if name and name not in out:
            out[name] = d
    return out


def num(d, k):
    try:
        return float(d.get(k, "") or 0.0)
    except ValueError:
        return 0.0


def order_kernels(parsed):
    return sorted(parsed, key=lambda n: -num(parsed[n], "gpu__time_duration.sum"))[:MAX_KERNELS]


def raw_text(parsed):
    parts = []
    for name in order_kernels(parsed):
        lines = [f"kernel={name}"] + [f"{m}={parsed[name][m]}" for m in RAW_METRICS if parsed[name].get(m, "") != ""]
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def facts(d):
    sm = num(d, "sm__throughput.avg.pct_of_peak_sustained_elapsed")
    dram = num(d, "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed")
    mem = num(d, "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed")
    bytes_ = num(d, "dram__bytes_read.sum") + num(d, "dram__bytes_write.sum")
    tensor = sum(num(d, m) for m in TENSOR_METRICS)
    flops = tensor + num(d, FP32_METRIC)
    ai = flops / bytes_ if bytes_ > 0 and flops > 0 else None
    ridge = RIDGE_TENSOR if tensor > 0 else RIDGE_FMA
    limits = {x: int(num(d, f"launch__occupancy_limit_{x}")) for x in ("blocks", "registers", "shared_mem", "warps", "barriers")}
    pos = {k: v for k, v in limits.items() if v > 0}
    limiter = min(pos, key=pos.get) if pos else "unknown"
    stalls = {s: num(d, f"smsp__average_warps_issue_stalled_{s}_per_issue_active.ratio") for s in STALLS}
    total = sum(stalls.values())
    top = sorted(stalls.items(), key=lambda kv: -kv[1])[:2]
    return dict(sm=sm, dram=dram, mem=mem, ai=ai, ridge=ridge, limits=limits, limiter=limiter, top=top, total=total,
                occ=num(d, "sm__warps_active.avg.pct_of_peak_sustained_active"), regs=int(num(d, "launch__registers_per_thread")),
                spills=int(num(d, "derived__local_spilling_requests")), ms=num(d, "gpu__time_duration.sum") / 1e6)


def processed_text(parsed):
    """A fixed script: bound, throughput, intensity against the ridge, occupancy and its limit, top two stalls, spills."""
    parts = []
    for i, name in enumerate(order_kernels(parsed)):
        f = facts(parsed[name])
        bound = "memory-bound" if f["dram"] >= f["sm"] else "compute-bound"
        ai = "not measured" if f["ai"] is None else (f"{f['ai']:.1f} FLOP per byte, {'left' if f['ai'] < f['ridge'] else 'right'} of the ridge at {f['ridge']:.0f}")
        stalls = ", ".join(f"{k} {100 * v / f['total']:.0f}%" for k, v in f["top"]) if f["total"] else "none sampled"
        if i == 0:
            parts.append(f"{name} ({f['ms']:.2f} ms): {bound}. SM throughput {f['sm']:.0f}% of peak, DRAM {f['dram']:.0f}%, memory path "
                         f"{f['mem']:.0f}%. Arithmetic intensity {ai}. Occupancy {f['occ']:.0f}%, limited by {f['limiter']} "
                         f"(blocks per SM: size {f['limits']['blocks']}, registers {f['limits']['registers']}, shared memory "
                         f"{f['limits']['shared_mem']}). Top stalls: {stalls}. Registers {f['regs']} per thread, {f['spills']} local spill requests.")
        else:
            parts.append(f"{name} ({f['ms']:.2f} ms): {bound}. SM {f['sm']:.0f}%, DRAM {f['dram']:.0f}%. Occupancy {f['occ']:.0f}%, limit "
                         f"{f['limiter']}. Stalls: {stalls}.")
    return "\n".join(parts)[:MAX_PROCESSED_CHARS]


def present(raw_csv):
    parsed = parse_raw(raw_csv)
    return dict(n_kernels=len(parsed), kernels=list(parsed), raw_text=raw_text(parsed), processed_text=processed_text(parsed),
                missing=[m for m in RAW_METRICS if parsed and all(parsed[n].get(m, "") == "" for n in parsed)],
                parsed={n: {m: parsed[n].get(m, "") for m in RAW_METRICS} for n in parsed})

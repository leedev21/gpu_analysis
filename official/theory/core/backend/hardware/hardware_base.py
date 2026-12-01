from .efficiency import Efficiency

import math

# C11a-W (mt-f12dfc252dda, 2026-11-12): GDN 串行链/小 grid 结构域 op 名 →
# device.yaml serial_grid_anchors 键映射。曲线模式 (upper_bound=False) 消费;
# flat 硬件极限上界口径不消费 (launch 地板/BC=16 串行替代链为执行开销, 非
# 硬件可达性语义)。精确 schema 名 + triton trace 别名双键 (base.py 分发保留
# 调用原名, exec 层不可见 resolve_schema 结果)。decode 仅收 wrapper eager
# 形态名 op::GDN_RecurrentFwdEager (fla fused_recurrent.py 直调, E-leg
# gdn_decode_us_per_seq 137.5µs/seq 锚) — packed rsqrt 形态 (r4 分立 flavor,
# W2a 语义名 op::GDN_RecurrentFwd 承载) 为 device.yaml 禁跨 flavor 互代对象,
# 恒走标准路径 (q36 trace packed_decode 行 34.6µs@B2 vs wrapper 292.4µs@B2)。
GDN_SERIAL_GRID_OPS = {
    'op::ChunkKktSolve': 'kkt_solve',
    'triton::chunk_gated_delta_rule_fwd_kkt_solve_kernel': 'kkt_solve',
    'op::RecomputeWU': 'recompute_w_u',
    'triton::recompute_w_u_fwd_kernel': 'recompute_w_u',
    'op::GDN_ChunkO': 'chunk_o',
    'triton::chunk_fwd_kernel_o': 'chunk_o',
    'op::ChunkCumsum': 'cumsum_scalar',
    'triton::chunk_local_cumsum_scalar_kernel': 'cumsum_scalar',
    'op::ChunkGatedDeltaFwd': 'fwd_h',
    'triton::chunk_gated_delta_rule_fwd_kernel_h_blockdim64': 'fwd_h',
    'op::GDN_RecurrentFwdEager': 'decode',
    'triton::fused_recurrent_gated_delta_rule': 'decode',
}

# ms-e5d76e48 Phase2 (mt-cb8d67639321): sglang fused MoE b3n2 族 op 名集。
# 双键: 精确 schema 名 (op::FusedMoEGemm, base.py 注册类分发自锚) +
# trace 别名 (base.py 调用原名透传时 exec 层可见)。C2 定稿锚
# (mt-2fcd80c9eeec, theory@90a6141) 消费 — 62/65 M_e 扫描后替换 anchors。
FUSED_MOE_B3N2_OPS = frozenset({
    'op::FusedMoEGemm',
    'op::FusedMoEGemmBF16',
    'sglang::outplace_fused_experts',
    'sgl_kernel::fused_moe_kernel',
})

# grouped face cfg 键派发 (q35rl bf16 补面, 2026-11-16): bf16 op 走
# grouped_gemm_bf16 (vllm non-gather 族现状锚), 其余保持 fp8 b3n2 键 —
# 既有 fp8 路径 cfg 键零漂移。
FUSED_MOE_FACE_CFG = {
    'op::FusedMoEGemmBF16': 'grouped_gemm_bf16',
}


class HardwareObject():
    def __init__(self, name, cfg, efficiency_cfg, extra_config) -> None:
        self.name = name
        self._cfg = cfg
        self._compute = cfg['compute']
        self._storage = cfg['storage']
        self._link = cfg['link']
        self._efficiency = Efficiency(cfg, efficiency_cfg, extra_config)
        self._parallel = {'tp': 1, 'ep': 1, 'pp': 1, 'dp': 1}

    def config(self, attr, key, value):
        try:
            setattr(getattr(self, f'_{attr}'), key, value)
        except:
            getattr(self, f'_{attr}')[key] = value

    def print(self):
        print('*'*50, self.name ,'*'*50)
        print(self._compute)

    def get_tflops(self):
        return self._compute['2D_fp16']

    def hbm_bandwidth(self):
        """Raw HBM peak (GB/s, storage.L3_bandwidth) — C2 b3n2 io_face 曲线基准
        (物理峰值口径, 区别于 probe 平坦 0.8×L3; 见 device.yaml C2 注记)。"""
        try:
            return float(self._storage.get('L3_bandwidth') or 0)
        except Exception:
            return 0.0

    @staticmethod
    def _anchor_interp(anchors, key, below_first=None):
        """[key, eff] anchors: log-axis piecewise-linear, above-last clamp.
        below_first: 低于首锚回退值 (None → 1.0, io_face legacy 语义)。"""
        if key <= 0 or key < anchors[0][0]:
            return below_first if below_first is not None else 1.0
        if key >= anchors[-1][0]:
            return float(anchors[-1][1])
        for (m0, e0), (m1, e1) in zip(anchors, anchors[1:]):
            if m0 <= key <= m1:
                if m1 <= m0:
                    return float(e1)
                t = (math.log(key) - math.log(m0)) / (math.log(m1) - math.log(m0))
                return float(e0 + (e1 - e0) * t)
        return below_first if below_first is not None else 1.0

    def grouped_gemm_b3n2_eff(self, face, m_per_expert, e_act=None,
                              shape=None, cfg_key='grouped_gemm_fp8_b3n2'):
        """C2 定稿 (mt-d2c76a51613e sweep 锚 + mt-2fcd80c9eeec provisional):
        sglang fused MoE (b3n2 族) 降额效率。

        io_face = 权重流 BW 效率 (基准 hbm_bandwidth 物理峰值);
        tf_face = 大 M_e 峰值面 TFLOPS 效率 (锚 q35 Libra / HY4, fp8
        flavor)。anchors 为 [key, eff] 表, log 轴分段线性插值
        (_anchor_interp): 高于末锚末值延拓; 未配置 SKU/face → 1.0。

        e_act 多组并发轴 (C16 接线, mt-9903443582f9 M1a-3, 2026-11-13):
        权重流主导区 (小 M_e) 的 io 效率由并发专家组数 e_act=min(E_local,
        rows) 治理 — sweep E=128 定 e_act 腿 m_e 1→8 平坦 (0.71/0.71) 与
        4L trace e_act=16 锚同轴实证; m_e 单轴拟合对 mid-bs 非单调盲
        (TP1 bs32 rows=E=256 全专家读 @m_e=1 低效, bs64 m_e=2 跳升)。
        io_face_e_act anchors 配置且 e_act ≥ 首锚时按 e_act 轴插值
        (首尾锚 clamp); e_act < 首锚 (HY4 pd8 E_l=8 等) → 回退 legacy
        io_face(m_e) 保 C2 验收带 (pd8 1.077/p32 0.919/q35 x_ka
        1.002-1.003 零漂移)。tf_face 仍 m_e 轴。

        per-shape tf 锚 (M2, mt-9903443582f9, 2026-11-13): shape=(K,N)
        给定且配置 tf_face_shapes["{K}x{N}"] 且 m_e ≥ 首锚时按形状族
        曲线插值 (低于首锚回退 generic tf_face, 与 generic 小 m_e 同构);
        未匹配形状走 generic (大形状族)。(512,2048) w2 小形状族 = q35
        stage2 Excel 定标 + C2 sweep 结构, 见 device.yaml 注记。
        """
        cfg = (self._cfg or {}).get(cfg_key) or {}
        if face == 'tf_face' and shape:
            ent = (cfg.get('tf_face_shapes') or {}).get(
                '%sx%s' % (shape[0], shape[1]))
            anchors_s = (ent or {}).get('anchors')
            if anchors_s and m_per_expert >= anchors_s[0][0]:
                return self._anchor_interp(anchors_s, float(m_per_expert))
        if face == 'io_face' and e_act is not None:
            anchors_e = (cfg.get('io_face_e_act') or {}).get('anchors')
            if anchors_e and e_act >= anchors_e[0][0]:
                return self._anchor_interp(anchors_e, float(e_act))
        anchors = (cfg.get(face) or {}).get('anchors')
        if not anchors:
            return 1.0
        return self._anchor_interp(anchors, float(m_per_expert))

    @staticmethod
    def get_flops_utilization(total, n_devices, device_2d, t):
        # 2.51E+18 / 10 / (1536*312E+12) = 52.28%
        return total / (n_devices * device_2d) / t

    @staticmethod
    def get_latency_per_iter(total, n_devices, device_2d, utilization):
        # 2.51E+18 / 10 / (1536*312E+12) = 52.28%
        device_flops = n_devices * device_2d * utilization
        print(n_devices, 'device:', device_flops, 'tflops per s')
        return total / device_flops

    @staticmethod
    def get_peak_flops():
        # peak_flops = F_clk * F_req * N_SM，
        # F_clk 为 GPU 的时钟周期内指令执行数 (单位为 FLOPS/Cycle)， A100 为 64 Flops/Cycle
        # Tensor Core里面的是MAC或者FFA，融合乘加指令，所以一次指令执行会计算2次（一次乘法一次加法），因此会乘以2
        # F_req 为运行频率 (单位为 GHz)，A100 为 1.41GHz
        # N_SM 为 GPU SM 数量 (单位为 Cores)，A100 为 108
        # 约等于 1.95 TFLOPS
        pass

    @staticmethod
    def convert(total, params):
        total = total / 1000000000000
        print('needed:', total / 1000  / params['mini_bs'] * 750, 'pflops')
        n_devices = params['tensor_parallel'] * params['pipeline_parallel']
        if 'data_parallel' in params:
            n_devices *= params['data_parallel']
        flops_per_device = '2D'
        if params['mix'] != 'fp32':
            flops_per_device += '_' + params['mix']
        return total, n_devices, flops_per_device

    def flops_utilization_cluster(self, total, n_devices, precision, t):
        total = total / 1000000000000
        flops_per_device = '2D'
        if precision == 'fp8':
            flops_per_device += '_' + 'fp8'
        elif precision != 'fp32':
            flops_per_device += '_' + 'fp16'
        return self.get_flops_utilization(total, n_devices, self._compute[flops_per_device], t)

    def flops_utilization(self, total, params, t):
        total, n_devices, flops_per_device = self.convert(total, params)
        return self.get_flops_utilization(total, n_devices, self._compute[flops_per_device], t)

    def latency_per_iter(self, total, params, utilization):
        total, n_devices, flops_per_device = self.convert(total, params)
        return self.get_latency_per_iter(total, n_devices, self._compute[flops_per_device], utilization)

    @staticmethod
    def _normalize_ccl(ccl_type):
        """Canonical ccl matching key: lowercase + namespace-stripped.

        'c10d::allreduce_' → 'allreduce'; 'op::AllReduce' → 'allreduce';
        'op::ReduceScatter' → 'reduce_scatter' (underscore-normalized so both
        trace and basic-op spellings match the ring/alpha/sync selectors).
        torch.distributed API 拼写 ('vllm::all_gather' / '_c10d_functional::
        all_gather_into_tensor' / 'vllm::all_reduce') 同样归一 — 下划线变体
        不归一会漏掉 ring 因子 / comm_alpha / comm_sync_wait 全部选择器。
        """
        ccl = ccl_type.replace('c10d::', '').replace('op::', '').lower()
        ccl = ccl.replace('sglang::', '')
        ccl = ccl.replace('custom_allreduce', 'custom_ar').replace('customallreduce', 'custom_ar')
        ccl = ccl.replace('reducescatter', 'reduce_scatter')
        return ccl.replace('all_gather', 'allgather').replace('all_reduce', 'allreduce')

    def get_ccl_latency(self, ccl_type, params, data_shape, dtype, T, link_type, duration):
        """Ring/alpha-beta collective latency, µs.

        入参契约 (2026-10-08 mt-def8d8d7ab96 双乘修复钉死, 全链路唯一口径):
          data_shape — 每 rank 消息的元素数 (element count), 不是字节数:
            AG = input shard, RS = output shard, AR = full tensor, A2A = 本地
            缓冲。字节换算 (× bpe) 只在本函数内经 dtype 完成, 调用方 (含
            comm 模型 data['io'] 与 basic Comm.yaml io 系数) 不得预乘。
            comm 族 io 系数语义 = 网络流量乘子 (DeepEP topk=6), 非 HBM 读写。
        """
        # nvlink 3: 600 G/s total; 50G/s single
        # pcie switch + rdma: 100 G/s total; 50G/s single
        if isinstance(dtype, str):
            if dtype in ['fp16', 'bf16']:
                total = 2
            elif dtype in ['fp8', 'int8']:
                total = 1
            elif dtype in ['fp32']:
                total = 4
            elif dtype in ['int64']:
                total = 8
        else:
            total = dtype
        if isinstance(data_shape, list):
            for i in data_shape:
                total *= i
        else:
            total *= data_shape
        # Raw per-message bytes (before ring traffic factor): selects the
        # scalar-sync class for the comm_sync_wait barrier term below.
        message_bytes = total
        # Ring collective traffic model (allgather / reduce_scatter / allreduce).
        # data_shape is the per-rank shard for AG (input) / RS (output) and the
        # full tensor for AR. Ring algorithms move per rank:
        #   allgather / reduce_scatter: (T-1) x shard bytes
        #   allreduce:                 2*(T-1)/T x full-tensor bytes
        # over the per-GPU unidirectional link bandwidth. D-D is the
        # bidirectional aggregate per GPU, so unidirectional = D-D / 2.
        # At T=2 this degenerates exactly to the legacy data / (D-D / T) formula.
        # Matching uses the normalized key so both trace names
        # ('c10d::allreduce_') and basic ops ('op::AllReduce') select the model.
        ccl = self._normalize_ccl(ccl_type)
        if 'allgather' in ccl or 'reduce_scatter' in ccl:
            ring_factor = T - 1
        elif 'allreduce' in ccl:
            ring_factor = 2 * (T - 1) / T
        else:
            ring_factor = None
        # M1b C15 (2026-11-13): sglang custom AR — decode 面 ≤ link.custom_ar.max_bytes
        # 走 one/two-shot 全互联模型 (α + bytes/eff_bw, device.yaml link.custom_ar);
        # 超限 (CustomAllreduce max_size 8MB) 服务端回退 NCCL → 转 allreduce ring
        # 模型续算。无 custom_ar 配置的 SKU (GCU 等) 同样回退。
        if ccl == 'custom_ar':
            ca_cfg = params.get('custom_ar') if isinstance(params, dict) else None
            if isinstance(ca_cfg, dict) and message_bytes <= ca_cfg.get('max_bytes', 8388608):
                eff_bw = ca_cfg.get('eff_bw_gbps', 200) * 1e3
                return self._ccl_fixed_alpha(params, ccl) + message_bytes / eff_bw
            # 超限回退: 递归走 c10d::allreduce 原路径 — 与旧 AR 计算逐字节
            # 等价 (prefill 32MB AR 面零漂移), 不在本分支重导 ring 公式。
            return self.get_ccl_latency('c10d::allreduce', params, data_shape, dtype,
                                        T, link_type, duration)
        if duration:
            if ring_factor:
                total *= ring_factor
            total /= duration
        elif self._efficiency:
            if ring_factor:
                total *= ring_factor
            if self._efficiency[ccl_type]:
                total /= self._efficiency[ccl_type]
            else:
                total /= self._efficiency['D-D']
        else:
            if ccl_type == 'broadcast':
                total *= (T - 1) / 1000000
            else:
                total *= (T - 1)/T / 1000000
        # total /= 1000000
        # bandwidth = 40
        if isinstance(params[link_type], int):
            # Total interconnect bandwidth; per-device BW = total / T
            # For alltoall, each device sends (T-1)/T of its data to others
            if 'alltoall' in ccl and T > 2:
                total *= (T - 1) / T
            if ring_factor:
                # Ring collectives pipeline send+recv concurrently per rank:
                # bottleneck is the unidirectional share of the aggregate BW.
                bandwidth = params[link_type] * 1000 / 2
            else:
                bandwidth = params[link_type] * 1000 / T
        else:
            bandwidth = min(params[link_type]['single_in_out'], params[link_type]['total']/T)
        latency = total / bandwidth
        if not duration:
            # alpha-beta model: latency = alpha + beta x N (+ sync wait).
            # alpha = fixed collective latency (NCCL/ECCL protocol + channel
            # setup), per ccl type via link.comm_alpha (µs); kernel-launch
            # overhead is added separately by exec() as efficiency['launch'].
            latency += self._ccl_fixed_alpha(params, ccl)
            # Scalar-sync class (loss / grad-norm / overflow flags, messages
            # <= link.comm_sync_wait.max_bytes): the collective acts as a
            # distributed barrier — the NCCL/ECCL kernel wall duration absorbs
            # inter-rank skew (spins until the last rank arrives), while the
            # wire transfer itself is ~µs. Calibrated per hardware as the
            # amortized per-call wait (profile total_per_step / calls_per_iter).
            latency += self._ccl_sync_wait(params, ccl, message_bytes)
        # print('ccl data:', total, 'M', bandwidth, 'M/s', latency, 'us')
        return latency

    @staticmethod
    def _ccl_fixed_alpha(params, ccl_type):
        """alpha term of the alpha-beta comm model, in µs.

        link.comm_alpha maps ccl-type substrings ('allreduce' / 'allgather' /
        'reduce_scatter') to the fixed collective latency floor, calibrated
        from profile fast small-message instances (H20 ncclDevKernel_*_RING_LL
        ≈ 25µs; GCU ecclKernel_*_RING_SIMPLE ≈ 45µs; consistent with the
        AllGather residual analysis: 36 calls x ~24µs ≈ 868µs). A plain int
        applies to every ccl type; absent → 0 (legacy bandwidth-only model).
        """
        alpha_cfg = params.get('comm_alpha') if isinstance(params, dict) else None
        if isinstance(alpha_cfg, dict):
            for key, value in alpha_cfg.items():
                if key in ccl_type:
                    return value
        elif isinstance(alpha_cfg, (int, float)):
            return alpha_cfg
        return 0

    @staticmethod
    def _ccl_sync_wait(params, ccl_type, message_bytes):
        """Barrier-sync wait absorbed by scalar-class collectives, in µs.

        link.comm_sync_wait: {max_bytes: 64, allreduce: 12138}. Only messages
        at or below max_bytes (1-element loss / grad-norm / overflow-flag
        syncs) qualify. The wait is workload-state dependent (rank skew at
        optimizer sync points), so it is a calibrated constant per hardware,
        not derivable from message size — e.g. L4E128 H20 optimizer phase:
        7 scalar allreduces/step, per-step wall total 84964.4µs of which
        ~83ms is 4 straggler waits (58.5/59.2/9.6/15.9ms, CPU-side
        c10d::allreduce_ blocks while the NCCL kernel spins, GPU otherwise
        idle) → amortized 12138µs per call.

        Per-ccl-type gate override: an entry may be a dict
        {max_bytes: <B>, wait: <µs>} to widen the scalar-sync class for that
        ccl type only — e.g. H20 allgather {max_bytes: 4096, wait: 65}:
        MoE dispatch / metadata AGs (token counts, router indices, ≤KB per
        rank) run ncclDevKernel_AllGather_RING_LL whose wall absorbs
        inter-rank skew (L4E128 p50 92.06µs, clean instances 85-92µs), while
        the shared max_bytes stays 64 so KB-scale allreduces keep the
        bandwidth model. Plain int entries use the shared max_bytes gate.
        """
        sync_cfg = params.get('comm_sync_wait') if isinstance(params, dict) else None
        if not isinstance(sync_cfg, dict):
            return 0
        max_bytes = sync_cfg.get('max_bytes') or 0
        for key, value in sync_cfg.items():
            if key == 'max_bytes' or key not in ccl_type:
                continue
            if isinstance(value, dict):
                entry_max = value.get('max_bytes') or max_bytes
                wait = value.get('wait', 0)
            else:
                entry_max = max_bytes
                wait = value
            if entry_max and message_bytes <= entry_max:
                return wait
            return 0
        return 0

    def compute_DD_in_Node(self, ccl_type, data_shape, bpe, decoding=False, duration=None):
        # Collective group size T:
        #   alltoall uses EP; AG/RS/AR use DP (fallback TP) when the parallel
        #   config is set (>1). Standalone op estimates (run_op without parallel
        #   config) fall back to the hardware default comm world (standard
        #   8-GPU node, overridable via link.comm_world), since traced c10d
        #   collectives always run over a multi-rank group.
        # Normalized matching so basic ops ('op::AllReduce') select the same
        # group-size rule as trace names ('c10d::allreduce_').
        ccl = self._normalize_ccl(ccl_type)
        if 'alltoall' in ccl:
            T = max(self._parallel.get('ep', 2), 2)
        elif 'allgather' in ccl or 'reduce_scatter' in ccl or 'allreduce' in ccl:
            T = max(self._parallel.get('dp', 1), self._parallel.get('tp', 1))
            if T <= 1:
                T = self._link.get('comm_world', 8)
            T = max(T, 2)
        else:
            T = 2
        link_type = 'D-D'
        ccl_type = ccl_type.replace('c10d::', '')
        return self.get_ccl_latency(ccl_type, self._link, data_shape, bpe, T, link_type, duration)

    def compute_2D(self, scale, op_shape, dtype, duration=None, dict_out=True):
        res = {}
        flops = scale
        if isinstance(op_shape, list):
            for shape in op_shape[0]:
                flops *= shape
            for shape in op_shape[1][:-1]:
                flops *= shape
        else:
            flops *= op_shape
        flops /= 1000000
        # res['flops'] = flops / 1000
        _d = duration if duration else self._efficiency['2D_fp16']
        res['f16'] = flops / self._compute['2D_fp16'] / _d
        if '2D_fp8' in self._compute and self._compute['2D_fp8'] != 0:
            _d = duration if duration else self._efficiency['2D_fp8']
            res['fp8']  = flops / self._compute['2D_fp8'] / _d
        res['base'] = res['fp8'] if dtype in ['fp8', 'int8', 'f8', 'i8'] and 'fp8' in res else res['f16']
        return res if dict_out and not duration else res['base']

    def is_fp8(self, dtype):
        return '2D_fp8' in self._compute and self._compute['2D_fp8'] != 0 and dtype in ['fp8', 'int8', 'f8', 'i8']

    def compute_1D(self, scale, op_shape, typ='1D', duration=None, dict_out=True):
        flops = scale
        if isinstance(op_shape, list):
            for shape in op_shape[0]:
                flops *= shape
        else:
            flops *= op_shape
        flops /= 1000000
        _d = duration if duration else self._efficiency[typ]
        res = {'base': flops / self._compute[typ] / _d}
        return res if dict_out and not duration else res['base']

    def compute_L3_BW(self, scale, op_shape, decoding, duration=None, op_type=None):
        io = scale
        if isinstance(op_shape, list):
            for shape in op_shape[0]:
                io *= shape
        else:
            io *= op_shape
        io /= 1000
        # GDN decode 效率面体积轴 (mt-01e7e393f88c ②): L3_bandwidth_s 配置为
        # anchors 表时, decode io 按 io 字节体积 log 轴分段线性插值
        # (_anchor_interp, 同 b3n2 face 纪律): 低于首锚回退 below_first 平坦
        # 值 (legacy — 小体积 decode 行零漂), 高于末锚 clamp 末值; 标量配置
        # 维持原平坦语义 (未配置 SKU 零漂)。io_pattern factor 口径与
        # __getitem__ 平坦/曲线分支一致 (插值结果 × factor)。
        # 体积轴仅作用于 op_type='1D' io-bound 串行族 (GDN 状态流 — 锚采于
        # P76 dprobe GDN 状态流体积): 2D GEMM 权重流 (dense mm decode 权重
        # 驻读) / FA KV 流各有独立校准面 (io_face / FA 效率), 维持 legacy
        # 平坦 L3_bandwidth_s — mok4l lm_head decode 行 (aten::mm ~1GB 权重
        # 流) 零漂 guard 实证 (mt-01e7e393f88c ③ guard check)。
        _s_raw = self._efficiency._efficiency.get('L3_bandwidth_s') if decoding else None
        if isinstance(_s_raw, dict) and _s_raw.get('anchors'):
            if op_type == '1D':
                _anchors = [(float(a), float(e)) for a, e in _s_raw['anchors']]
                _efficiency = self._anchor_interp(
                    _anchors, io * 1000.0,
                    below_first=float(_s_raw.get('below_first') or 0.75))
            else:
                _efficiency = float(_s_raw.get('below_first') or 0.75)
            if hasattr(self._efficiency, 'io_efficiency_factor'):
                _efficiency *= self._efficiency.io_efficiency_factor
        elif decoding and _s_raw is not None:
            _efficiency = self._efficiency['L3_bandwidth_s']
        else:
            _efficiency = self._efficiency['L3_bandwidth']
        _d = duration if duration else _efficiency
        latency = io / self._storage['L3_bandwidth'] / _d
        # L2 分段带 (mt-e0b09ed7a8cf, 由 op_theory_backfill._l2_scaled 全局化):
        # io_pattern=l2_resident 的 op (调用方经 run_op(..., l2_resident=True)
        # 显式声明 — 测量循环同缓冲驻留实证的族, 如 add 对称路径) 且工作集
        # ≤ L2 容量时, io 部分按 L3_flat/L2 带宽比缩放 (L2_bandwidth 为实测
        # 有效值; 0.8 = upper_bound flat 口径, 与原局部实现一致 — 保留曲线
        # efficiency 形状, 仅缩放幅度)。broadcast/strided 等惩罚 pattern 不
        # 套用 (factor≠1 即非 l2_resident); utilization 路径 (duration 给定)
        # 不套用; 未配置 L2_bandwidth 的 HW 维持纯 HBM 口径。默认 op 不声明
        # 即纯 HBM — 35 批全量对账实证: 无差别套用 (min 口径) 会把 241 行
        # 边缘 aligned (ratio 1.6-2.0, 实测偏慢) 推出带外 (l2_global_sweep)。
        l2_bw = self._storage.get('L2_bandwidth')
        l2_cap_kb = (self._storage.get('L2') or 0) * 1024
        pattern = getattr(self._efficiency, 'io_pattern', None)
        if (duration is None and l2_bw and l2_cap_kb
                and pattern == 'l2_resident' and 0 < io <= l2_cap_kb):
            hbm_flat = self._storage['L3_bandwidth'] * 0.8
            latency = latency * (hbm_flat / l2_bw)
        return latency

    def _gemm_underoccupancy_bias(self, op_type, data):
        """C12e 小 M 不满波 GEMM 加法项 (bias term)。

        decode 微批 (M ≤ gemm_bias.m_max) 的 dense GEMM tile-grid 不满一个
        wave (sm_count SM): 1-few CTA 串行流 K×tile_n 权重 + 流水线爬坡,
        实测延迟显著高于 roofline (mm[2,2048,64] H20 meas 4.7-5.1µs vs
        ub 1.74µs)。固定执行时间无法用 flops/io 效率因子表达, 记加法项:
            bias = bias_us × max(0, 1 − tiles/sms), tiles = ceil(N/tile_n)
        饱和 (tiles ≥ sms) / M > m_max / grouped ('E' 键, 归 C2 per-expert-M
        专项) 不加; utilization (duration) 路径不加。常量与锚点见
        device.yaml H20SXM compute.gemm_bias 注记; 未配置 HW 回退 0。
        """
        if op_type != '2D' or 'E' in data:
            return 0.0
        cfg = self._compute.get('gemm_bias')
        if not cfg:
            return 0.0
        m, n = data.get('M'), data.get('N')
        if not isinstance(m, int) or not isinstance(n, int) or m <= 0 or n <= 0:
            return 0.0
        if m > cfg.get('m_max', 0):
            return 0.0
        sms = self._compute.get('sm_count') or 0
        if sms <= 0:
            return 0.0
        tile_n = cfg.get('tile_n') or 256
        tiles = -(-n // tile_n)
        if tiles >= sms:
            return 0.0
        return cfg.get('bias_us', 0.0) * (1.0 - tiles / sms)

    def _serial_grid_gdn_us(self, op, data):
        """C11a-W (mt-f12dfc252dda, 2026-11-12): GDN chunk 族曲线模式结构域延迟 (µs)。

        device.yaml GCU400 `serial_grid_anchors` 实测锚 (C11a E-leg 200 case,
        runs/q36_c11a_serialgrid/q36_c11a_serialgrid_GCU410.json @62[3]) 的
        计算引擎直接消费 — 数值消费源头即本 wiring, 无展示端/补偿层参与:
          - kkt/rwu/chunk_o/cumsum: gdn_chunk_us per-chunk 常数 × NT
            (T512→16384 完全线性段; BC=16 前向替代串行链/小 grid 结构内含);
          - fwd_h: max(launch_floor_us, h checkpoint 写带宽项) — T 无关结构域
            (小 NT launch 地板 ~70µs, 大 NT h=(NT,H,V,K) 写 3.4TB/s 钉住);
          - decode (T=1): B × gdn_decode_us_per_seq 137.5µs/seq
            (sglang-sfla wrapper eager flavor op::GDN_RecurrentFwdEager,
            E-leg B1/2/4 B 线性斜率)。
        返回值为 kernel 侧结构域主体; exec 统一加 efficiency.launch (曲线模式
        GCU400 ≈4.76µs) — E-leg 常数为 T 线性段斜率/结构地板, launch 单列,
        与标准路径 max(compute,io)+launch+bias 同构 (C12e 先例)。NT=1 消费面
        (q36 对齐报告 T_eff=64 增量步) 依赖该项进入带内 (kkt 117.5+4.76 vs
        实测 198.9 → x 1.63)。
        门控: upper_bound=False (曲线模式) + serial_grid_anchors 已配置
        (仅 GCU400; GCU400PCIE/GCU500 未镜像维持现状); flat / 未配置 /
        op 不在族 / 形状不可解析 → None (回退标准 roofline+launch 路径)。
        utilization (duration) 路径不经此 (exec 早退)。
        """
        if self._efficiency.upper_bound:
            return None
        kernel = GDN_SERIAL_GRID_OPS.get(op)
        if kernel is None:
            return None
        anchors = (self._cfg or {}).get('serial_grid_anchors') or {}
        if not anchors:
            return None
        if not isinstance(data, dict):
            return None
        shape = data.get('shape')
        if not isinstance(shape, list) or not shape:
            return None

        def dims(idx):
            value = shape[idx] if len(shape) > idx else None
            return value if isinstance(value, list) and value else []

        if kernel == 'decode':
            t = data.get('T')
            b = data.get('B')
            if t is None or b is None:
                q = dims(0)
                b = q[-4] if len(q) >= 4 else (q[0] if q else 0)
                t = q[-3] if len(q) >= 4 else 1
            if not t or t != 1 or not b:
                return None
            per_seq = anchors.get('gdn_decode_us_per_seq')
            return float(b) * float(per_seq) if per_seq else None

        if kernel == 'fwd_h':
            nt, hv, k_dim, v_dim = (data.get('NT'), data.get('HV'),
                                    data.get('K'), data.get('V'))
            if nt is None or hv is None or k_dim is None or v_dim is None:
                k0, w, u = dims(0), dims(1), dims(2)
                t = k0[-3] if len(k0) >= 4 else (k0[0] if k0 else 0)
                hv = w[-2] if len(w) >= 3 else (k0[-2] if len(k0) >= 3 else 0)
                k_dim = k0[-1] if k0 else 0
                v_dim = u[-1] if len(u) >= 2 else k_dim
                nt = max(1, -(-t // 64)) if t else 1
            fwd = anchors.get('fwd_h') or {}
            floor = float(fwd.get('launch_floor_us') or 0.0)
            bw_tbs = float(fwd.get('h_write_bw_tbs') or 0.0)
            if not floor or not bw_tbs or not (nt and hv and k_dim and v_dim):
                return None
            h_bytes = nt * hv * k_dim * v_dim * 2        # h ckpt 写 (bf16)
            return max(floor, h_bytes / (bw_tbs * 1e6))

        chunk_us = (anchors.get('gdn_chunk_us') or {}).get(kernel)
        if not chunk_us:
            return None
        bt = 64                                          # fla chunk_size 源码钉死
        if kernel in ('kkt_solve', 'recompute_w_u'):
            k0 = dims(0)
            t = k0[-4] if len(k0) >= 4 else (k0[0] if k0 else 0)
            a = dims(3) if kernel == 'kkt_solve' else dims(5)
            if len(a) >= 2 and a[-1]:
                bt = a[-1]                                # A:<NxBxHxBT> 尾维=BT
        elif kernel == 'chunk_o':
            q, h = dims(0), dims(3)
            t = q[-3] if len(q) >= 4 else (q[0] if q else 0)
            if len(h) >= 5 and h[-4]:                     # h:<BxNTxHxKxV>
                return float(chunk_us) * h[-4]
        else:                                             # cumsum_scalar
            d0 = dims(0)
            t = d0[-3] if len(d0) >= 3 else (d0[0] if d0 else 0)
        if not t or t <= 0 or not bt:
            return None
        nt = max(1, -(-int(t) // int(bt)))
        return float(chunk_us) * nt

    def _fused_moe_b3n2_per_layer_us(self, op, data, dtype, per_layer):
        """per-layer e_act 逐层时长均值 (mt-07d8eb270e40 后继, 2026-11-22)。

        op res 时长语义 = 单层 (module 父级 ×num_layers 聚合), 故本方法
        返回逐层时长的算术均值 — 整网 = 均值 × MoE 层数 = Σ_l t_l。
        均值作用于逐层时长而非 e_act: io_face/tf_face 对 e_act 非线性,
        先平均 e_act 会高估效率/低估时长 (凹面 Jensen: mean(face(e)) ≤
        face(mean(e)))。字节/flops 记账 (res io/flops/params) 由 op 层
        均值标量承担 (线性守恒精确); w 系数 = (io − activation)/E_ACT
        反推自 op 自身记账, 零公式重复。无效条目 (非数值/≤0/w 系数≤0/
        单层曲线未配置) → None (回退标量路径零漂)。
        """
        e_mean = data.get('E_ACT')
        act_el = data.get('activation')
        io_el = data.get('io')
        try:
            e_mean = float(e_mean)
            act_el = float(act_el)
            io_el = float(io_el)
        except (TypeError, ValueError):
            return None
        if not (e_mean > 0 and io_el > 0):
            return None
        w_coef = (io_el - act_el) / e_mean
        if not (w_coef > 0):
            return None
        times = []
        for e_l in per_layer:
            try:
                e_l = float(e_l)
            except (TypeError, ValueError):
                return None
            if not (e_l > 0):
                return None
            d = dict(data)
            d['E_ACT'] = e_l
            d['io'] = act_el + w_coef * e_l
            d.pop('E_ACT_PER_LAYER', None)
            t = self._fused_moe_b3n2_us(op, d, dtype)
            if t is None:
                return None
            times.append(t)
        return sum(times) / float(len(times))

    def _fused_moe_b3n2_us(self, op, data, dtype='fp16'):
        """ms-e5d76e48 Phase2 (mt-cb8d67639321): sglang fused MoE (b3n2 族)
        per-expert-M 曲线降额 — C2 估计器回灌 theory 的唯一计算引擎。

        factory 对齐脚本 _b3n2_moe (mt-2fcd80c9eeec 定稿口径) 逐式迁移:
          m_e = max(1, rows/e_act); eff_io/eff_tf = grouped_gemm_b3n2_eff
          (device.yaml grouped_gemm_fp8_b3n2, 62/65 M_e 扫描定稿锚);
          lat_c = flops / (2D 峰 × eff_tf); lat_io = (w_el+act_el) × w_bpe
          / (L3 物理峰 × eff_io)。
        权重 bpe per-SKU per-dtype (mt-6bceba4940c2 腿②, 2026-11-16):
        bpe=2 是 4L bf16 trace (mok4l 栈实测 bf16) 的物理宽度 — C2 锚系
        在 bf16 trace 上拟合, bpe=2 对 bf16 路径保持物理; fp8 serve 权重
        实宽 1B, 旧硬编码 bpe=2 在 fp8 路径高估字节 2× (H20 TP1 serve
        bs16 理论 MoE busy 8.48ms > 实测整步 wall 7.94ms 物理不可能实证)。
        现按 device.yaml grouped_* 配置键 fp8_weight_bpe 派发: dtype=fp8 且
        SKU 已配置 fp8_weight_bpe 时用配置值 (H20SXM=1 自 2026-11-16;
        GCU400=1 自 2026-11-20 用户直令 H20 同口径刷新 — Excel bpe=2 契约
        解除, face 系 bf16 trace 物理面同曲线传递, 详见 device.yaml 注记),
        否则 2。ladder 验证: H20 TP1 bs1-512 全段 gate v2 10/10 ✅ (含波次
        样本外); GCU 侧 transfer 无 serve 级 ladder, 由 C2 sweep/C7T fp8
        kernel 物理面包络佐证 (形状散布 caveat 挂账)。
        L3 基准为物理峰值 storage.L3_bandwidth (非平坦探针 0.8×L3, 同
        hbm_bandwidth 口径)。返回 kernel busy 主体 (µs, 不含 launch 地板 —
        exec 统一 + efficiency['launch'] = C4 终裁 kernel busy floor)。
        门控: op 在 FUSED_MOE_B3N2_OPS + data 携带 b3n2 元数据 + SKU
        已配置 grouped_gemm_fp8_b3n2; 未配置/形状不可解析 → None (回退
        res 标准 roofline 路径, compute_pattern='dense' 已禁 0.28 训练
        grouped 因子误挂 decode — C2 契约)。
        """
        if op not in FUSED_MOE_B3N2_OPS or not isinstance(data, dict):
            return None
        rows = data.get('ROWS')
        e_act = data.get('E_ACT')
        flops = data.get('flops')
        io_el = data.get('io')
        if not (rows and e_act and flops and io_el):
            return None
        # per-layer 优先 (mt-07d8eb270e40 后继): data 携带逐层 e_act 分布
        # (op res['E_ACT_PER_LAYER'], q36-35b 模型模板 feature 默认层注入)
        # 时逐层代换 E_ACT/io 过同一曲线求时长均值; 未携带/无效 → 标量
        # 路径零漂。
        _per_layer = data.get('E_ACT_PER_LAYER')
        if isinstance(_per_layer, list) and _per_layer:
            return self._fused_moe_b3n2_per_layer_us(op, data, dtype, _per_layer)
        # q35rl bf16 补面 (2026-11-16): face cfg 键按 op 派发; bf16 op →
        # grouped_gemm_bf16 (GCU400 现状锚), 未配置 SKU 回退标准 roofline。
        cfg_key = FUSED_MOE_FACE_CFG.get(op, 'grouped_gemm_fp8_b3n2')
        if not (self._cfg or {}).get(cfg_key):
            return None
        m_e = max(1.0, float(rows) / float(e_act)) if e_act else 1.0
        # C16 接线 (M1a-3): io_face 权重流效率按 e_act 多组并发轴 (低于
        # 首锚回退 m_e legacy 轴, grouped_gemm_b3n2_eff 内门控)。
        eff_io = self.grouped_gemm_b3n2_eff('io_face', m_e, e_act=e_act,
                                            cfg_key=cfg_key)
        peak = self._compute.get('2D_fp8' if dtype == 'fp8' else '2D_fp16')
        lat_c = 0.0
        if peak:
            # M2 per-stage 拆分 (mt-9903443582f9): 合并 flavor data 携带
            # K=hidden/N=MF 时按 w13 (K,2MF) / w2 (MF,K) 两段各取 per-shape
            # tf 效率求和 — 无 per-shape 锚时两段 eff 同值, 和 ≡ 合并
            # flops/(peak×eff) 零漂移 (H20 tf 未配置 → 1.0 同守恒);
            # stage2 (512,2048) 走 tf_face_shapes Excel 定标锚。
            k_dim = data.get('K')
            mf_dim = data.get('N')
            if k_dim and mf_dim and float(k_dim) > 0 and float(mf_dim) > 0:
                fl_s1 = 2.0 * float(rows) * float(k_dim) * (2.0 * float(mf_dim))
                fl_s2 = 2.0 * float(rows) * float(mf_dim) * float(k_dim)
                tot = fl_s1 + fl_s2
                scale = float(flops) / tot if tot > 0 else 1.0
                eff_s1 = self.grouped_gemm_b3n2_eff(
                    'tf_face', m_e, shape=(k_dim, 2 * mf_dim), cfg_key=cfg_key)
                eff_s2 = self.grouped_gemm_b3n2_eff(
                    'tf_face', m_e, shape=(mf_dim, k_dim), cfg_key=cfg_key)
                lat_c = (fl_s1 * scale / eff_s1 + fl_s2 * scale / eff_s2) \
                    / (float(peak) * 1e12) * 1e6
            else:
                eff_tf = self.grouped_gemm_b3n2_eff('tf_face', m_e,
                                                    cfg_key=cfg_key)
                lat_c = float(flops) / (float(peak) * 1e12 * eff_tf) * 1e6
        bw = self.hbm_bandwidth()
        lat_io = 0.0
        if bw:
            w_bpe = 2
            if dtype == 'fp8':
                face_cfg = (self._cfg or {}).get(cfg_key) or {}
                w_bpe = int(face_cfg.get('fp8_weight_bpe') or 2)
            lat_io = float(io_el) * w_bpe / (bw * 1e9 * eff_io) * 1e6
        return max(lat_c, lat_io)

    def exec(self, op, op_type, data, dtype='fp16', decoding=False, duration=None):
        latency_compute = 0
        latency_io = 0
        self._efficiency.set(op_type, data, self.bpe(dtype))
        if dtype in data and data['dtype']:
            dtype = data['dtype']
        if not duration is None:
            duration -= self._efficiency['launch']
            if duration <= 0:
                duration = 0.1
        if data.get('flops'):
            latency_compute = self.compute(op, op_type, data['flops'], dtype, scale=1, duration=duration, dict_out=False)
        if data.get('io'):
            latency_io = self.get_io(op, op_type, data['io'], self.bpe(dtype), decoding, duration)
        if not duration is None:
            if not isinstance(latency_compute, dict) and latency_compute > 1000:
                latency_compute = 100
            if not isinstance(latency_io, dict) and latency_io > 1000:
                latency_io = 100
            if isinstance(latency_compute, dict):
                latency_compute['sfu_scale'] = self._compute['1D'] / self._compute['SFU']
            return {'flops_utilization': latency_compute, 'io_utilization': latency_io}
        bias = self._gemm_underoccupancy_bias(op_type, data)
        # serial_grid=False per-call 旁路 (q35rl bf16 vllm bulk 形态):
        # 见 base.py OpManager 注记; 默认路径零漂移。
        serial = None if data.get('serial_grid') is False else self._serial_grid_gdn_us(op, data)
        if serial is not None:
            # C11a-W: 结构域主体 + launch (E-leg 常数为 T 线性段斜率/结构地板,
            # launch 单列; 与标准路径 max(compute,io)+launch+bias 同构)。
            return serial + self._efficiency['launch']
        moe = self._fused_moe_b3n2_us(op, data, dtype)
        if moe is not None:
            # ms-e5d76e48 Phase2: b3n2 曲线主体 + kernel busy floor (C4 终裁
            # 口径 — launch=busy 地板; 不叠加 C12e 小 M bias, 降额由曲线独占)。
            return moe + self._efficiency['launch']
        return max(latency_compute, latency_io) + self._efficiency['launch'] + bias

    @staticmethod
    def bpe(dtype):
        if dtype in ['fp16', 'bf16', 'f16']:
            bpe = 2
        elif dtype in ['fp8', 'int8', 'f8', 'i8']:
            bpe = 1
        elif dtype in ['fp32', 'f32', 'i32']:
            bpe = 4
        elif dtype in ['int64', 'i64']:
            bpe = 8
        return bpe

    def get_io(self, op, op_type, op_shape, bpe, decoding, duration=None):
        if op_type == 'Comm':
            return self.compute_DD_in_Node(op, op_shape, bpe, decoding, duration)
        else:
            return self.compute_L3_BW(bpe, op_shape, decoding, duration, op_type=op_type)

    def compute(self, op, op_type, op_shape, dtype, scale=1, duration=None, dict_out=True):
        if op_type == 'FA':
            if isinstance(scale, list):
                print('Err, FA not support directly compute')
                exit()
            elif isinstance(op_shape, list):
                print('Err, FA not support directly compute')
                exit()
            elif isinstance(op_shape, dict):
                res = {}
                for run_type in op_shape:
                    this_run_scale = scale
                    if not duration:
                        if run_type == '2D':
                            if self.is_fp8(dtype):
                                this_run_scale *= 1 / self._efficiency['FA_fp16']
                            else:
                                this_run_scale *= 1 / self._efficiency['FA_fp16']
                        else:
                            this_run_scale *= 1 / self._efficiency['FA_1D']
                    _shape = sum(op_shape[run_type])
                    res[run_type] = self.compute(op, run_type, _shape, dtype, this_run_scale, duration, dict_out=False)
                if duration:
                    # return {'2D': res['2D'], '1D&SFU': res['1D'] + res['SFU']}
                    return res
                split_list = []
                split_list.append(max(res['2D'], res['1D'] + res['SFU']))
                if self._efficiency['FA_parallel'] > 1:
                    split_list.append(max(res['2D'] + res['1D'], res['SFU']))
                    split_list.append(max(res['2D'] + res['SFU'], res['1D']))
                if self._efficiency['FA_parallel'] > 2:
                    split_list.append(max(res['2D'], res['1D'], res['SFU']))
                res = {'base': min(split_list)}
                return res if dict_out else res['base']
            print('Err, FA not support this shape input')
            exit()
        elif op_type == '2D':
            if dtype in ['fp8', 'f8'] and self._compute.get('per_group_fp8_by_sw'):
                res1D = self.compute_1D(scale, op_shape/128, '1D', duration, dict_out=dict_out)
                res2D = self.compute_2D(scale, op_shape, dtype, duration, dict_out=dict_out)
                return res1D + res2D
            return self.compute_2D(scale, op_shape, dtype, duration, dict_out=dict_out)
        elif op_type in ['1D', 'RNG', 'SFU']:
            if isinstance(op_shape, dict):
                res = {}
                for run_type in op_shape:
                    _shape = sum(op_shape[run_type])
                    res[run_type] = self.compute(op, run_type, _shape, dtype, scale, duration, dict_out=False)
                latency = sum(res.values())
                if not duration:
                    res['base'] = latency
                # else:
                #     base = '&'.join(res.keys())
                #     res = {base: latency}
                return res if dict_out or duration else res['base']
            else:
                return self.compute_1D(scale, op_shape, op_type, duration, dict_out=dict_out)
        else:
            return {}

    def calibration(self, method, case, x_data, y_data, calibration):
        return self._efficiency.calibration(method, case, x_data, y_data, calibration)

    def verification(self, method, case, x_data, y_data, calibration):
        return self._efficiency.verification(method, case, x_data, y_data, calibration)

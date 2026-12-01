import numpy as np
from scipy.optimize import curve_fit
import math


# 定义非对称 S 型曲线函数
def asymmetric_sigmoid(x, max, grad, middle):
    # launch time: min
    # middle efficiency: middle
    # grad: grad
    # max efficiency: max
    return max / (1.0 + np.exp(-grad * (x - middle))) + 1

def default_func(x, launch):
    return launch

CURVE = {
    "asymmetric_sigmoid": asymmetric_sigmoid,
    "std": default_func,
}


class Efficiency():
    def __init__(self, cfg, efficiency_cfg, extra_cfg) -> None:
        self._efficiency = {'2D_fp16': 0.9,
                           'Batch_Dot_fp16': 0.9,
                           'FA_fp16': 0.7,
                           'FA_1D': 0.6,
                           'FA_parallel': 1,
                           '2D_fp8': 0.9,
                           '1D': 0.9,
                           'launch': 2,
                           'L3': 0.9,
                           'L3_bandwidth': 0.8,
                           'D-D': 0.8,
                           'North_bandwidth': 0.6}
        self.popt = efficiency_cfg if efficiency_cfg else {}
        self.popt.update(extra_cfg)
        if cfg.get('efficiency'):
            for k, v in cfg['efficiency'].items():
                self._efficiency[k] = v
        self._efficiency['SFU'] = self._efficiency['1D']
        self.popt_default = {'2D': {'asymmetric_sigmoid': [90, 1.2, 21]},
                             'base': {'asymmetric_sigmoid': [90, 1.2, 13]}}
        self.upper_bound = True
        self._pattern_factors = cfg.get('io_pattern_factors', {}) if cfg else {}
        self._compute_pattern_factors = cfg.get('compute_pattern_factors', {}) if cfg else {}
        self.op_type = ''
        self.data = ''
        self.bpe = 1

    def __getitem__(self, key):
        if not self.upper_bound:
            if key in ['L3_bandwidth', 'L3_bandwidth_s', 'North_bandwidth', 'D-D', 'H-D']:
                eff = self.get_efficiency(key, method='asymmetric_sigmoid', type='io', scale=self.bpe)
                return eff * self.io_efficiency_factor
            if key in ['2D_fp16', '2D_fp8']:
                eff = self.get_efficiency(key, method='asymmetric_sigmoid', type='flops')
                return eff * getattr(self, 'compute_efficiency_factor', 1.0)
            if key == 'launch':
                return self.get_efficiency(key, method='std')
            if key in self.popt:
                eff = self.get_efficiency(key, method='asymmetric_sigmoid', type='io', scale=self.bpe)
                return eff * self.io_efficiency_factor
        if key in self._efficiency:
            base = self._efficiency[key]
            # Apply io_pattern factor for IO-related keys even in upper_bound mode
            if key in ['L3_bandwidth', 'L3_bandwidth_s', 'North_bandwidth', 'D-D', 'H-D'] and hasattr(self, 'io_efficiency_factor'):
                return base * self.io_efficiency_factor
            # Apply compute_pattern factor for compute keys even in upper_bound
            # mode — mt-8dc1328a4010: 扩至 1D/SFU/RNG (op::IdxAtomicPut 原子加
            # 延迟项 flops=10000 经 GCU400 atomic_add 3.0 折算, ALIAS ub=True
            # 平坦口径; 无 pattern 的 op 默认因子 1.0 不受影响)。curve 分支
            # 的 1D 键维持原 io_factor 口径不动 (ge/lerp/layernorm 族 1D
            # flops 历史上吃 io_pattern 因子, 属既有校准, 不可改)。
            if key in ['2D_fp16', '2D_fp8', '1D', 'SFU', 'RNG'] and hasattr(self, 'compute_efficiency_factor'):
                return base * self.compute_efficiency_factor
            return base

    def __setitem__(self, key, value):
        if key in self._efficiency:
            self._efficiency[key] = value

    def set(self, op_type, data, bpe):
        self.op_type = op_type
        self.data = data
        self.bpe = bpe
        # io_efficiency_factor: per-op memory access pattern multiplier for L3_bandwidth efficiency.
        # Accounts for non-contiguous access patterns (strided, gather-scatter) that prevent
        # saturating peak HBM bandwidth.
        # `op_type` here is the performance model type ('1D', '2D', 'FA', 'Comm', etc.).
        # `data` may contain 'io_pattern' key set by the op model for pattern-specific ops.
        io_pattern = data.get('io_pattern', 'contiguous') if isinstance(data, dict) else 'contiguous'
        self.io_pattern = io_pattern
        self.io_efficiency_factor = self._io_pattern_factor(io_pattern, self._pattern_factors)
        # compute_efficiency_factor: per-op compute pattern multiplier for 2D_fp16/2D_fp8
        # efficiency. Accounts for GEMM regimes where the dense-GEMM efficiency curve
        # does not apply, e.g. MoE grouped GEMM (many tiny per-expert GEMMs launched as
        # multiple small kernels; multi-stream serialization + launch/sync gaps).
        # `data` may contain 'compute_pattern' key set by the op model (gemm.py GroupMM).
        compute_pattern = data.get('compute_pattern', 'dense') if isinstance(data, dict) else 'dense'
        self.compute_efficiency_factor = self._compute_pattern_factor(
            compute_pattern, self._compute_pattern_factors)

    @staticmethod
    def _io_pattern_factor(pattern, pattern_factors=None):
        """Return IO efficiency multiplier based on memory access pattern.

        Memory access patterns and their impact on achievable HBM bandwidth:

        - 'contiguous' (default): sequential access, near-peak BW achievable (factor=1.0)
          Used by: GEMM, elementwise ops (add, mul, silu), RMSNorm, etc.

        - 'strided': non-contiguous element access with fixed stride (e.g. RoPE rotates
          every other element, MLA RoPE applies to trailing dims only).
          Achieves ~15% of contiguous BW efficiency on HBM-bound GPUs like H20
          (4TB/s peak but strided access limits actual throughput).
          Used by: op::Rope, te::fused_rope_forward/backward

        - 'gather_scatter': irregular indexed access (e.g. embedding lookup, MoE permute).
          Achieves ~30% of contiguous BW efficiency.
          Used by: op::EmbeddingFwd/Bwd, te_moe::permute/unpermute

        - 'scatter': row-indirect scatter-WRITE with contiguous reads (e.g. MoE
          permute token dispatch: each token's row is written to topk
          expert-sorted destination rows via row_id_map). Writes are
          fire-and-forget (write buffering, no exposed latency) and
          destination rows are expert-grouped (row-block coalescing), so the
          achievable BW sits between gather_scatter and contiguous —
          ~30-47% of contiguous efficiency (HW-dependent).
          Used by: op::MoEPermute (te_moe::permute_mask_map_fwd).
          H20SXM calibrated 0.47 (write-side 1.47TB/s vs unpermute gather
          0.71TB/s, same 153MB traffic); GCU400 shows no write-side advantage
          → default 0.3 (gather-like).

        - 'broadcast': broadcast TensorIterator path (add/mul with a size-1
          dim expanded) — index math instead of vectorized loads, effective
          BW ~0.33-0.44× of a contiguous stream (H20SXM calibrated 0.4 from
          [4096,1,1,4096]+[4096,1,4,4096] 403MB/304.5µs = 1.32TB/s and
          [15324,1,1152]+[1152] row-broadcast 1.44TB/s, mt-ff52cb0564c4).
          Used by: op::AddBcast (backfill routes broadcast-detected add/mul
          rows here; symmetric non-broadcast adds keep contiguous).
        - 'reduction': read-only reduction kernel with no write stream (e.g.
          multi_tensor L2-norm: per-element load + square-accumulate, block
          reduce epilogue, negligible output). Per-thread memory-level
          parallelism is limited (one outstanding vectorized load per loop
          iter, dependent accumulate chains), so achievable read BW is below
          a balanced contiguous stream: ~69% of contiguous efficiency.
          Used by: op::L2Norm (te::multi_tensor_l2norm grad-norm clip).
          H20SXM calibrated 0.69 (L4E128 N=346226080: 1.385GB fp32 read in
          633.1µs = 2.26TB/s = 56% of 4TB/s peak vs 0.8 contiguous model;
          mixed read+write multi_tensor adam reaches 73% for contrast, kb
          E-KRN-135); uncalibrated HWs default to the same value.

        The factor is hardware-dependent — H100 PCIe (2TB/s HBM) is less affected
        by strided access than H20 (4TB/s HBM) because the lower peak BW means
        the kernel is more compute/launch-bound. Per-GPU factors can be set in
        device.yaml via `io_pattern_factors` config section.
        """
        default_factors = {
            'contiguous': 1.0,
            'strided': 0.15,
            'gather_scatter': 0.3,
            'scatter': 0.3,
            'broadcast': 0.4,
            'reduction': 0.69,
            # mt-8dc1328a4010 (op-analyze r2): mean(dim=-1) 于 size-1 尾维 =
            # 恒等 copy 路径 (op::MeanCopy) — keepdim copy kernel 有效带宽
            # ~0.875TB/s@H20HGX141 / ~0.97TB/s@GCU400 (1462272x3584 行
            # 23983.67/21516.57µs 双锚点), 对各 HW 曲线隐含 4.9/5.6TB/s
            # derate ≈ 0.18。显式 io_pattern_factors 表的 HW 需各自补键
            # (缺键回退 1.0)。
            'mean_copy': 0.18,
            # mt-8dc1328a4010 (op-analyze r2) G4 索引驱动流量批 (裁决①):
            # cat 3-D last-dim 1.443-1.475TB/s (t-43f5d9663730, 96G/141G
            # 复现) / 4-D 窄行 0.956TB/s; index_put 散布写 0.575TB/s
            # (t-130a4783c0bc); embedding gather+聚合写 2.06-2.08TB/s
            # (t-80792d0aad3d) — 相对 ub flat ~3.8TB/s 基。
            'cat_dimlast': 0.385,
            'cat_narrow': 0.261,
            'idx_scatter': 0.151,
            'embed_gather': 0.545,
            # 轮五簇② (mt-4d1606146cce): embedding_dense_backward 稠密
            # grad_weight [V,H] 全量写 + grad 聚合读 — 写主导流 (V=75968-
            # 248320 行) 实测有效 0.76-2.26TB/s vs 模型带宽 ~3.2TB/s (H20),
            # 69 行取证中位 ≈ 0.4; gather_scatter 0.3 低估写流 (0.44x 出
            # 带), embed_gather 0.545 高估大 V 行 (2.1x)。散列原子竞争行
            # (V=2304 小词表, 61k token 竞争) 0.23-0.47TB/s 仍出带 — 真实
            # 低效归 residual。
            'embed_dense_bwd': 0.4,
            # mt-8dc1328a4010 (op-analyze r2) G7: normalize(p=2) = norm+
            # clamp+div 3-kernel 2-full-pass (t-3e5d2a2d537e: 单 pass proxy
            # 低估 3.2-5.3x, fwd 实测有效带宽 ~0.86-1.35TB/s 随规模爬升,
            # bwd = 1.42-1.51×fwd) → io=4N × 本因子。
            'norm_multi': 0.35,
            # mt-8dc1328a4010 (op-analyze r2) G7: softmax 非内维 strided
            # 归约 (t-aa7753cb9a3e: dim=1 @ [1024,128,128,1] 有效带宽
            # 12-20% peak, fwd 237.84/bwd 244/fwd_bwd 506 三锚) × 0.12。
            'softmax_strided': 0.12,
        }
        if pattern_factors:
            # mt-8dc1328a4010: 显式表按键优先, 缺键回退默认表 (原缺键回 1.0
            # 的陷阱 — 单键覆盖 hw (GCU400 norm_multi 0.044) 不再丢失其余
            # 默认键)。
            if pattern in pattern_factors:
                return pattern_factors[pattern]
        return default_factors.get(pattern, 1.0)

    @staticmethod
    def _compute_pattern_factor(pattern, pattern_factors=None):
        """Return 2D compute efficiency multiplier based on the GEMM execution pattern.

        Compute patterns and their impact on achievable 2D (tensor core) efficiency:

        - 'dense' (default): single large GEMM, the calibrated 2D efficiency curve
          (or per-HW flat upper-bound override) applies unchanged.
          Used by: op::MM, te::generic_gemm, aten::mm/bmm, etc.

        - 'grouped_gemm': MoE grouped GEMM with many experts and tiny per-expert M
          (E > 64, per-expert M < 512). The runtime (e.g. GCU TEGroupedMLP
          multi-stream cublas path) launches one GEMM as several small kernels
          (8+ kernels per call across 4 streams); per-expert GEMMs are too small
          to saturate tensor cores, streams serialize, and per-kernel launch/sync
          gaps add up. Effective throughput is a small fraction of dense GEMM.
          Used by: op::GroupMM / te::te_general_grouped_gemm (gemm.py sets the
          pattern only in the small-M many-expert regime).

        The factor is hardware-dependent — it is calibrated per GPU in device.yaml
        via the `compute_pattern_factors` config section (e.g. GCU400
        grouped_gemm: 0.28, from measured TEGroupedMLP fwd 2236.4µs vs dense
        model 632.7µs). Hardware without the override keeps dense efficiency.
        """
        default_factors = {
            'dense': 1.0,
        }
        if pattern_factors:
            return pattern_factors.get(pattern, 1.0)
        return default_factors.get(pattern, 1.0)

    def get_popt(self, key, method):
        default = 'base'
        for cls in self.popt_default:
            if cls in key:
                default = cls
                break
        return self.popt[key][method] if key in self.popt else self.popt_default[default][method]

    def calibration(self, method, case, x_data, y_data, calibration):
        # 拟合曲线 color='red'
        popt_default = self.get_popt(calibration, method)
        # 拟合曲线
        popt, pcov = curve_fit(CURVE[method],
                                x_data,
                                y_data,
                                p0=popt_default, maxfev=50000)
        y_line = CURVE[method](x_data, *popt)

        # 打印拟合参数
        # print("拟合参数:", case, popt)
        return popt, y_line

    def verification(self, method, case, x_data, y_data, calibration):
        # 拟合曲线 color='yellow'
        popt_default = self.get_popt(calibration, method)
        y_line = CURVE[method](x_data, *popt_default)

        return self.popt[calibration][method], y_line

    def get_efficiency(self, key, method, type='flops', scale=1):
        efficiency_scale = 1
        if key in ['launch']:
            data = 0
        elif isinstance(self.data[type], dict):
            # For dict-type flops (e.g. FA: {'2D': [...], '1D': [...], 'SFU': [...]}),
            # use the total flops (2D_flops) if available for efficiency scaling,
            # otherwise fall back to the sum of the '2D' component.
            if '2D_flops' in self.data and self.data['2D_flops'] > 0:
                data = self.data['2D_flops'] * scale
            else:
                data = sum(self.data[type].get('2D', [0])) * scale
        else:
            if '2D' in key and 'B' in self.data and self.data['B'] > 1:
                efficiency_scale = self._efficiency['Batch_Dot_fp16'] / self._efficiency['2D_fp16']
            data = self.data[type] * scale
        if key in self.popt and method in self.popt[key]:
            x_data = math.log(data) if data > 0 else 0
            efficiency = CURVE[method](x_data, *self.popt[key][method])
            if key in ['launch']:
                return efficiency
            if efficiency < 5:
                efficiency = 5.0
            return efficiency / 100 * efficiency_scale
        return self._efficiency[key]

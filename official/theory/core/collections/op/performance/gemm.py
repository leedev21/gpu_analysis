from theory.core.common.op import Op as OpBase
from .base import register_op

@register_op('2D')
class Op(OpBase):
    def __init__(self, name):
        super().__init__(name)

    def get_mkn(self, shape):
        bs_is_1 = False
        res = {'m': -1, 'k': -1, 'n': -1, 'b': 1, 'bias': 0}
        if isinstance(shape, list):
            if isinstance(shape[0], list):
                if len(shape[0]) > 2:
                    for i in range(len(shape[0]) - 2):
                        res['b'] *= shape[0][i]
                t_list = {}
                if len(shape) > 2:
                    for i in range(3):
                        for j in range(1, 3):
                            if len(shape[i]) >= j:
                                if shape[i][-j] not in t_list:
                                    t_list[shape[i][-j]] = ''
                                t_list[shape[i][-j]] += str(i)
                    for a in t_list:
                        if t_list[a] == '02':
                            res['m'] = a
                        if t_list[a] == '01':
                            res['k'] = a
                        if t_list[a] == '12':
                            res['n'] = a
                        if t_list[a] == '0012' or t_list[a] == '0122':
                            if res['m'] == -1:
                                res['m'] = a
                            if res['k'] == -1:
                                res['k'] = a
                            if res['n'] == -1:
                                res['n'] = a
                    if len(shape) == 4:
                        res['bias'] = shape[-1]
                else:
                    res['m'] = shape[0][-2]
                    res['k'] = shape[0][-1]
                    res['n'] = shape[1][-1]
            else:
                if len(shape) == 5:
                    res['per_group'] = shape[-1]
                    shape = shape[:-1]
                if len(shape) >= 4:
                    res['b'] = shape[0]
                    if res['b'] == 1:
                        bs_is_1 = True
                res['m'] = shape[-3]
                res['k'] = shape[-2]
                res['n'] = shape[-1]
        return res, bs_is_1

    def run(self, shape, **kwargs):
        data, bs_is_1 = self.get_mkn(shape)
        flops_fwd = self.gemm_flops(data['m'], data['k'], data['n'], data['b'], data.get('per_group'))
        if bs_is_1:
            shape = shape[1:]
        res = {
            'op_type': '2D',
            'M': self._int(data['m']),
            'K': self._int(data['k']),
            'N': self._int(data['n']),
            'shape': self._int(shape),
            'flops': flops_fwd,
            '2D_flops': flops_fwd,
            'flops_fwd_bwd': 3 * flops_fwd,
            'io': self.get_io(data['m'], data['k'], data['n'], data['b']),
            'params': self.get_weight(data['m'], data['k'], data['n']),
            'activation': self.get_activation(data['m'], data['k'], data['n']),
        }
        if data['b'] != -1 and data['b'] != 1:
            res['B'] = data['b']
        return res

    def __call__(self, shape, **kwargs):
        return self.run(shape, **kwargs)

    @staticmethod
    def gemm_flops(m, k, n, b=1, per_group=-1):
        # 𝐴𝑚×𝑘 ×𝑋𝑘×𝑛 matrix multiplication requires 2𝑚 ×𝑘 ×𝑛 FLOPs
        if per_group and per_group > 1:
            return 2 * m * k * n * b
        else:
            return 2 * m * k * n * b

    @staticmethod
    def get_io(m, k, n, b=1):
        io = 0
        io += b * m * k
        io += b * k * n
        io += b * m * n
        return io

    @staticmethod
    def get_weight(m, k, n):
        return k * n

    @staticmethod
    def get_activation(m, k, n):
        return m * n


def _te_mat_2d(tensor):
    """TE trace tensor shape → 2-D (rows, cols) storage view.

    TE GEMM operands appear as 2-D matrices or ``[N, 1, K]`` / ``[N, 1, B, K]``
    storage views of a contiguous row-major 2-D tensor: drop unit dims, then
    flatten the remaining leading dims into rows. Returns None for 1-D
    (workspace / empty) tensors.
    """
    if not isinstance(tensor, (list, tuple)):
        return None
    dims = [d for d in tensor if d != 1]
    if len(dims) > 2:
        rows = 1
        for dim in dims[:-1]:
            rows *= dim
        return (rows, dims[-1])
    if len(dims) == 2:
        return (dims[0], dims[1])
    return None


@register_op('te::generic_gemm')
class TeGenericGemm(Op):
    """TE generic GEMM (nvte_cublas_gemm) from trace tensor layout.

    Trace tensors: A (arg 0) and B (arg 2) as 2-D storage views, output D.
    The GEMM orientation is resolved from the shared (contraction) dim:
    fwd with B [N, K], transa layout (A/B share the row dim), or wgrad with
    dY [N, M]. FLOPs/io are symmetric in M/N, so only the contraction dim
    must be identified; an optional third tensor (output D, shape [N, M] or
    [N, K]) disambiguates the square cases.
    """

    def __init__(self):
        super().__init__('te::generic_gemm')

    @staticmethod
    def _mkn(shape):
        mats = [m for m in (_te_mat_2d(t) for t in shape) if m]
        if len(mats) < 2:
            return None
        a, b = mats[0], mats[1]
        out = mats[2] if len(mats) >= 3 else None
        cands = []
        if a[1] == b[1]:
            cands.append((a[0], a[1], b[0]))
        if a[0] == b[0]:
            cands.append((a[1], a[0], b[1]))
        if a[0] == b[1]:
            cands.append((a[0], a[1], b[0]))
        if not cands:
            return None
        if out is not None:
            for m, k, n in cands:
                if out == (n, m) or out == (n, k):
                    return m, k, n
        return cands[0]

    def __call__(self, shape, **kwargs):
        mkn = self._mkn(shape)
        if mkn is None:
            return self.run(shape, **kwargs)
        m, k, n = mkn
        return self.run([[m, k], [k, n]], **kwargs)


@register_op('aten::baddbmm')
class Baddbmm(Op):
    def __init__(self):
        super(Baddbmm, self).__init__('aten::baddbmm')

    def __call__(self, shape, **kwargs):
        return self.run(shape[1:], **kwargs)


@register_op('op::GroupMM')
class GroupMM(Op):
    """Grouped GEMM: E independent (M, K) @ (K, N) -> (M, N) matmuls.

    Shape is [A_shape, B_shape, D_shape] where each is 3-D (E, M, K) etc.
    Falls back to summing per-expert flops/io if E > 1, or to a single MM if E == 1.
    """

    def __init__(self):
        super(GroupMM, self).__init__('op::GroupMM')

    def get_group_mkn(self, shape):
        """Extract E, M, K, N from 3-D grouped GEMM shapes."""
        res = {'e': 1, 'm': -1, 'k': -1, 'n': -1}
        if isinstance(shape, list) and len(shape) >= 2:
            a = shape[0] if isinstance(shape[0], list) else [shape[0]]
            b = shape[1] if isinstance(shape[1], list) else [shape[1]]
            # A: (E, M, K) or (E, K, M) — use last two dims
            if len(a) >= 3:
                res['e'] = a[0]
            if len(a) >= 2 and len(b) >= 2:
                # Match K: common dim between A and B
                a_last2 = a[-2:]
                b_last2 = b[-2:]
                if a_last2[-1] == b_last2[0]:
                    # A:(...,M,K) B:(K,N) → M=a_last2[-2], K=a_last2[-1], N=b_last2[-1]
                    res['m'] = a_last2[-2]
                    res['k'] = a_last2[-1]
                    res['n'] = b_last2[-1]
                elif a_last2[-1] == b_last2[-1]:
                    # A:(...,K,M) B:(N,K) → M=a_last2[-1], K=a_last2[-2], N=b_last2[0]
                    res['m'] = a_last2[-1]
                    res['k'] = a_last2[-2]
                    res['n'] = b_last2[0]
                elif a_last2[-2] == b_last2[0]:
                    # A:(M,K) B:(K,N) → standard
                    res['m'] = a_last2[-2]
                    res['k'] = a_last2[-1]
                    res['n'] = b_last2[-1]
        return res

    @staticmethod
    def _grouped_gemm_pattern(e, m_per_expert):
        """Compute pattern for grouped GEMM efficiency factoring.

        'grouped_gemm' marks the MoE small-M many-expert regime (E > 64 experts,
        per-expert M < 512 tokens): the runtime launches the grouped GEMM as many
        small kernels (GCU TEGroupedMLP: 8 matmul400 kernels per call over 4
        streams), whose per-expert GEMMs run at a fraction of dense-GEMM
        efficiency (see Efficiency._compute_pattern_factor). Larger per-expert M
        (or few experts) behaves closer to dense GEMM and keeps factor 1.0.

        'grouped_gemm_ep' (calib_round3, t-ed265ccbe870) marks the EP-local
        regime (1 < E <= 64, per-expert M >= 512): expert-parallel MoE sharding
        concentrates few experts per rank with large per-expert M (qwen3.5-35b
        EP8: 16 experts/rank, M~2048). Each expert still runs as an independent
        cublas kernel with dynamic M — tile-quantized non-square grids (77-136
        CTA on 78 SMs → 2-wave tail idle) keep per-expert GEMMs at ~45-65% of
        the dense efficiency curve (H20 nvjet tst/tss anchors, see
        device.yaml compute_pattern_factors).
        """
        if e > 64 and 0 < m_per_expert < 512:
            return 'grouped_gemm'
        if 1 < e <= 64 and m_per_expert >= 512:
            return 'grouped_gemm_ep'
        return 'dense'

    def __call__(self, shape, **kwargs):
        data = self.get_group_mkn(shape)
        e = data['e'] if data['e'] > 0 else 1
        m, k, n = data['m'], data['k'], data['n']
        flops_fwd = self.gemm_flops(m, k, n, e)
        res = {
            'op_type': '2D',
            'M': self._int(m),
            'K': self._int(k),
            'N': self._int(n),
            'E': self._int(e),
            'shape': self._int(shape),
            'flops': flops_fwd,
            '2D_flops': flops_fwd,
            'flops_fwd_bwd': 3 * flops_fwd,
            'io': self.get_io(m, k, n, e),
            'params': self.get_weight(m, k, n) * e,
            'activation': self.get_activation(m, k, n) * e,
            'compute_pattern': self._grouped_gemm_pattern(e, m),
        }
        return res


@register_op('op::MMExpert')
class MMExpert(Op):
    """Per-expert GEMM inside a MoE grouped-GEMM window (EP-local view).

    Same GEMM semantics as op::MM (the '2D' class) but tagged with the
    'grouped_gemm_ep' compute pattern: the trace row is one expert's GEMM
    inside a _GroupedLinear window (qwen3.5-35b EP8: 16 experts/rank,
    per-expert M~2048, dynamic M sampled 2039-2057). Per-expert kernels run
    at a fraction of dense efficiency (nvjet tile/wave quantization on 78
    SMs) — the per-GPU factor lives in device.yaml compute_pattern_factors
    (calib_round3, t-ed265ccbe870; anchors: H20 routed fc1 62.1→129.66µs,
    GCU routed fc1 30.25→145.66µs).
    """

    def __init__(self):
        super(MMExpert, self).__init__('op::MMExpert')

    def __call__(self, shape, **kwargs):
        res = self.run(shape, **kwargs)
        res['compute_pattern'] = 'grouped_gemm_ep'
        return res


_E_ACT_HIST_CACHE = {}


def _e_act_from_hist(hist_path, m_tok, topk, e_local, rows):
    """实测路由直方图 e_act (mt-4f299153d7fc / t-d766f6116fad, 2026-11-20)。

    输入 = q36 E-1 协议实测 per-layer 路由边际直方图 (t-438a9c48e239
    expert_distribution_recorder 六档 bench bs2/4/8/16/64/128 池化;
    provenance 与 caveat 见 data/q36_e1_expert_hist.json)。
    推导 = 独立 token 模型 (逐步期望触达 distinct 的非循环上界 —
    聚合边际不含逐步相关集中, 见 caveat):
        E[distinct|m_tok] = mean_l Σ_e [1-(1-topk·q[l,e])^m_tok]
    clamp 同 uniform 口径 [1, min(e_local, rows)]; 直方图专家数 ≠
    e_local (EP 切分) 或文件不可读 → 返回 None (回退 uniform 期望,
    既有消费面零漂移)。
    """
    try:
        doc = _E_ACT_HIST_CACHE[hist_path]
    except KeyError:
        import json as _json
        with open(hist_path) as _f:
            doc = _json.load(_f)
        _E_ACT_HIST_CACHE[hist_path] = doc
    marg = doc.get('per_layer_slot_marginals') if isinstance(doc, dict) else None
    if not marg or len(marg[0]) != int(e_local):
        return None
    e_act = 0.0
    for row in marg:
        s = 0.0
        for q in row:
            p_touch = min(1.0, topk * float(q))
            s += 1.0 - (1.0 - p_touch) ** m_tok
        e_act += s
    e_act /= len(marg)
    return max(1.0, min(float(min(e_local, rows)), e_act))


_E_ACT_UNIQ_CACHE = {}


def _e_act_from_uniq(uniq_path, m_tok):
    """实测逐步 distinct uniq e_act (P6 病灶 B 勘正, 2026-11-21)。

    输入 = route_ab router_dump 实测逐步 unique experts (t-644f509952a2
    G2 DoD1 定谳: same_bs512 25 样本×40 层, 撕裂读过滤后 uniq mean=25.3
    p50=12 — **逐步实测 distinct**, 含 token 间路由相关集中; 区别于
    _e_act_from_hist 的边际独立上界 (bs512 hist 231.5 vs uniq 25.3,
    9.1× — 聚合边际不含逐步集中, hist 函数自证 caveat)。P76 同窗
    dprobe MoE busy 8.54ms 与 vLLM 全专家流 26.76ms≈uniform 理论
    25.85ms 的引擎对照 (route_ab ladder/dprobe, +0.5% 输入不敏感)
    证集中为 router 本性非工况伪影 — 通道②语义输入修正, v2 禁拟合
    不涉 face/物理峰。

    JSON: {"per_bs": {"512": {"e_act": 25.3, ...}}, "provenance", "caveats"};
    key = m_tok (路由前 token 数)。m_tok 未命中 → None (回退 hist/
    uniform vintage 零漂移 — 现仅 bs512 覆盖, bs2-256 候 boot2 bs64
    dump 回填后扩表)。
    """
    try:
        doc = _E_ACT_UNIQ_CACHE[uniq_path]
    except KeyError:
        import json as _json
        with open(uniq_path) as _f:
            doc = _json.load(_f)
        _E_ACT_UNIQ_CACHE[uniq_path] = doc
    per_bs = doc.get('per_bs') if isinstance(doc, dict) else None
    if not per_bs:
        return None
    entry = per_bs.get(str(int(m_tok)))
    if not isinstance(entry, dict):
        return None
    e_uniq = entry.get('e_act')
    try:
        e_uniq = float(e_uniq)
    except (TypeError, ValueError):
        return None
    if not (e_uniq > 0):
        return None
    return max(1.0, e_uniq)


def _e_act_per_layer_entry(doc, m_tok):
    """per-layer e_act 条目解析 (mt-07d8eb270e40 后继, 2026-11-22)。

    doc 三态:
      - dict: conf 原生 (模型模板 feature 默认层 qwen3_6_35b.yaml
        feature.moe_e_act_per_layer, 结构 {'per_bs': {'512': {...}}});
      - str: JSON 路径 (同 _E_ACT_UNIQ_CACHE 口径, run-conf/脚本注入);
      - 其他: 不消费 (None, None)。
    m_tok (路由前 token 数) 未命中 per_bs 键 → (None, None) 回退
    uniq/hist/uniform 零漂。返回 (per_layer list, e_act 层均值标量);
    均值标量承担字节/flops 守恒记账 (线性), 逐层时长由 res[
    'E_ACT_PER_LAYER'] 在 hardware 曲线层求均值 (非线性, 禁先平均)。
    """
    if isinstance(doc, str):
        _pl_path = doc
        try:
            doc = _E_ACT_UNIQ_CACHE[_pl_path]
        except KeyError:
            import json as _json
            try:
                with open(_pl_path) as _f:
                    doc = _json.load(_f)
            except (OSError, ValueError):
                return None, None
            _E_ACT_UNIQ_CACHE[_pl_path] = doc
    if not isinstance(doc, dict):
        return None, None
    per_bs = doc.get('per_bs') if isinstance(doc.get('per_bs'), dict) else doc
    entry = per_bs.get(str(int(m_tok))) if isinstance(per_bs, dict) else None
    if not isinstance(entry, dict):
        return None, None
    pl = entry.get('per_layer')
    e_mean = entry.get('e_act')
    try:
        e_mean = float(e_mean)
    except (TypeError, ValueError):
        return None, None
    if not (isinstance(pl, list) and pl and all(
            isinstance(v, (int, float)) and v > 0 for v in pl)):
        return None, None
    if not (e_mean > 0):
        e_mean = float(sum(pl)) / len(pl)
    return [float(v) for v in pl], e_mean


@register_op('op::FusedMoEGemm')
class FusedMoEGemm(Op):
    """C2 sglang fused MoE grouped GEMM (ms-e5d76e48 Phase2, mt-cb8d67639321).

    factory 侧 C2 估计器 _b3n2_moe (mt-2fcd80c9eeec 定稿, theory@90a6141
    锚) 回灌 theory — 唯一语义真源, 对齐脚本 ESTIMATORS 不再自带本族公式。

    双 flavor 共用 (decode 小 M 权重读主导, 中间激活字节差 <0.1%):
      - h20 合并 kernel: sglang::outplace_fused_experts = w13 GroupMM +
        silu_mul + w2 GroupMM 单次 launch;
      - GCU 分腿: sgl_kernel::fused_moe_kernel ×2 (w13/w2 各一次) —
        权重字节面与合并口径逐字节一致 (e_act×(2MF·K + MF·N2))。

    shape (模块 conf 扁平 5 元素): [m_tok, MRT, K, MF, E_local]
      m_tok = 路由前 token 数, MRT = topk, K = hidden, MF = moe 中间维,
      E_local = NRE/EP (本 rank 专家数; TP 不切 E)。
    rows = m_tok × MRT; e_act = 期望触达专家数 E_local×(1-(1-topk/E_local)
    ^m_tok) (uniform 路由假设, clamp [1, min(E_local, rows)] — 与
    op::FusedMoEGemmBF16 同式); m_e = max(1, rows/e_act)。
    flops (2D) = 2 × rows × (K·2MF + MF·N2), N2 = K (w2 输出回 hidden);
    io (单记元素) = e_act×(2MF·K + MF·N2)  [w_el]
                   + m_tok×K + 2×(rows×2MF + rows×MF) + m_tok×N2  [act_el]。
    mid-bs 根因修复 (mt-6bceba4940c2 腿②, 2026-11-16): 旧 min(E_local,
    rows) 口径在 rows<E 的 decode 段高估字节 (bs32 min=256 vs 期望触达
    163.3, 1.57× → busy 非单调 + 理论超实测 wall 物理不可能); distinct
    口径经 H20 TP1 serve 实测阶梯 bs1-512 全段 gate v2 验证 (10/10 ✅,
    含波次样本外 128/256/512), 实测 expert 直方图 (t-438a9c48e239)
    证温和集中下 distinct ≈ uniform 期望。
    实测路由直方图 e_act (mt-4f299153d7fc, 2026-11-20): run-conf
    feature.moe_e_act_hist 指向直方图 JSON 时, uniform distinct 期望 →
    实测边际推导 (通道②语义输入修正, v2 禁拟合不涉 face/物理峰;
    mid-bs 修复同路径); bs64 e_act 222.4→152.8, GCU bf16 bs64 MoE 项
    21.96→15.2ms < 实测整步 wall 16.9ms 解除物理不可能 (v2 通道③)。
    缺省不配置 = uniform distinct vintage 零漂移 (fp8 列/H20 列/
    q36_align_guard 基线不动)。残余 (bs512 dprobe 隐含 ~120 < 模型
    231) 为逐步相关集中 + 效率包络保守, 归校准面裁决, 禁贴生产实测
    反解 (align_principle_v2 §2)。
    降额权威: hardware_base._fused_moe_b3n2_us (grouped_gemm_fp8_b3n2
    per-expert-M 曲线锚, io_face/tf_face; 权重 bpe 按SKU cfg fp8_weight_bpe
    — 4L bf16 trace 锚系 bpe=2 为 bf16 物理宽度; fp8 serve 权重流按
    device.yaml per-SKU fp8_weight_bpe 物理宽度, 与 runner precision
    对齐)。未配置锚 SKU 回退本 res 的
    标准 roofline 路径 (compute_pattern='dense', 禁 0.28 训练 grouped 因子
    误挂 decode, C2 契约)。非扁平 5 元素 shape (trace 张量串) 委托
    op::GroupMM 兼容路径。
    """

    def __init__(self, name=''):
        super(FusedMoEGemm, self).__init__(name or 'op::FusedMoEGemm')

    def __call__(self, shape, **kwargs):
        if not (isinstance(shape, list) and len(shape) == 5
                and all(not isinstance(x, list) for x in shape)):
            return GroupMM()(shape, **kwargs)
        m_tok, topk, k, mf, e_local = shape
        rows = int(m_tok * topk)
        e_local = int(e_local) if e_local else 1
        m_tok_i = int(m_tok)
        topk_i = int(topk)
        e_act = float(min(e_local, rows)) if rows > 0 else 1.0
        if m_tok_i > 0 and topk_i > 0 and e_local > topk_i:
            p_untouched = (1.0 - topk_i / float(e_local)) ** m_tok_i
            e_act = e_local * (1.0 - p_untouched)
        e_act = max(1.0, min(float(min(e_local, rows)), e_act))
        hist_path = kwargs.get('moe_e_act_hist')
        if hist_path:
            e_hist = _e_act_from_hist(hist_path, m_tok_i, topk_i, e_local, rows)
            if e_hist is not None:
                e_act = e_hist
        # uniq 优先于 hist (逐步实测 > 边际独立上界); 未覆盖 bs 回退零漂。
        uniq_path = kwargs.get('moe_e_act_uniq')
        if uniq_path:
            e_uniq = _e_act_from_uniq(uniq_path, m_tok_i)
            if e_uniq is not None:
                e_act = max(1.0, min(float(min(e_local, rows)), e_uniq))
        # per-layer 优先于 uniq/hist (逐层实测分布 > 跨层均值标量 > 边际
        # 独立上界; mt-07d8eb270e40 后继 2026-11-22): 字节/flops 记账标量
        # = 层均值 (线性守恒精确), 逐层时长经 res['E_ACT_PER_LAYER'] 由
        # hardware_base 曲线层逐层代换后求均值 (io_face/tf_face 对 e_act
        # 非线性, 禁先平均 e_act — 平均先于曲线会高估效率); 未覆盖 bs
        # /无配置 → _per_layer=None 回退零漂。
        _per_layer = None
        _pl_doc = kwargs.get('moe_e_act_per_layer')
        if _pl_doc:
            _pl_list, _pl_mean = _e_act_per_layer_entry(_pl_doc, m_tok_i)
            if _pl_list is not None:
                _clamp_hi = float(min(e_local, rows))
                _per_layer = [max(1.0, min(_clamp_hi, float(e))) for e in _pl_list]
                e_act = max(1.0, min(_clamp_hi, _pl_mean))
        n2 = k
        flops = 2.0 * rows * (k * 2 * mf + mf * n2)
        w_el = e_act * (2 * mf * k + n2 * mf)
        act_el = m_tok * k + 2 * (rows * 2 * mf + rows * mf) + m_tok * n2
        res = {
            'op_type': '2D',
            'M': self._int(m_tok), 'K': self._int(k), 'N': self._int(mf),
            'E': self._int(e_local),
            # b3n2 曲线消费键 (hardware_base._fused_moe_b3n2_us):
            # ROWS=路由后总行数, E_ACT=期望触达专家数 — 平铺标量 (module summary
            # 累加仅容忍标量/列表值 dict, 嵌套 dict 会破坏聚合)。
            'ROWS': self._int(rows), 'E_ACT': round(e_act, 1),
            'shape': self._int(shape),
            'flops': flops,
            '2D_flops': flops,
            'flops_fwd_bwd': 3 * flops,
            'io': w_el + act_el,
            'params': w_el,
            'activation': act_el,
            'compute_pattern': 'dense',
        }
        if _per_layer:
            # 逐层 e_act 分布 (硬件无关语义输入): module 父级 ×num_layers 聚合
            # 与 summary 累加均已排除本键 (module.py 排除表) — 仅作曲线层
            # per-instance 时长输入与 op_table 呈现, 不入任何求和面。
            res['E_ACT_PER_LAYER'] = [round(float(e), 1) for e in _per_layer]
        return res


@register_op('op::FusedMoEGemmBF16')
class FusedMoEGemmBF16(Op):
    """q35rl bf16 fused MoE (vllm non-gather 族, 2026-11-16 q35rl Libra 对齐面)。

    消费链同 op::FusedMoEGemm (hardware_base._fused_moe_b3n2_us), face 键
    派发 grouped_gemm_bf16 (GCU400 现状锚, 见 device.yaml 注记; 未配置 SKU
    回退标准 roofline, compute_pattern='dense')。

    与 fp8 b3n2 族差异:
      - kernel: vllm invoke_fused_moe_non_gather stage1/stage2 (q35rl RL
        trace), 权重真实 bpe=2 — io 记账为物理字节, 无 fp8 锚的 2B 拟合
        口径折算;
      - e_act = 期望触达专家数 E×(1-(1-topk/E)^m_tok) (uniform 路由假设,
        clamp [1, min(E, rows)]): 未触达专家权重不读 — decode bs80 实测
        反解 234 专家 ≈ uniform 期望 235.8 互证 (min 口径会高估字节致
        效率>1 反物理)。RL 同策略 rollout 路由集中时实读 < 期望 → 本模型
        高估 decode 时长 (concentration 注记, 见 device.yaml)。
      - 实测路由直方图 e_act (mt-4f299153d7fc, 2026-11-20): kwargs
        moe_e_act_hist 指向直方图 JSON (run-conf feature.moe_e_act_hist
        经 module 注入) 时, uniform distinct 期望 → 实测边际独立模型
        推导 (_e_act_from_hist, 通道②语义输入修正 — v2 禁拟合不涉
        face/物理峰); 缺省 None = uniform vintage 零漂移。q36 GCU bf16
        九点消费见 runs/t-d766f6116fad 重生成件。

    shape 同 op::FusedMoEGemm: [m_tok, topk, K, MF, E_local]; 非扁平
    5 元素 shape 委托 op::GroupMM 兼容路径。
    """

    def __init__(self, name=''):
        super(FusedMoEGemmBF16, self).__init__(name or 'op::FusedMoEGemmBF16')

    def __call__(self, shape, **kwargs):
        if not (isinstance(shape, list) and len(shape) == 5
                and all(not isinstance(x, list) for x in shape)):
            return GroupMM()(shape, **kwargs)
        m_tok, topk, k, mf, e_local = shape
        rows = int(m_tok * topk)
        e_local = int(e_local) if e_local else 1
        m_tok_i = int(m_tok)
        topk_i = int(topk)
        e_act = float(min(e_local, rows)) if rows > 0 else 1.0
        if m_tok_i > 0 and topk_i > 0 and e_local > topk_i:
            p_untouched = (1.0 - topk_i / float(e_local)) ** m_tok_i
            e_act = e_local * (1.0 - p_untouched)
        e_act = max(1.0, min(float(min(e_local, rows)), e_act))
        hist_path = kwargs.get('moe_e_act_hist')
        if hist_path:
            e_hist = _e_act_from_hist(hist_path, m_tok_i, topk_i, e_local, rows)
            if e_hist is not None:
                e_act = e_hist
        # uniq 优先于 hist (逐步实测 > 边际独立上界); 未覆盖 bs 回退零漂。
        uniq_path = kwargs.get('moe_e_act_uniq')
        if uniq_path:
            e_uniq = _e_act_from_uniq(uniq_path, m_tok_i)
            if e_uniq is not None:
                e_act = max(1.0, min(float(min(e_local, rows)), e_uniq))
        # per-layer 优先于 uniq/hist (逐层实测分布 > 跨层均值标量 > 边际
        # 独立上界; mt-07d8eb270e40 后继 2026-11-22): 字节/flops 记账标量
        # = 层均值 (线性守恒精确), 逐层时长经 res['E_ACT_PER_LAYER'] 由
        # hardware_base 曲线层逐层代换后求均值 (io_face/tf_face 对 e_act
        # 非线性, 禁先平均 e_act — 平均先于曲线会高估效率); 未覆盖 bs
        # /无配置 → _per_layer=None 回退零漂。
        _per_layer = None
        _pl_doc = kwargs.get('moe_e_act_per_layer')
        if _pl_doc:
            _pl_list, _pl_mean = _e_act_per_layer_entry(_pl_doc, m_tok_i)
            if _pl_list is not None:
                _clamp_hi = float(min(e_local, rows))
                _per_layer = [max(1.0, min(_clamp_hi, float(e))) for e in _pl_list]
                e_act = max(1.0, min(_clamp_hi, _pl_mean))
        n2 = k
        flops = 2.0 * rows * (k * 2 * mf + mf * n2)
        w_el = e_act * (2 * mf * k + n2 * mf)
        act_el = m_tok * k + 2 * (rows * 2 * mf + rows * mf) + m_tok * n2
        res = {
            'op_type': '2D',
            'M': self._int(m_tok), 'K': self._int(k), 'N': self._int(mf),
            # face 消费键 (hardware_base._fused_moe_b3n2_us): ROWS/E_ACT
            # 平铺标量 — E_ACT 为期望触达专家数 (float, min 口径上限)。
            'ROWS': self._int(rows), 'E_ACT': round(e_act, 1),
            'shape': self._int(shape),
            'flops': flops,
            '2D_flops': flops,
            'flops_fwd_bwd': 3 * flops,
            'io': w_el + act_el,
            'params': w_el,
            'activation': act_el,
            'compute_pattern': 'dense',
        }
        if _per_layer:
            # 逐层 e_act 分布 (硬件无关语义输入): module 父级 ×num_layers 聚合
            # 与 summary 累加均已排除本键 (module.py 排除表) — 仅作曲线层
            # per-instance 时长输入与 op_table 呈现, 不入任何求和面。
            res['E_ACT_PER_LAYER'] = [round(float(e), 1) for e in _per_layer]
        return res


@register_op('op::LayerNormLinearFwd')
@register_op('te::layernorm_linear_fwd')
class TeLayerNormLinearFwd(Op):
    """TE fused LayerNorm + Linear forward (te::layernorm_linear_fwd).

    y = LayerNorm(x) @ W^T + b with x[N, H], W[O, H], y[N, O]:
    - 2D: GEMM 2*N*H*O (dominant term)
    - 1D: LN mean/var/normalize/affine ~8 flops per x element
    - SFU: rsqrt per x element
    - io: read x (N*H) + weight (H*O) + bias (O) + write y (N*O)

    O (out_features) is not derivable from x alone — the same input shape
    maps to different projection widths per call site (GDN input_proj
    12352, qwen35 20608/17408), so the trace mapping passes the output
    tensor and O is taken from its last dim.

    Shape conventions (auto-detected):
    - [[N..., H], [N..., O]]: trace/factory mapping inputs[0] + outputs[0],
      e.g. [[4096,1,2048],[4096,1,12352]]; a GEMM operand pair [[N, H], [H, O]]
      resolves the same way (O = last dim of the 2nd tensor).
    - [N, H, O] (flat): module config convention, e.g. codeenv_decoder.yaml
      ``te::layernorm_linear_fwd;[B*M, N, 6*N+64]``.
    - [[N..., H]]: input only — O unknowable, falls back to the basic
      op::LayerNormLinearFwd 1D (LN-only) model.
    """

    LN_FLOPS_1D = 8  # mean/var/normalize/scale/shift per element
    LN_FLOPS_SFU = 1  # rsqrt per element

    def __init__(self):
        super().__init__('te::layernorm_linear_fwd')

    @staticmethod
    def _nho(shape):
        """Resolve (N tokens, H in_features, O out_features); None if unknowable."""
        if not isinstance(shape, list) or not shape:
            return None
        if all(not isinstance(t, (list, tuple)) for t in shape):
            # flat module convention [N, H, O] (transformer.yaml style)
            if len(shape) == 3 and shape[1] > 1:
                return int(shape[0]), int(shape[1]), int(shape[2])
            return None
        tensors = [t for t in shape if isinstance(t, (list, tuple)) and t]
        if len(tensors) < 2:
            return None  # x only: O not derivable from the input shape
        x = tensors[0]
        tokens = 1
        for dim in x[:-1]:
            tokens *= dim
        return int(tokens), int(x[-1]), int(tensors[1][-1])

    def __call__(self, shape, **kwargs):
        nho = self._nho(shape)
        if nho is None:
            from .base import op_object
            unary = op_object.objects['1D'](self.name, args=op_object.get_op_info(self.name))
            return unary(shape, **kwargs)
        tokens, hidden, out_features = nho
        ln_elements = tokens * hidden
        return {
            'op_type': '1D',
            'M': tokens,
            'K': hidden,
            'N': out_features,
            'shape': self._int(shape),
            'flops': {
                '2D': [self.gemm_flops(tokens, hidden, out_features)],
                '1D': [self.LN_FLOPS_1D * ln_elements],
                'SFU': [self.LN_FLOPS_SFU * ln_elements],
            },
            'io': ln_elements + hidden * out_features + out_features + tokens * out_features,
            'params': hidden * out_features + out_features,
            'activation': tokens * out_features,
        }


@register_op('te::te_general_grouped_gemm')
class TeGeneralGroupedGemm(GroupMM):
    """TE grouped GEMM (nvte_multi_stream_cublas_gemm) from trace layout.

    Trace tensors: weight/grad list (arg 0, [N, K] or [K, N] x E), activation
    tuple (arg 2, [M_i, K] x E) and output list (arg 4: single [sum(M_i), N]
    for fwd, or per-expert [K, N] for wgrad). Accepted compute signatures:

    - fwd/dgrad ``[w, x_1, ..., x_E, d]``: K = x last dim, N = d last dim,
      E = len(x), total M = sum(x first dims) (the single fwd output's row
      count is authoritative when the weight shape matches {K, N});
    - wgrad ``[dW, y_1, ..., y_E, x_1, ..., x_E]`` (or X/dY halves swapped):
      the two operand groups share per-expert row counts (M_i), total M is
      the row sum of either half; K/N labeled via the dW dims.

    flops/io/params are symmetric in K/N, so a swapped group order or a
    transposed dW only affects the reported K/N labels, not the estimate.
    """

    def __init__(self):
        super().__init__()
        self.name = 'te::te_general_grouped_gemm'

    @staticmethod
    def _mkn(shape):
        mats = [t for t in shape
                if isinstance(t, (list, tuple)) and len(t) == 2 and t[0] > 0 and t[1] > 0]
        if len(mats) < 3:
            return None
        # wgrad signature [dW, group_1 x E, group_2 x E]: row counts pair up.
        if len(mats) % 2 == 1:
            e = (len(mats) - 1) // 2
            first, second = mats[1:1 + e], mats[1 + e:]
            if (e and all(t[1] == first[0][1] for t in first)
                    and all(t[1] == second[0][1] for t in second)
                    and [t[0] for t in first] == [t[0] for t in second]
                    and sorted(mats[0]) == sorted((first[0][1], second[0][1]))):
                k, n = ((second[0][1], first[0][1])
                        if mats[0][1] == first[0][1] else (first[0][1], second[0][1]))
                return {'e': e, 'm': sum(t[0] for t in first), 'k': k, 'n': n}
        # fwd/dgrad signature [w, x_1, ..., x_E, d].
        w, out = mats[0], mats[-1]
        xs = mats[1:-1]
        if not xs or any(x[1] != xs[0][1] for x in xs):
            return None
        k = xs[0][1]
        n = out[1]
        e = len(xs)
        m_total = sum(x[0] for x in xs)
        if sorted(w) == sorted((k, n)) and out[0] != m_total:
            m_total = out[0]
        return {'e': e, 'm': m_total, 'k': k, 'n': n}

    def __call__(self, shape, **kwargs):
        data = self._mkn(shape)
        if data is None:
            return GroupMM.__call__(self, shape, **kwargs)
        e, m, k, n = data['e'], data['m'], data['k'], data['n']
        flops_fwd = self.gemm_flops(m, k, n)
        # m is the total row count across experts; per-expert M drives the
        # grouped-GEMM efficiency regime (see GroupMM._grouped_gemm_pattern).
        m_per_expert = m / e if e > 0 else m
        return {
            'op_type': '2D',
            'M': self._int(m),
            'K': self._int(k),
            'N': self._int(n),
            'E': self._int(e),
            'shape': self._int(shape),
            'flops': flops_fwd,
            '2D_flops': flops_fwd,
            'flops_fwd_bwd': 3 * flops_fwd,
            'io': m * k + m * n + e * k * n,
            'params': self.get_weight(m, k, n) * e,
            'activation': self.get_activation(m, k, n),
            'compute_pattern': self._grouped_gemm_pattern(e, m_per_expert),
        }

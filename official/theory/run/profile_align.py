#!/usr/bin/env python
"""CLI: theory profile-align / timeline / review.

Usage:
    theory profile-align --trace <oplist> --profile <json.gz> --hw H20SXM
    theory timeline --profile <json.gz> -o <timeline.yaml>
    theory review --trace <oplist> --profile <json.gz> --hw H20SXM --hw GCU400
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
from collections import defaultdict
from typing import List

import click
from omegaconf import OmegaConf

# Save real stdout once at import time — avoids issues with redirect chains
_REAL_STDOUT = sys.stdout


class ProfileAligner:
    """Per-shape alignment of theory estimates vs profile measurements."""

    def __init__(self, mapping_config: dict, match_strategy: str = 'rank'):
        self.mappings = mapping_config.get('mappings', {})
        self.match_strategy = match_strategy
        self.loader = None
        self.op_durations = None
        self.orphan_kernels = None

    def load_profile(self, profile_path: str):
        from theory.core.loaders.profiler.torch_loader import Loader
        self.loader = Loader()
        self.op_durations = self.loader.get_op_durations(profile_path)
        self.orphan_kernels = self.loader.get_orphan_kernels(profile_path)

    def get_ref_durations(self, trace_op: str) -> List[float]:
        profile_name = self.mappings.get(trace_op, '')
        if not profile_name:
            return []
        if profile_name == '__direct__':
            profile_name = trace_op
        if profile_name.startswith('__orphan__:'):
            pattern = profile_name.split(':', 1)[1]
            return self.orphan_kernels.get(pattern, [])
        return self.op_durations.get(profile_name, [])

    @staticmethod
    def extract_shape(op, trace_mapping=None):
        """Extract tensor shapes from trace op."""
        if trace_mapping:
            try:
                inp, _ = op.get_by_schema('within_dtype', trace_mapping)
                shapes = []
                for t in inp:
                    if isinstance(t, dict) and 'size' in t:
                        s = t['size']
                        if isinstance(s, list) and all(isinstance(x, int) for x in s):
                            shapes.append(s)
                        elif isinstance(s, int):
                            shapes.append([s])
                if shapes:
                    return shapes
            except Exception:
                pass
        try:
            inp_data = op.inputs.get('within_dtype')
        except Exception:
            inp_data = None
        if inp_data:
            shapes = []
            for t in inp_data:
                if isinstance(t, dict) and 'size' in t:
                    s = t['size']
                    if isinstance(s, list) and all(isinstance(x, int) for x in s):
                        shapes.append(s)
                    elif isinstance(s, int):
                        shapes.append([s])
            if shapes:
                return shapes
        try:
            all_args = op.inputs.get('only_name')
            if all_args:
                if trace_mapping and 'inputs' in trace_mapping:
                    shapes = []
                    for idx in trace_mapping['inputs']:
                        if idx < len(all_args) and isinstance(all_args[idx], dict):
                            s = all_args[idx].get('size')
                            if isinstance(s, list) and all(isinstance(x, int) for x in s):
                                shapes.append(s)
                            elif isinstance(s, int):
                                shapes.append([s])
                    if shapes:
                        return shapes
                else:
                    shapes = []
                    for t in all_args:
                        if isinstance(t, dict) and 'size' in t:
                            s = t['size']
                            if isinstance(s, list) and all(isinstance(x, int) for x in s):
                                shapes.append(s)
                            elif isinstance(s, int):
                                shapes.append([s])
                    if shapes:
                        return shapes
        except Exception:
            pass
        return None

    def align(self, trace_path: str, hw: str, upper_bound: bool = True) -> List[dict]:
        """Run per-shape alignment for all ops in trace."""
        from theory.core.loaders.oplist_loader import Loader as OplistLoader
        from theory.core.collections.op.performance.base import op_object as perf_op
        from theory.core.utils.op_exec import run_op

        with contextlib.redirect_stdout(io.StringIO()):
            loader = OplistLoader(None)
            loader.load(None, {'path': trace_path, 'debug': {}})

        rows = []
        for name in sorted(loader.objs.keys()):
            if name.startswith('nn.functional::'):
                continue
            ops = loader.objs[name]
            count = len(ops)
            trace_cfg = perf_op.trace_ops.get(name, {})
            trace_mapping = trace_cfg.get('mapping')
            basic_op = trace_cfg.get('basic', '')
            schema = perf_op.resolve_schema(name)

            if schema == 'framework':
                rows.append({'op': name, 'count': count, 'basic': basic_op or schema,
                             'type': 'framework', 'n_shapes': 0, 'assess': 'framework',
                             'per_shape': [], 'theory_avg': '-', 'ref_max': '-'})
                continue

            profile_durs = self.get_ref_durations(name)

            theory_results = []
            for op in ops:
                shape = self.extract_shape(op, trace_mapping)
                if not shape:
                    continue
                try:
                    buf = io.StringIO(); old = _REAL_STDOUT; sys.stdout = buf
                    res = run_op(hw, name, shape, upper_bound=upper_bound)
                    sys.stdout = old
                    theory_results.append({
                        'shape': shape, 'latency': res.get('latency', 0),
                        'op_type': res.get('op_type', '?'), 'flops': res.get('flops', 0),
                    })
                except Exception:
                    sys.stdout = old

            if not theory_results:
                rows.append({'op': name, 'count': count, 'basic': basic_op or schema,
                             'type': '?', 'n_shapes': 0, 'assess': 'no data',
                             'per_shape': [], 'theory_avg': '-', 'ref_max': '-'})
                continue

            ot = theory_results[0]['op_type']
            theory_lats = [t['latency'] for t in theory_results]

            if profile_durs:
                if self.match_strategy == 'ts_order':
                    n_match = min(len(theory_results), len(profile_durs))
                    per_shape = []
                    for i in range(n_match):
                        t = theory_results[i]
                        r = profile_durs[i]
                        ratio = t['latency'] / r if r > 0 else 0
                        a = '\u2705' if 0.5 <= ratio <= 2.0 else ('\u26a0 low' if ratio < 0.5 else '\u26a0 high')
                        per_shape.append({'shape': str(t['shape'])[:40], 'theory': t['latency'],
                                         'ref': r, 'ratio': ratio, 'assess': a})
                else:
                    theory_sorted = sorted(theory_results, key=lambda x: -x['latency'])
                    ref_sorted = sorted(profile_durs, reverse=True)
                    n_match = min(len(theory_sorted), len(ref_sorted))
                    per_shape = []
                    for i in range(n_match):
                        t = theory_sorted[i]
                        r = ref_sorted[i]
                        ratio = t['latency'] / r if r > 0 else 0
                        a = '\u2705' if 0.5 <= ratio <= 2.0 else ('\u26a0 low' if ratio < 0.5 else '\u26a0 high')
                        per_shape.append({'shape': str(t['shape'])[:40], 'theory': t['latency'],
                                         'ref': r, 'ratio': ratio, 'assess': a})
                aligned_count = sum(1 for p in per_shape if '\u2705' in p['assess'])
                ref_max = max(profile_durs)
                theory_avg = sum(theory_lats) / len(theory_lats)
                overall = f'\u2705 {aligned_count}/{n_match}' if aligned_count >= n_match * 0.5 else f'\u26a0 {aligned_count}/{n_match}'
            else:
                per_shape = []
                ref_max = 0
                theory_avg = sum(theory_lats) / len(theory_lats) if theory_lats else 0
                overall = 'no ref'

            def fl(l):
                if l is None or l == 0: return '-'
                if l > 1e6: return f'{l/1e6:.1f}s'
                if l > 1e3: return f'{l/1e3:.1f}ms'
                return f'{l:.1f}us'

            rows.append({
                'op': name, 'count': count, 'basic': basic_op or schema,
                'type': ot, 'n_shapes': len(theory_results),
                'assess': overall, 'per_shape': per_shape,
                'theory_avg': fl(theory_avg), 'ref_max': fl(ref_max),
            })
        return rows

    @staticmethod
    def write_report(rows, output_path, trace_path, profile_path, hw):
        """Write alignment report as markdown."""
        framework = sum(1 for r in rows if r['assess'] == 'framework')
        no_data = sum(1 for r in rows if r['assess'] == 'no data')
        no_ref = sum(1 for r in rows if r['assess'] == 'no ref')
        has_match = sum(1 for r in rows if r['per_shape'])
        aligned = sum(1 for r in rows if '\u2705' in r['assess'] and r['per_shape'])
        misaligned = sum(1 for r in rows if '\u26a0' in r['assess'] and r['per_shape'])

        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w') as f:
            f.write('# Theory vs Profile Alignment (per-shape)\n\n')
            f.write(f'Trace: `{os.path.basename(trace_path)}`\n')
            f.write(f'Profile: `{os.path.basename(profile_path)}`\n')
            f.write(f'Hardware: {hw}\n\n')
            f.write('## Summary\n\n| Metric | Count |\n|--------|-------|\n')
            f.write(f'| Total ops | {len(rows)} |\n| Framework | {framework} |\n')
            f.write(f'| No data | {no_data} |\n| No ref | {no_ref} |\n')
            f.write(f'| With match | {has_match} |\n| Aligned | {aligned} |\n| Misaligned | {misaligned} |\n\n')
            f.write('## Per-op Summary\n\n')
            f.write('| # | op_name | cnt | shapes | type | theory_avg | ref_max | assess |\n')
            f.write('|---|---------|-----|--------|------|------------|---------|--------|\n')
            for i, r in enumerate(rows):
                f.write(f'| {i+1} | {r["op"]} | {r["count"]} | {r["n_shapes"]} | {r["type"]} | {r["theory_avg"]} | {r["ref_max"]} | {r["assess"]} |\n')
            f.write('\n## Per-shape Detail (misaligned)\n\n')
            for r in rows:
                if '\u26a0' not in r['assess'] or not r['per_shape']:
                    continue
                f.write(f'### {r["op"]} ({r["assess"]})\n\n')
                f.write('| rank | shape | theory (us) | ref (us) | ratio | assess |\n')
                f.write('|------|-------|------------|---------|-------|--------|\n')
                for j, p in enumerate(r['per_shape'][:10]):
                    f.write(f'| {j+1} | `{p["shape"]}` | {p["theory"]:.1f} | {p["ref"]:.1f} | {p["ratio"]:.2f}x | {p["assess"]} |\n')
                if len(r['per_shape']) > 10:
                    f.write(f'| ... | ({len(r["per_shape"])-10} more) | | | | |\n')
                f.write('\n')


def _default_mapping_path():
    return os.path.join(os.path.dirname(__file__), '..', 'core', 'collections', 'op', 'conf', 'profile_mapping.yaml')


class ProfileAlignCLI:
    """CLI: theory profile-align."""

    @staticmethod
    @click.command('align', help='Per-shape alignment of theory vs profile.')
    @click.option('--trace', required=True, type=click.Path(exists=True))
    @click.option('--profile', required=True, type=click.Path(exists=True))
    @click.option('--mapping', default=None, type=click.Path())
    @click.option('--hw', default='H20SXM')
    @click.option('--upper-bound/--calibrated', default=True)
    @click.option('--match', type=click.Choice(['rank', 'ts_order']), default='rank')
    @click.option('-o', '--output', default=None, type=click.Path())
    def align_cmd(trace, profile, mapping, hw, upper_bound, match, output):
        if mapping is None:
            mapping = _default_mapping_path()
        mapping_cfg = OmegaConf.to_container(OmegaConf.load(mapping), resolve=True)
        aligner = ProfileAligner(mapping_cfg, match_strategy=match)
        click.echo(f'Loading profile: {profile}')
        aligner.load_profile(profile)
        click.echo(f'  CPU ops: {len(aligner.op_durations)}, Orphans: {len(aligner.orphan_kernels)}, Match: {match}')
        click.echo(f'Running alignment (hw={hw})...')
        rows = aligner.align(trace, hw, upper_bound=upper_bound)
        aligned = sum(1 for r in rows if '\u2705' in r['assess'] and r['per_shape'])
        misaligned = sum(1 for r in rows if '\u26a0' in r['assess'] and r['per_shape'])
        no_ref = sum(1 for r in rows if r['assess'] == 'no ref')
        click.echo(f'  Aligned: {aligned}, Misaligned: {misaligned}, No ref: {no_ref}')
        if output is None:
            output = os.path.join(os.path.dirname(trace) or '.', f'{os.path.basename(trace).replace(".oplist", "")}_alignment.md')
        ProfileAligner.write_report(rows, output, trace, profile, hw)
        click.echo(f'Report: {output}')


def _build_auto_rules():
    return {
        'nvjet_sm90': {'_GroupedLinear': 'te::generic_gemm', '_Linear': 'te::generic_gemm',
                       'RouterGating': 'aten::mm', 'aten::mm': 'aten::mm', 'LinearWith': 'te::generic_gemm',
                       '_LayerNormLinearBackward': 'te::generic_gemm', 'default': 'te::generic_gemm'},
        'cudnn_generated_fort_native_sdpa_sm90_flash_fprop': {'default': 'te::fused_attn_fwd'},
        'cudnn_generated_fort_native_sdpa_sm90_flash_bprop': {'default': 'te::fused_attn_bwd'},
        'ncclDevKernel_AllGather': {'default': 'c10d::allgather_into_tensor_coalesced_'},
        'ncclDevKernel_AllReduce': {'default': 'c10d::allreduce_'},
        'ncclDevKernel_ReduceScatter': {'default': 'c10d::reduce_scatter_tensor_coalesced_'},
        'ncclDevKernel_SendRecv': {'default': 'c10d::alltoall_base_'},
        'causal_conv1d_fwd_kernel': {'default': 'triton::causal_conv1d_fwd_kernel'},
        'causal_conv1d_bwd_kernel': {'default': 'triton::causal_conv1d_bwd_kernel'},
        'l2norm_fwd_kernel': {'default': 'triton::l2norm_fwd_kernel'},
        'l2norm_bwd_kernel': {'default': 'triton::l2norm_bwd_kernel'},
        'ln_tma_fwd_kernel': {'default': 'te::rmsnorm_fwd'},
        'ln_tma_bwd_kernel': {'default': 'te::rmsnorm_bwd'},
        'ln_bwd_finalize': {'default': 'te::rmsnorm_bwd'},
        'fused_rope_forward_kernel': {'default': 'te::fused_rope_forward'},
        'fused_rope_backward_kernel': {'default': 'te::fused_rope_backward'},
        'fused_topk_with_score': {'default': 'te::fused_topk_with_score_function_fwd'},
        'multi_tensor_adam': {'default': 'te::multi_tensor_adam'},
        'multi_tensor_l2norm': {'default': 'te::multi_tensor_l2norm'},
        'multi_tensor_scale': {'default': 'te::multi_tensor_scale'},
        'triton_red_fused_copy__exp_sub_sum': {'default': 'compile::calculate_cross_entropy_loss'},
        'triton_poi_fused_copy__div_split': {'default': 'compile::calculate_gradients'},
        'triton_red_fused__to_copy_max': {'default': 'compile::calculate_logits_max'},
        '_row_id_map_pass': {'default': 'triton::_row_id_map_pass_1_kernel'},
        '_permute_kernel': {'default': 'triton::_permute_kernel'},
        '_unpermute_kernel': {'default': 'triton::_unpermute_kernel'},
        '_make_chunk_sort_map': {'default': 'triton::_make_chunk_sort_map_kernel'},
        '_sort_chunks_by_map': {'default': 'triton::_sort_chunks_by_map_kernel'},
        'chunk_local_cumsum': {'default': 'triton::chunk_local_cumsum_scalar_kernel'},
        'chunk_gated_delta_rule_fwd_kkt_solve': {'default': 'triton::chunk_gated_delta_rule_fwd_kkt_solve_kernel'},
        'chunk_gated_delta_rule_fwd_kernel_h': {'default': 'triton::chunk_gated_delta_rule_fwd_kernel_h_blockdim64'},
        'chunk_gated_delta_rule_bwd_kernel_dhu': {'default': 'triton::chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64'},
        'chunk_fwd_kernel_o': {'default': 'triton::chunk_fwd_kernel_o'},
        'recompute_w_u_fwd_kernel': {'default': 'triton::recompute_w_u_fwd_kernel'},
        'prepare_wy_repr_bwd_kernel': {'default': 'triton::prepare_wy_repr_bwd_kernel'},
    }


def _auto_map(cpu_op_name, kernel_name, rev_map, auto_rules):
    if cpu_op_name.startswith('aten::'):
        return cpu_op_name
    if cpu_op_name == 'record_param_comms':
        return ''
    if cpu_op_name in rev_map:
        return rev_map[cpu_op_name]
    for pattern, rules in auto_rules.items():
        if pattern in kernel_name:
            for key, trace_op in rules.items():
                if key in cpu_op_name:
                    return trace_op
            return rules.get('default', '')
    if 'elementwise' in kernel_name or 'unrolled' in kernel_name:
        if 'fill_' in cpu_op_name: return 'aten::fill_'
        if 'copy_' in cpu_op_name: return 'aten::copy_'
        if 'add' in cpu_op_name: return 'aten::add_/aten::add'
        if 'mul' in cpu_op_name: return 'aten::mul_/aten::mul'
        if 'sigmoid' in cpu_op_name: return 'aten::sigmoid'
        if 'div' in cpu_op_name: return 'aten::div'
        if 'pow' in cpu_op_name: return 'aten::pow'
        if 'reciprocal' in cpu_op_name: return 'aten::reciprocal'
        if 'clamp' in cpu_op_name: return 'aten::clamp_max_'
        if 'gt' in cpu_op_name: return 'aten::gt'
        if 'sum' in cpu_op_name or 'reduce' in cpu_op_name: return 'aten::sum'
        return 'aten::add_/aten::copy_/aten::fill_'
    return ''


def _classify(name, prev, phase):
    nl = name.lower()
    if phase == 'optim':
        if 'record_param_comms' in name: return 'optimizer.grad_sync'
        if 'multi_tensor' in nl and 'adam' in nl: return 'optimizer.adam_step'
        if 'multi_tensor' in nl and 'l2norm' in nl: return 'optimizer.grad_norm'
        if 'multi_tensor' in nl and 'scale' in nl: return 'optimizer.grad_clip_scale'
        if name.startswith('aten::'):
            if any(p in nl for p in ['pow','sqrt','reciprocal','mul','add','div']): return 'optimizer.adam_update'
            if 'fill_' in nl: return 'optimizer.adam_init'
            if any(p in nl for p in ['clamp','gt']): return 'optimizer.overflow_check'
            if 'copy_' in nl: return 'optimizer.weight_copy'
            if 'sum' in nl or 'reduce' in nl: return 'optimizer.grad_norm'
            return 'optimizer.other'
        return 'optimizer.other'
    if phase == 'bwd':
        if 'LinearWithGrad' in name: return 'layer_bwd.input_linear'
        if '_LayerNormLinearBackward' in name: return 'layer_bwd.rmsnorm_linear'
        if '_LinearBackward' in name: return 'layer_bwd.linear'
        if '_GroupedLinearBackward' in name: return 'layer_bwd.expert_gemm'
        if 'CausalConv1d' in name and 'Back' in name: return 'layer_bwd.causal_conv1d'
        if 'ChunkGatedDeltaRule' in name and 'Back' in name: return 'layer_bwd.gdn'
        if 'FusedAttnFuncBackward' in name: return 'layer_bwd.attention'
        if 'FusedRoPEFuncBackward' in name: return 'layer_bwd.rope'
        if 'OperationFuser' in name and 'Back' in name: return 'layer_bwd.output_gate'
        if 'RouterGating' in name and 'Back' in name: return 'layer_bwd.router'
        if 'SwiGLU' in name and 'Back' in name: return 'layer_bwd.swiglu'
        if 'GeneratedBackwardFor_te_moe' in name: return 'layer_bwd.moe_dispatch'
        if 'record_param_comms' in name: return 'layer_bwd.comm'
        return prev or 'layer_bwd.fused'
    if name == '_LayerNormLinear': return 'layer.rmsnorm_linear'
    if 'CausalConv1d' in name: return 'layer.causal_conv1d'
    if 'l2norm' in nl: return 'layer.l2norm'
    if 'ChunkGatedDeltaRule' in name: return 'layer.gdn'
    if name == '_Linear': return 'layer.linear'
    if '_OperationFuser' in name: return 'layer.output_gate'
    if 'RouterGating' in name: return 'layer.router'
    if 'FusedTopk' in name or 'FusedComputeScores' in name: return 'layer.moe_routing'
    if 'GeneratedBackwardFor_te_moe' in name: return 'layer.moe_dispatch'
    if name == '_GroupedLinear': return 'layer.expert_gemm'
    if 'FusedRoPE' in name: return 'layer.rope'
    if 'FusedAttn' in name: return 'layer.attention'
    if 'LinearWithGrad' in name: return 'embedding.linear'
    if 'record_param_comms' in name: return 'layer.comm'
    if 'triton_red_fused' in nl or 'triton_poi_fused' in nl: return 'post_loss'
    return prev or 'unknown'


class ProfileTimelineCLI:
    """CLI: theory timeline."""

    @staticmethod
    @click.command('timeline', help='Generate timeline YAML from profile.')
    @click.option('--profile', required=True, type=click.Path(exists=True))
    @click.option('--mapping', default=None, type=click.Path())
    @click.option('-o', '--output', default=None, type=click.Path())
    def timeline_cmd(profile, mapping, output):
        from theory.core.loaders.profiler.torch_loader import Loader

        if mapping is None:
            mapping = _default_mapping_path()
        mapping_cfg = OmegaConf.to_container(OmegaConf.load(mapping), resolve=True)
        mappings = mapping_cfg.get('mappings', {})
        rev_map = {}
        for trace_op, profile_name in mappings.items():
            if profile_name == '__direct__':
                profile_name = trace_op
            elif profile_name.startswith('__orphan__:'):
                continue
            rev_map[profile_name] = trace_op

        click.echo(f'Loading profile: {profile}')
        loader = Loader()
        op_durations = loader.get_op_durations(profile)
        orphans = loader.get_orphan_kernels(profile)
        phases = loader.detect_phases(profile)
        click.echo(f'  CPU ops: {len(op_durations)}, Orphans: {len(orphans)}')

        events = loader.load_events(profile)
        cpu_by_eid = {}
        for e in events:
            if e.get('cat') == 'cpu_op' and 'args' in e and e.get('ts') is not None:
                eid = e['args'].get('External id')
                if eid is not None:
                    cpu_by_eid[eid] = e
        kernel_by_eid = defaultdict(list)
        for e in events:
            if e.get('cat') == 'kernel' and 'args' in e:
                eid = e['args'].get('External id')
                if eid is not None:
                    kernel_by_eid[eid].append(e)

        timeline = []
        for eid, cpu_op in cpu_by_eid.items():
            kernels = kernel_by_eid.get(eid, [])
            if not kernels:
                continue
            ts = cpu_op.get('ts', 0)
            name = cpu_op.get('name', '')
            k_list = [(k.get('name', ''), k.get('dur', 0)) for k in kernels]
            timeline.append((ts, name, k_list))
        timeline.sort(key=lambda x: x[0])

        auto_rules = _build_auto_rules()
        fwd_end = phases.get('fwd_end_ts', 0) if phases else 0
        optim_start = phases.get('optim_start_ts', float('inf')) if phases else float('inf')

        seen = set()
        current_module = ''
        layer_count = 0
        attn_bwd_indices = [i for i, (ts, n, kl) in enumerate(timeline) if 'FusedAttnFuncBackward' in n]
        bwd_layer1_end = attn_bwd_indices[1] if len(attn_bwd_indices) >= 2 else len(timeline)

        lines = []
        lines.append('# Profile Kernel Timeline (auto-generated)')
        lines.append('# 映射规则: 1) aten:: direct 2) record_param_comms→c10d neighbor 3) kernel pattern')
        lines.append(f'# Profile: {os.path.basename(profile)}')
        if phases:
            lines.append(f'# Phases: FWD[0:{fwd_end:.0f}] BWD[{fwd_end:.0f}:{optim_start:.0f}] OPTIM[{optim_start:.0f}:]')

        for i, (ts, name, k_list) in enumerate(timeline):
            if ts >= optim_start:
                phase = 'optim'
            elif ts >= fwd_end:
                phase = 'bwd'
            else:
                phase = 'fwd'

            if name == '_LayerNormLinear' and phase == 'fwd':
                layer_count += 1
                if layer_count > 1:
                    break
                current_module = ''
                lines.append(f'\n# {"="*80}')
                lines.append(f'# Layer 1 FWD')
                lines.append(f'# {"="*80}')

            new_mod = _classify(name, current_module, phase)
            if new_mod != current_module and new_mod:
                current_module = new_mod
                lines.append(f'\n# --- {current_module} ---')

            for k_name, k_dur in k_list:
                key = (current_module, k_name)
                if key in seen:
                    continue
                seen.add(key)
                if phase == 'bwd' and any(p in k_name for p in ['triton_poi_fused_clone', 'triton_poi_fused__to_copy']) and 'attention' not in current_module:
                    continue
                mapped = _auto_map(name, k_name, rev_map, auto_rules)
                depth = current_module.count('.')
                indent = '  ' * min(max(1, depth), 3)
                kn = k_name if len(k_name) <= 100 else k_name[:97] + '...'
                lines.append(f'{indent}# cpu_op={name[:35]:35s} dur={k_dur:>8.1f}us')
                lines.append(f'{indent}"{kn}": {mapped}')
                lines.append('')

        if orphans:
            lines.append(f'\n# {"="*80}')
            lines.append(f'# Orphan Kernels')
            lines.append(f'# {"="*80}')
            for pattern, durs in sorted(orphans.items()):
                trace_op = auto_rules.get(pattern, {}).get('default', '')
                if not trace_op:
                    if 'multi_tensor_adam' in pattern: trace_op = 'te::multi_tensor_adam'
                    elif 'multi_tensor_l2norm' in pattern: trace_op = 'te::multi_tensor_l2norm'
                    elif 'multi_tensor_scale' in pattern: trace_op = 'te::multi_tensor_scale'
                    elif 'ncclDevKernel' in pattern: continue
                    else: continue
                lines.append(f'\n# --- orphan: {pattern} ({len(durs)} instances, max={max(durs):.1f}us) ---')
                lines.append(f'  "{pattern}": {trace_op}')

        if output is None:
            output = 'readout/theory/h20_kernel_timeline.yaml'
        os.makedirs(os.path.dirname(output) or '.', exist_ok=True)
        with open(output, 'w') as f:
            f.write('\n'.join(lines) + '\n')
        entry_count = sum(1 for l in lines if '": ' in l and not l.strip().startswith('#'))
        click.echo(f'Timeline: {output}')
        click.echo(f'  Total entries: {entry_count}')


class ProfileReviewCLI:
    """CLI: theory review."""

    @staticmethod
    @click.command('review', help='Generate review.md (5 sections, multi-hw).')
    @click.option('--trace', required=True, type=click.Path(exists=True))
    @click.option('--profile', required=True, type=click.Path(exists=True))
    @click.option('--model-config', required=True, type=click.Path(exists=True))
    @click.option('--mapping', default=None, type=click.Path())
    @click.option('--hw', multiple=True, default=['H20SXM'])
    @click.option('--ref-hw', default='H20SXM')
    @click.option('--match', type=click.Choice(['rank', 'ts_order']), default='rank')
    @click.option('-o', '--output', default=None, type=click.Path())
    def review_cmd(trace, profile, model_config, mapping, hw, ref_hw, match, output):
        from theory.core.loaders.oplist_loader import Loader as OplistLoader
        from theory.core.collections.op.performance.base import op_object as perf_op
        from theory.core.utils.op_exec import run_op

        if mapping is None:
            mapping = _default_mapping_path()
        mapping_cfg = OmegaConf.to_container(OmegaConf.load(mapping), resolve=True)

        aligner = ProfileAligner(mapping_cfg, match_strategy=match)
        aligner.load_profile(profile)
        rows = aligner.align(trace, ref_hw, upper_bound=True)

        op_ref = {}
        for r in rows:
            if r.get('per_shape'):
                op_ref[r['op']] = max(p['ref'] for p in r['per_shape'])

        with contextlib.redirect_stdout(io.StringIO()):
            loader = OplistLoader(None)
            loader.load(None, {'path': trace, 'debug': {}})

        hw_list = list(hw)
        ref_hw_key = ref_hw

        op_table = []
        for name in sorted(loader.objs.keys()):
            if name.startswith('nn.functional::'):
                continue
            ops = loader.objs[name]
            sample = ops[0]
            trace_cfg = perf_op.trace_ops.get(name, {})
            trace_mapping = trace_cfg.get('mapping')
            basic_op = trace_cfg.get('basic', '')
            schema = perf_op.resolve_schema(name)
            if schema == 'framework':
                continue
            shape = ProfileAligner.extract_shape(sample, trace_mapping)
            if not shape:
                continue

            hw_results = {}
            for hw_key in hw_list:
                try:
                    buf = io.StringIO(); old = _REAL_STDOUT; sys.stdout = buf
                    res = run_op(hw_key, name, shape, upper_bound=True)
                    sys.stdout = old
                    hw_results[hw_key] = res
                except Exception:
                    sys.stdout = old
                    hw_results[hw_key] = None

            if not hw_results.get(hw_list[0]):
                continue

            res0 = hw_results[hw_list[0]]
            flops = res0.get('flops', 0)
            io_val = res0.get('io', 0)
            ref = op_ref.get(name, 0)

            def fmt_f(f):
                if f is None: return '-'
                if isinstance(f, dict):
                    return f'{sum(sum(v) if isinstance(v, list) else v for v in f.values()) / 1e9:.2f}G'
                return f'{f / 1e9:.2f}G'

            def fl(l):
                if l is None or l == 0: return '-'
                if l > 1e6: return f'{l/1e6:.1f}s'
                if l > 1e3: return f'{l/1e3:.1f}ms'
                return f'{l:.1f}us'

            entry = {
                'name': name, 'count': len(ops), 'basic': basic_op or schema,
                'type': res0.get('op_type', '?'), 'shape': str(shape)[:40],
                'flops': fmt_f(flops), 'io': f'{io_val / 1e6:.1f}M' if io_val else '-',
                'hw_latencies': {}, 'hw_ratios': {}, 'assess': '-', 'ref': ref,
            }

            for hw_key in hw_list:
                res = hw_results.get(hw_key)
                if res:
                    lat = res.get('latency', 0)
                    entry['hw_latencies'][hw_key] = lat
                    if hw_key == ref_hw_key and ref > 0:
                        ratio = lat / ref
                        entry['hw_ratios'][hw_key] = ratio
                        entry['assess'] = '\u2705' if 0.5 <= ratio <= 2.0 else '\u26a0'
                    elif ref > 0:
                        h20_lat = entry['hw_latencies'].get(ref_hw_key, 0)
                        if h20_lat > 0:
                            entry['hw_ratios'][hw_key] = lat / h20_lat * (h20_lat / ref)
                        else:
                            entry['hw_ratios'][hw_key] = 0
                    else:
                        entry['hw_ratios'][hw_key] = 0
                else:
                    entry['hw_latencies'][hw_key] = 0
                    entry['hw_ratios'][hw_key] = 0

            op_table.append(entry)

        # Write review.md
        if output is None:
            output = os.path.join(os.path.dirname(trace) or '.', 'review.md')
        os.makedirs(os.path.dirname(output) or '.', exist_ok=True)

        aligned = sum(1 for t in op_table if t['assess'] == '\u2705')
        misaligned = sum(1 for t in op_table if t['assess'] == '\u26a0')
        no_ref = sum(1 for t in op_table if t['assess'] == '-')

        # Module grouping
        module_groups = defaultdict(list)
        for t in op_table:
            nl = t['name'].lower()
            if 'embedding' in nl: mod = 'embedding'
            elif any(k in nl for k in ['moe','expert','grouped','permute','sort','row_id','unpermute']): mod = 'moe_experts'
            elif any(k in nl for k in ['attn','flash','rope','conv1d','l2norm','gated_delta','chunk','recompute','prepare_wy']): mod = 'moe_attention'
            elif 'rmsnorm' in nl or 'layernorm' in nl: mod = 'rmsnorm'
            elif 'swiglu' in nl or 'silu' in nl: mod = 'swiglu'
            elif 'c10d' in nl or 'nccl' in nl: mod = 'comm'
            elif any(k in nl for k in ['cross_entropy','calculate','logits','gradient']): mod = 'post_loss'
            elif 'adam' in nl or ('multi_tensor' in nl and 'l2norm' in nl): mod = 'optimizer'
            elif any(k in nl for k in ['linear','gemm','::mm']): mod = 'linear'
            else: mod = 'other'
            module_groups[mod].append(t)

        module_stats = []
        for mod, ops_in_mod in sorted(module_groups.items()):
            ms = {'module': mod, 'n_ops': len(ops_in_mod), 'aligned': sum(1 for t in ops_in_mod if t['assess'] == '\u2705')}
            for hk in hw_list:
                ms[f'{hk}_sum'] = sum(t['hw_latencies'].get(hk, 0) for t in ops_in_mod)
            ms['ref_sum'] = sum(t['ref'] for t in ops_in_mod if t['ref'] > 0)
            ms['ratio'] = ms[f'{ref_hw_key}_sum'] / ms['ref_sum'] if ms['ref_sum'] > 0 else 0
            module_stats.append(ms)

        totals = {hk: sum(t['hw_latencies'].get(hk, 0) for t in op_table) for hk in hw_list}
        total_ref = sum(t['ref'] for t in op_table if t['ref'] > 0)

        with open(output, 'w') as f:
            f.write('# Theory Model Report (auto-generated)\n\n')
            f.write(f'> Trace: `{os.path.basename(trace)}`\n')
            f.write(f'> Profile: `{os.path.basename(profile)}`\n')
            f.write(f'> Hardware: {", ".join(hw_list)} (ref: {ref_hw_key})\n')
            if total_ref > 0:
                f.write(f'> Total {ref_hw_key} theory: {totals[ref_hw_key]/1e3:.1f}ms, ref: {total_ref/1e3:.1f}ms, ratio: {totals[ref_hw_key]/total_ref:.2f}x\n')
            f.write('\n---\n\n')

            # §1
            f.write('## \u00a71. Module-level Alignment\n\n')
            header = '| module | n_ops |'
            separator = '|--------|-------|'
            for hk in hw_list:
                header += f' {hk} (us) |'
                separator += '---------|'
            header += ' ref (us) | ratio | aligned |\n'
            separator += '---------|-------|---------|\n'
            f.write(header)
            f.write(separator)
            for ms in module_stats:
                row = f'| {ms["module"]} | {ms["n_ops"]} |'
                for hk in hw_list:
                    row += f' {ms[f"{hk}_sum"]:.1f} |'
                row += f' {ms["ref_sum"]:.1f} | {ms["ratio"]:.2f}x | {ms["aligned"]}/{ms["n_ops"]} |\n'
                f.write(row)
            f.write('\n')

            # §2
            f.write('## \u00a62. Profile Duration Analysis\n\n')
            f.write('| Metric |' + ' hw |' * len(hw_list) + ' ref | ratio |\n')
            f.write('|--------|' + '------|' * len(hw_list) + '-----|-------|\n')
            row = '| Total (us) |'
            for hk in hw_list:
                row += f' {totals[hk]:.1f} |'
            if total_ref > 0:
                row += f' {total_ref:.1f} | {totals[ref_hw_key]/total_ref:.2f}x |\n'
            else:
                row += ' - | - |\n'
            f.write(row)
            f.write(f'| Aligned | {aligned} |' + ' - |' * len(hw_list) + ' - | - |\n')
            f.write(f'| Misaligned | {misaligned} |' + ' - |' * len(hw_list) + ' - | - |\n')
            f.write(f'| No ref | {no_ref} |' + ' - |' * len(hw_list) + ' - | - |\n\n')

            # §3
            f.write('## \u00a63. Per-op Latency Data\n\n')
            header = '| # | op_name | cnt | basic_op | type | shape | flops | io |'
            separator = '|---|---------|-----|----------|------|-------|-------|-----|'
            for hk in hw_list:
                short = hk.replace('SXM', '').replace('PCIE', '')
                header += f' {short} theory | {short} ratio |'
                separator += '------------|-------------|'
            header += ' ref | assess |\n'
            separator += '---------|--------|\n'
            f.write(header)
            f.write(separator)
            for i, t in enumerate(op_table):
                row = f'| {i+1} | {t["name"]} | {t["count"]} | {t["basic"]} | {t["type"]} | `{t["shape"]}` | {t["flops"]} | {t["io"]} |'
                for hk in hw_list:
                    lat = t['hw_latencies'].get(hk, 0)
                    ratio = t['hw_ratios'].get(hk, 0)
                    if ratio:
                        row += f' {fl(lat)} | {ratio:.2f}x |'
                    else:
                        row += f' {fl(lat)} | - |'
                row += f' {fl(t["ref"])} | {t["assess"]} |\n'
                f.write(row)
            f.write('\n')

            # §4
            f.write('## \u00a64. Network Performance\n\n')
            f.write('> For full analysis: theory model --path <config> --hw ' + ' --hw '.join(hw_list) + '\n\n')
            f.write('| Metric |' + ' hw |' * len(hw_list) + ' ref |\n')
            f.write('|--------|' + '------|' * len(hw_list) + '-----|\n')
            row = '| Sum (us) |'
            for hk in hw_list:
                row += f' {totals[hk]:.1f} |'
            row += f' {total_ref:.1f} |\n'
            f.write(row)
            if total_ref > 0:
                row = '| Sum (ms) |'
                for hk in hw_list:
                    row += f' {totals[hk]/1e3:.1f} |'
                row += f' {total_ref/1e3:.1f} |\n'
                f.write(row)
                row = '| ratio |'
                for hk in hw_list:
                    r = totals[hk] / total_ref if total_ref > 0 else 0
                    row += f' {r:.2f}x |'
                row += ' - |\n'
                f.write(row)
            f.write('\n')

            # §5
            f.write('## \u00a65. Misaligned Ops Analysis\n\n')
            header = '| # | op_name | type |'
            separator = '|---|---------|------|'
            for hk in hw_list:
                short = hk.replace('SXM', '').replace('PCIE', '')
                header += f' {short} (us) |'
                separator += '---------|'
            ref_short = ref_hw_key.replace('SXM', '').replace('PCIE', '')
            header += f' ref (us) | {ref_short} ratio | issue |\n'
            separator += '---------|-------------|-------|\n'
            f.write(header)
            f.write(separator)
            mis_idx = 0
            for t in op_table:
                if t['assess'] != '\u26a0':
                    continue
                mis_idx += 1
                row = f'| {mis_idx} | {t["name"]} | {t["type"]} |'
                for hk in hw_list:
                    row += f' {fl(t["hw_latencies"].get(hk, 0))} |'
                ratio_val = t['hw_ratios'].get(ref_hw_key, 0)
                row += f' {fl(t["ref"])} | {ratio_val:.2f}x |'
                if ratio_val < 0.5:
                    row += ' theory\u4f4e\u4f30 |\n'
                elif ratio_val > 2.0:
                    row += ' theory\u9ad8\u4f30 |\n'
                else:
                    row += ' ? |\n'
                f.write(row)
            if mis_idx == 0:
                f.write('| - | (all aligned) | |' + ' - |' * len(hw_list) + ' - | - | - |\n')
            f.write('\n> Issue analysis:\n')
            f.write('> - theory\u4f4e\u4f30 (<0.5x): launch-dominated, DTE model, GDN recurrent\n')
            f.write('> - theory\u9ad8\u4f30 (>2.0x): FA upper_bound, GEMM shape mismatch\n')

        click.echo(f'Review: {output}')
        click.echo(f'  Ops: {len(op_table)}, Aligned: {aligned}, Misaligned: {misaligned}, No ref: {no_ref}')

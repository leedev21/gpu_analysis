#!/usr/bin/env python
#
# Copyright 2024 Enflame. All Rights Reserved.
#

import click
from .log_theory_compare import LogTheoryCompare
from .op_calibration import OpCalibration
from .model_theory import ModelTheory
from .op_theory_estimate import theory_cli
from .profile_align import ProfileAlignCLI, ProfileTimelineCLI, ProfileReviewCLI


class TopsModelRunner:
    """CLI tool for theory modeling, profile analysis, and calibration.

    Flat command structure — no redundant group nesting:
      theory estimate --op aten::mm --hw H20SXM --shape '[4096,2048,2048]'
      theory log-compare --log-path ./results --hw H20SXM
      theory profile-align --trace trace.oplist --profile rank-0.json.gz
      theory review --trace trace.oplist --profile rank-0.json.gz
      theory calibrate --input ./logs --output ./calib.json
      theory op mm-multi-hw-log --input ./logs
    """

    def __init__(self):
        self.cli = click.Group(
            help="Theory: roofline modeling, profile analysis, and calibration."
        )

    def _commands_from_class(self, module_class):
        """Collect {cmd.name: click.Command} from a module class."""
        commands = {}
        for attr_name in dir(module_class):
            func = getattr(module_class, attr_name)
            if isinstance(func, click.Command):
                commands[func.name] = func
        return commands

    def run(self):
        # --- Flat top-level commands (from single-command modules) ---

        # log_theory_compare: "compare" → "log-compare"
        cmds = self._commands_from_class(LogTheoryCompare)
        for name, cmd in cmds.items():
            cmd.name = "log-compare"
            self.cli.add_command(cmd)

        # model_theory: "theory" → "model"
        cmds = self._commands_from_class(ModelTheory)
        for name, cmd in cmds.items():
            cmd.name = "model"
            self.cli.add_command(cmd)

        # profile_align: "align" → "profile-align"
        cmds = self._commands_from_class(ProfileAlignCLI)
        for name, cmd in cmds.items():
            cmd.name = "profile-align"
            self.cli.add_command(cmd)

        # profile_timeline: "timeline" → top-level "timeline"
        cmds = self._commands_from_class(ProfileTimelineCLI)
        for name, cmd in cmds.items():
            self.cli.add_command(cmd)

        # profile_review: "review" → top-level "review"
        cmds = self._commands_from_class(ProfileReviewCLI)
        for name, cmd in cmds.items():
            self.cli.add_command(cmd)

        # op_theory_estimate: theory_cli is a click.Group with commands dict
        for name, cmd in theory_cli.commands.items():
            if name == "sample_report":
                cmd.name = "sample-report"
            self.cli.add_command(cmd)

        # op_calibration: multi-command → keep as "op" sub-group with hyphenated names
        cmds = self._commands_from_class(OpCalibration)
        if cmds:
            op_group = click.Group(help="Multi-HW log analysis sub-commands.")
            rename_map = {
                "calibrate": "calibrate",
                "mm_multi_hw_log": "mm-multi-hw-log",
                "io_multi_hw_log": "io-multi-hw-log",
                "io_1d_pair_multi_hw_log": "io-1d-pair-multi-hw-log",
                "te_rmsnorm_fwd_1d_pair_multi_hw_log": "te-rmsnorm-fwd-multi-hw-log",
                "te_rmsnorm_bwd_1d_pair_multi_hw_log": "te-rmsnorm-bwd-multi-hw-log",
                "fa_multi_hw_log": "fa-multi-hw-log",
                "fa_merged_flash_attn_func_multi_hw_log": "fa-merged-multi-hw-log",
            }
            for old_name, cmd in cmds.items():
                new_name = rename_map.get(old_name, old_name.replace("_", "-"))
                cmd.name = new_name
                op_group.add_command(cmd, name=new_name)
            self.cli.add_command(op_group, name="op")

        # decode_floor: decode TPOT 理论下限 (mt-f927fc863c29) — 平铺命令
        from .decode_floor import DecodeFloorCLI
        for attr in ('floor', 'table', 'anchors'):
            cmd = getattr(DecodeFloorCLI, attr)
            cmd.name = {'floor': 'decode-floor', 'table': 'decode-table',
                        'anchors': 'decode-anchors'}[attr]
            self.cli.add_command(cmd)

        self.cli()

"""Turn an InsertCable task into a target spec.

The engine maps nic_rail_<k> to module nic_card_mount_<k> and sc_rail_<k> to module sc_port_<k>
(aic_engine.cpp), so the module index is the rail index.
"""

import re

GRAMMAR = {
    "sfp": (re.compile(r"nic_card_mount_([0-4])"), re.compile(r"sfp_port_([01])")),
    "sc": (re.compile(r"sc_port_([0-1])"), re.compile(r"sc_port_base")),
}
MODULE_KIND = {"sfp": "nic", "sc": "sc"}
PORT_TYPE = {"sfp": "sfp", "sc": "sc"}


class TaskRefused(ValueError):
    """The task names fall outside the grammar; the policy must not guess a target."""


def parse(plug_type, port_type, target_module_name, port_name):
    if plug_type not in GRAMMAR:
        raise TaskRefused(f"unknown plug type {plug_type!r}")
    if port_type != PORT_TYPE[plug_type]:
        raise TaskRefused(f"plug {plug_type!r} does not fit port type {port_type!r}")
    module_re, port_re = GRAMMAR[plug_type]
    m = module_re.fullmatch(target_module_name)
    p = port_re.fullmatch(port_name)
    if not m or not p:
        raise TaskRefused(f"names outside the grammar: {target_module_name!r} / {port_name!r}")
    return {
        "plug": plug_type,
        "module_kind": MODULE_KIND[plug_type],
        "rail": int(m.group(1)),
        "port_index": int(p.group(1)) if plug_type == "sfp" else 0,
        "port_frame": f"task_board/{target_module_name}/{port_name}_link",
    }


def parse_task(task):
    return parse(task.plug_type, task.port_type, task.target_module_name, task.port_name)

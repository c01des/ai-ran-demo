"""
Blocks and data flows of the page Architecture.

An arrow "state>energy_rapp" means that data goes from the State Manager to the energy
rApp. tests/test_architecture.py compares the arrows, and the order of the steps, with
the calls of the program during a simulated day. The texts of the page are in
webapp/static/js/architecture_texts.js.
"""

BLOCKS = {
    "dashboard": {"name": "Dashboard", "layer": "smo", "file": "webapp/static/js/main.js"},
    "parser": {"name": "Intent Parser", "layer": "smo", "file": "intent/intent_parser.py"},
    "validator": {"name": "Intent Validator", "layer": "smo", "file": "intent/intent_validator.py"},
    "state": {"name": "State Manager", "layer": None, "file": "orchestration/state_manager.py"},
    "energy_rapp": {"name": "Energy rApp", "layer": "non_rt", "file": "ric/non_rt_ric/rapp_energy.py"},
    "healing_rapp": {"name": "Healing rApp", "layer": "non_rt", "file": "ric/non_rt_ric/rapp_healing.py"},
    "a1": {"name": "A1 Client", "layer": "non_rt", "file": "ric/non_rt_ric/a1_client.py"},
    "energy_xapp": {"name": "Energy xApp", "layer": "near_rt", "file": "ric/near_rt_ric/xapp_energy.py"},
    "guard": {"name": "Safety Guard", "layer": "near_rt", "file": "ric/near_rt_ric/safety_guard.py"},
    "healing_xapp": {"name": "Healing xApp", "layer": "near_rt", "file": "ric/near_rt_ric/xapp_healing.py"},
    "e2": {"name": "E2 Client", "layer": "near_rt", "file": "ric/near_rt_ric/e2_client.py"},
    "simulator": {"name": "Simulated RAN", "layer": "ran", "file": "simulator/network_simulator.py"},
}

# A step without an arrow is work inside one block
FLOWS = {
    "energy": [
        {"id": "measure", "block": "simulator", "arrows": ["simulator>state"]},
        {"id": "read", "block": "state", "arrows": ["state>energy_rapp"]},
        {"id": "decide", "block": "energy_rapp", "arrows": []},
        {"id": "policy", "block": "energy_rapp", "arrows": ["energy_rapp>a1"]},
        {"id": "prepare", "block": "energy_xapp", "arrows": ["a1>energy_xapp", "state>energy_xapp"]},
        {"id": "test", "block": "guard", "arrows": ["energy_xapp>guard", "simulator>guard"]},
        {"id": "send", "block": "energy_xapp", "arrows": ["energy_xapp>e2"]},
        {"id": "apply", "block": "e2", "arrows": ["e2>simulator"]},
    ],
    "healing": [
        {"id": "measure", "block": "simulator", "arrows": ["simulator>state"]},
        {"id": "read", "block": "state", "arrows": ["state>healing_rapp"]},
        {"id": "detect", "block": "healing_rapp", "arrows": []},
        {"id": "policy", "block": "healing_rapp", "arrows": ["healing_rapp>a1"]},
        {"id": "prepare", "block": "healing_xapp", "arrows": ["a1>healing_xapp", "state>healing_xapp"]},
        {"id": "test", "block": "guard", "arrows": ["healing_xapp>guard", "simulator>guard"]},
        {"id": "send", "block": "healing_xapp", "arrows": ["healing_xapp>e2", "e2>simulator"]},
        {"id": "end", "block": "healing_xapp",
         "arrows": ["state>healing_xapp", "healing_xapp>e2", "e2>simulator"]},
    ],
    "intent": [
        {"id": "write", "block": "dashboard", "arrows": ["dashboard>parser"]},
        {"id": "check", "block": "parser", "arrows": ["parser>validator"]},
        {"id": "limits", "block": "guard", "arrows": ["validator>guard"]},
        {"id": "compare", "block": "dashboard", "arrows": []},
    ],
    "request": [
        {"id": "ask", "block": "dashboard", "arrows": ["dashboard>a1"]},
        {"id": "prepare", "block": "energy_xapp", "arrows": ["a1>energy_xapp", "state>energy_xapp"]},
        {"id": "test", "block": "guard", "arrows": ["energy_xapp>guard", "simulator>guard"]},
        {"id": "send", "block": "energy_xapp", "arrows": ["energy_xapp>e2", "e2>simulator"]},
    ],
}


def describe_architecture() -> dict:
    """Return what the page needs to draw."""
    return {"blocks": BLOCKS, "flows": FLOWS}

#!/usr/bin/env python3
"""Check every workflow that BlockFlow Studio can run (a label in `.blockflow/`).

A label is one JSON file in `.blockflow/`, named `<id>.json`. The whole file is
the manifest (schema 1). It is not stored in the workflows under `workflows/`,
because the website publishes those. At boot, src/hooks/pre_launch.sh copies the
labels to ComfyUI, where Studio reads them.

Studio runs the API graph stored in the label (`api`), not the UI graph ComfyUI
shows, so the two must stay in sync. Only ComfyUI can convert one into the
other, so this does not try. tools/blockflow_exports.json has one entry per
label id: the UI workflow it was exported from, a hash of that UI graph, and a
hash of the label's api. Changing either one fails until someone exports again
and updates the hashes.

The hash leaves out only what is known not to affect the result (the sets
below). Anything else, including fields this file has never seen, counts.

It also checks each label against schema 1, its models against
src/models_registry.json, and the api's nodes against the UI graph. It cannot
tell whether an export was really made from this graph, or whether it runs.
No workflow under workflows/ may have `extra.blockflow`: it would be published.

A MiniMaxH3ReferencePack must not call OpenRouter or hold a key in api, even
though the UI graph may use OpenRouter. Studio writes the prompt itself.

Run: python3 tools/check_blockflow.py [--update]
  --update  only rewrites tools/blockflow_exports.json; run the check after it
Stdlib only. No network, no ComfyUI.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[1]
LABELS = ".blockflow"
HASHES = "tools/blockflow_exports.json"
REEXPORT = (
    "Open the workflow in ComfyUI, choose Export (API), replace the label's "
    "api with that export (in a MiniMaxH3ReferencePack, set "
    "prompt_provider to none and clear openrouter_api_key, system_prompt and "
    "direction, and never leave a key in any node), check the rest of "
    "the label, "
    "then run: python3 tools/check_blockflow.py --update"
)

# Same list as the shared runtime validator.
MODEL_EXTS = (".safetensors", ".bin", ".onnx", ".pth", ".ckpt", ".pt", ".gguf")
MAX_SAFE_INTEGER = 2**53 - 1
MAX_OPTIONS = 200
MUTED, BYPASSED = 2, 4
LORA_NODE = "Power Lora Loader (rgthree)"  # the only type Studio supports
# The only input that takes several files, and how many of each kind.
REFERENCE_NODE, REFERENCE_INPUT = "MiniMaxH3ReferencePack", "references_json"
MAX_REFERENCES = {"image": 9, "video": 3, "audio": 3}

# Left out of the UI graph's hash. Notes have no links and never run. Node
# order is layout too: clicking a node moves it, and adding a note renumbers it.
NOTES = {"Note", "MarkdownNote"}
LAYOUT_ROOT = {"id", "revision", "last_node_id", "last_link_id", "groups"}
LAYOUT_EXTRA = {"ds", "frontendVersion"}
# A subgraph's id says which definition an instance uses, so it stays.
LAYOUT_SUBGRAPH = (LAYOUT_ROOT - {"id"}) | {"state", "inputNode", "outputNode"}
LAYOUT_NODE = {"pos", "size", "color", "bgcolor", "flags", "order"}


# ------------------------------------------------------------------ hashes ---

def digest(value) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def without(value: dict, keys: set) -> dict:
    return {k: v for k, v in value.items() if k not in keys}


def subgraphs(doc: dict) -> list:
    return (doc.get("definitions") or {}).get("subgraphs") or []


def clean(graph: dict, layout: set) -> dict:
    cleaned = without(graph, layout)
    cleaned["extra"] = without(graph.get("extra") or {}, LAYOUT_EXTRA)
    cleaned["nodes"] = sorted((without(n, LAYOUT_NODE) for n in graph["nodes"]
                               if n["type"] not in NOTES), key=digest)
    cleaned["links"] = sorted(graph.get("links") or [], key=digest)
    return cleaned


def graph_hash(doc: dict) -> str:
    graph = clean(doc, LAYOUT_ROOT)
    if subgraphs(doc):
        definitions = []
        for subgraph in subgraphs(doc):
            cleaned = clean(subgraph, LAYOUT_SUBGRAPH)
            for side in ("inputs", "outputs"):  # their order matters, not their position
                cleaned[side] = [without(s, {"pos"}) for s in subgraph.get(side) or []]
            definitions.append(cleaned)
        graph["definitions"] = {**doc["definitions"],
                                "subgraphs": sorted(definitions, key=digest)}
    return digest(graph)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def labels(root: Path) -> dict:
    """{id: label} for every file in .blockflow/. The id is the file name."""
    return {path.stem: load(path) for path in sorted((root / LABELS).glob("*.json"))}


def published(root: Path) -> list:
    """Workflows under workflows/ that carry extra.blockflow (they must not)."""
    found = []
    for path in sorted((root / "workflows").rglob("*.json")):
        doc = load(path)
        extra = doc.get("extra") if isinstance(doc, dict) else None
        if isinstance(extra, dict) and "blockflow" in extra:
            found.append(path.relative_to(root).as_posix())
    return found


def hashes_of(doc: dict, label) -> dict:
    api = label.get("api") if isinstance(label, dict) else None
    return {"ui_graph": graph_hash(doc), "api": digest(api)}


def recorded(root: Path) -> dict:
    path = root / HASHES
    return json.loads(path.read_text()) if path.is_file() else {}


def update(root: Path) -> list:
    """Rewrite the hash file. Returns the label ids whose entry changed.

    An entry keeps its `workflow`. One with no label is dropped. A label with no
    entry is not added: only a person can say which workflow it came from.
    """
    old, found = recorded(root), labels(root)
    new = {}
    for label_id, entry in old.items():
        workflow = root / entry.get("workflow", "")
        if label_id in found and workflow.is_file():
            new[label_id] = {"workflow": entry["workflow"],
                             **hashes_of(load(workflow), found[label_id])}
        elif label_id in found:
            new[label_id] = entry
    (root / HASHES).write_text(json.dumps(new, indent=2, ensure_ascii=False) + "\n")
    return sorted(n for n in old.keys() | new.keys() if old.get(n) != new.get(n))


# ---------------------------------------------------------------- manifest ---

class Invalid(ValueError):
    pass


def need(ok, message: str) -> None:
    if not ok:
        raise Invalid(message)


def fields(value, where: str, required: tuple, optional: tuple = ()) -> None:
    need(isinstance(value, dict), f"{where} must be an object")
    missing = [k for k in required if k not in value]
    need(not missing, f"{where} is missing {', '.join(missing)}")
    unknown = sorted(set(value) - set(required) - set(optional))
    need(not unknown, f"{where} has an unknown field: {', '.join(unknown)}")


def text(value, where: str) -> None:
    need(isinstance(value, str) and value.strip(), f"{where} must be text")


def name(value, where: str, pattern: str) -> None:
    need(isinstance(value, str) and re.fullmatch(pattern, value),
         f"{where} is not a valid name")


def integer(value, where: str, low: int, high: int) -> None:
    need(type(value) is int and low <= value <= high,  # a bool is not a number here
         f"{where} must be a whole number from {low} to {high}")


def number(value, where: str, low: float, high: float) -> None:
    need(type(value) in (int, float) and low <= value <= high,  # also refuses NaN
         f"{where} must be a number from {low} to {high}")


def one_of(value, where: str, allowed) -> None:
    need(isinstance(value, str) and value in allowed,
         f"{where} must be one of {', '.join(allowed)}")


def unique(values: list, message: str) -> None:
    need(len(set(values)) == len(values), message)


def listed(value, where: str) -> list:
    need(isinstance(value, list), f"{where} must be a list")
    return [(f"{where}[{i}]", entry) for i, entry in enumerate(value)]


def node_in(value, where: str, api: dict) -> None:
    need(isinstance(value, str) and value in api, f"{where} is not a node in api")


def check_input(entry, where: str, api: dict) -> None:
    fields(entry, where, ("name", "kind", "node", "input", "min", "max"), ("mention", "as"))
    check_field(entry, where, api)
    kind = entry["kind"]
    one_of(kind, f"{where}.kind", ("text", *MAX_REFERENCES))
    limit = 1
    if "as" in entry:
        one_of(entry["as"], f"{where}.as", ("references",))
        need(kind != "text", f"{where}.as is only for files")
        need(api[entry["node"]]["class_type"] == REFERENCE_NODE
             and entry["input"] == REFERENCE_INPUT,
             f"{where}: references must use a {REFERENCE_NODE} node's {REFERENCE_INPUT}")
        limit = MAX_REFERENCES[kind]
    integer(entry["max"], f"{where}.max", 1, limit)
    integer(entry["min"], f"{where}.min", 0, entry["max"])
    if entry.get("mention") is not None:
        need(kind != "text", f"{where}.mention is only for files")
        text(entry["mention"], f"{where}.mention")
        need(entry["max"] == 1 or "{n}" in entry["mention"],
             f"{where}.mention needs {{n}}, the file's number")


CONTROL_FIELDS = {
    "select": (("options", "default"), ("values",)),
    "integer": (("min", "max", "default"), ("unit",)),
    "seed": (("min", "max"), ()),
}


def check_field(entry: dict, where: str, api: dict) -> None:
    """What inputs and controls share: a name and a target in api."""
    name(entry["name"], f"{where}.name", r"[a-z][a-z0-9_]{0,63}")
    node_in(entry["node"], f"{where}.node", api)
    need(isinstance(entry["input"], str)
         and entry["input"] in api[entry["node"]]["inputs"],
         f"{where}.input is not an input of that node in api")


def check_control(entry, where: str, api: dict) -> None:
    need(isinstance(entry, dict), f"{where} must be an object")
    kind = entry.get("type")
    one_of(kind, f"{where}.type", CONTROL_FIELDS)
    required, optional = CONTROL_FIELDS[kind]
    fields(entry, where, ("name", "type", "label", "node", "input", *required), optional)
    check_field(entry, where, api)
    text(entry["label"], f"{where}.label")
    if kind == "select":
        for spot, option in listed(entry["options"], f"{where}.options"):
            text(option, spot)
        unique(entry["options"], f"{where}.options must be unique")
        need(entry["default"] in entry["options"],
             f"{where}.default must be one of the options")
        if "values" in entry:  # the number each option sends to the graph
            need(len(entry["options"]) <= MAX_OPTIONS, f"{where}.options has too many entries")
            for spot, value in listed(entry["values"], f"{where}.values"):
                number(value, spot, -sys.float_info.max, sys.float_info.max)
            need(len(entry["values"]) <= MAX_OPTIONS, f"{where}.values has too many entries")
            unique(entry["values"], f"{where}.values must not repeat")
            need(len(entry["values"]) == len(entry["options"]),
                 f"{where}.values must have one number for each option")
        return
    integer(entry["min"], f"{where}.min",
            0 if kind == "seed" else -MAX_SAFE_INTEGER, MAX_SAFE_INTEGER)
    integer(entry["max"], f"{where}.max", entry["min"], MAX_SAFE_INTEGER)
    if kind == "integer":
        integer(entry["default"], f"{where}.default", entry["min"], entry["max"])
        if entry.get("unit") is not None:
            text(entry["unit"], f"{where}.unit")


def is_lora_slot(key: str) -> bool:
    return key.lower().startswith("lora_")


def check_loras(loras, block: dict) -> None:
    api = block["api"]
    fields(loras, "loras", ("node", "max", "strength"))
    node_in(loras["node"], "loras.node", api)
    node = api[loras["node"]]
    need(node["class_type"] == LORA_NODE, f"loras.node must be a {LORA_NODE} node")
    integer(loras["max"], "loras.max", 1, 16)
    strength = loras["strength"]
    fields(strength, "loras.strength", ("min", "max", "step", "default"))
    low, high = strength["min"], strength["max"]
    number(low, "loras.strength.min", -10, 10)
    number(high, "loras.strength.max", -10, 10)
    need(low < high, "loras.strength: min must be below max")
    number(strength["default"], "loras.strength.default", -10, 10)
    need(low <= strength["default"] <= high,
         "loras.strength: default must be from min to max")
    number(strength["step"], "loras.strength.step", 0, 20)
    need(0 < strength["step"] <= high - low,
         "loras.strength: step must be above 0 and at most max - min")
    for entry in block["inputs"] + block["controls"]:
        need(entry["node"] != loras["node"] or not is_lora_slot(entry["input"]),
             f"{entry['name']} sets a LoRA slot of the loras node; only loras may")
    for key, value in node["inputs"].items():
        need(not is_lora_slot(key) or (isinstance(value, dict) and value.get("on") is False),
             f"api node {loras['node']} has {key} enabled. Studio removes it before "
             f"each run, so the default result would differ from ComfyUI's. Turn it "
             f"off in ComfyUI. {REEXPORT}")


def check_manifest(block) -> None:
    """Schema 1. Raises Invalid for the first problem."""
    fields(block, "label", (
        "schema", "id", "version", "title", "api", "inputs", "controls",
        "output", "stages", "models"), ("loras", "min_files"))
    need(type(block["schema"]) is int and block["schema"] == 1, "schema must be 1")
    name(block["id"], "id", r"[a-z0-9][a-z0-9-]{0,63}")
    integer(block["version"], "version", 1, MAX_SAFE_INTEGER)
    text(block["title"], "title")

    api = block["api"]
    need(isinstance(api, dict) and api, "api must be a workflow in API format")
    for node_id, node in api.items():
        need(isinstance(node, dict) and isinstance(node.get("inputs"), dict),
             f"api node {node_id} has no inputs object")
        text(node.get("class_type"), f"api node {node_id}: class_type")

    for where, entry in listed(block["inputs"], "inputs"):
        check_input(entry, where, api)
    for where, entry in listed(block["controls"], "controls"):
        check_control(entry, where, api)
    unique([e["kind"] for e in block["inputs"]],
           "inputs: Studio takes at most one input of each kind")
    settable = block["inputs"] + block["controls"]
    unique([e["name"] for e in settable], "inputs and controls: names must be unique")
    # Reference inputs of different kinds share one target; nothing else may.
    shared = {(e["node"], e["input"]) for e in block["inputs"] if "as" in e}
    unique([*shared, *((e["node"], e["input"]) for e in settable if "as" not in e)],
           "inputs and controls set the same node input twice")
    integer(block.get("min_files", 0), "min_files", 0,
            sum(e["max"] for e in block["inputs"] if e["kind"] != "text"))

    fields(block["output"], "output", ("kind", "node"))
    one_of(block["output"]["kind"], "output.kind", ("image", "video"))
    node_in(block["output"]["node"], "output.node", api)
    need(isinstance(block["stages"], dict), "stages must be an object")
    for node_id, label in block["stages"].items():
        node_in(node_id, f"stages: {node_id}", api)
        text(label, f"stages: the label of {node_id}")
    for where, entry in listed(block["models"], "models"):
        fields(entry, where, ("folder", "name"))
        name(entry["folder"], f"{where}.folder", r"[0-9A-Za-z_][0-9A-Za-z_.-]{0,63}")
        text(entry["name"], f"{where}.name")
    unique([(e["folder"], e["name"]) for e in block["models"]], "models must be unique")
    if "loras" in block:
        check_loras(block["loras"], block)


# ------------------------------------------------------- models and graph ---

def model_files(value):
    """Every model filename in an api value. Skips a LoRA slot that is off."""
    if isinstance(value, dict):
        if "lora" in value and value.get("on") is False:
            return
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            yield from model_files(item)
    elif (isinstance(value, str) and value.lower().endswith(MODEL_EXTS)
          and "\n" not in value and "\r" not in value and "://" not in value):
        yield value


def check_models(block: dict, registry: dict) -> list:
    used = set(model_files([n["inputs"] for n in block["api"].values()]))
    names = {m["name"] for m in block["models"]}
    errors = [f"{n} is used in api but not listed under models" for n in sorted(used - names)]
    errors += [f"{n} is listed but not used in api" for n in sorted(names - used)]
    for model in block["models"]:
        path = PurePosixPath(model["folder"], model["name"])
        entry = registry.get(path.name)
        if entry is None:
            errors.append(f"{path.name} is not in src/models_registry.json")
        elif entry["subdir"] != str(path.parent):
            errors.append(f"{path.name} is listed in {path.parent}, "
                          f"but the registry has {entry['subdir']}")
    return errors


def check_references(api: dict) -> list:
    """Never prints the value: it could be a key."""
    errors = []
    for node_id, node in api.items():
        if node["class_type"] != REFERENCE_NODE:
            continue
        if node["inputs"].get("prompt_provider") != "none":
            errors.append(f"api node {node_id}: prompt_provider must be \"none\", "
                          f"so Studio never calls OpenRouter")
        if node["inputs"].get("openrouter_api_key") != "":
            errors.append(f"api node {node_id}: openrouter_api_key must be empty")
    return errors


def ui_nodes(nodes: list, definitions: dict, prefix: str = "", off: bool = False):
    """(api id, node, off) for every node, inside subgraphs too.

    A node in a subgraph is "<instance id>:<inner id>", at any depth. It is off
    when it, or any instance around it, is muted or bypassed. The converter
    replaces an instance with its inner nodes, so it has no id of its own.
    """
    for node in nodes:
        node_id = f"{prefix}{node['id']}"
        node_off = off or node.get("mode") in (MUTED, BYPASSED)
        if node["type"] in definitions:
            yield from ui_nodes(definitions[node["type"]]["nodes"], definitions,
                                f"{node_id}:", node_off)
        else:
            yield node_id, node, node_off


def check_api_nodes(doc: dict, api: dict) -> list:
    errors = []
    definitions = {s["id"]: s for s in subgraphs(doc)}
    nodes = {i: (node, off) for i, node, off in ui_nodes(doc["nodes"], definitions)}
    for node_id, entry in api.items():
        node, off = nodes.get(node_id, (None, False))
        if node is None:
            errors.append(f"api node {node_id} is not in the UI graph")
            continue
        if node["type"] != entry["class_type"]:
            errors.append(f"api node {node_id} is {entry['class_type']}, "
                          f"but {node['type']} in the UI graph")
        if off:
            errors.append(f"api node {node_id} is muted or bypassed in the UI graph")
        for value in entry["inputs"].values():
            if (isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)
                    and type(value[1]) is int and value[0] not in api):
                errors.append(f"api node {node_id} links to node {value[0]}, "
                              f"which is not in api")
    return errors


def check_hashes(doc: dict, label, entry: dict) -> list:
    if "ui_graph" not in entry or "api" not in entry:
        return [f"has no recorded hashes in {HASHES}. {REEXPORT}"]
    new = hashes_of(doc, label)
    errors = []
    if new["ui_graph"] != entry["ui_graph"]:
        errors.append(f"the UI graph changed since the API export. {REEXPORT}")
    if new["api"] != entry["api"]:
        errors.append(f"api changed without updating its hash. If it isn't a new "
                      f"export of this UI graph, export it again. {REEXPORT}")
    return errors


def check_pairing(root: Path, label_id: str, entry) -> tuple:
    """(workflow doc or None, errors) for the entry that pairs a label with its workflow."""
    if entry is None:
        return None, [f"has no entry in {HASHES}. Add \"{label_id}\": "
                      f"{{\"workflow\": \"workflows/...json\"}} for the workflow it was "
                      f"exported from, then run: python3 tools/check_blockflow.py --update"]
    name = entry.get("workflow") if isinstance(entry, dict) else None
    if not isinstance(name, str) or not (root / name).is_file():
        return None, [f"its workflow {name!r} in {HASHES} is missing. Fix the path in "
                      f"that entry, or restore the workflow"]
    return load(root / name), []


def check_repo(root: Path) -> list:
    registry = json.loads((root / "src/models_registry.json").read_text())
    old, found = recorded(root), labels(root)
    errors = []
    for label_id, label in found.items():
        where = f"{LABELS}/{label_id}.json"
        doc, problems = check_pairing(root, label_id, old.get(label_id))
        try:
            check_manifest(label)
            need(label["id"] == label_id, f"id must be {label_id}, the file name")
            problems += check_models(label, registry) + check_references(label["api"])
            if doc is not None:
                problems += (check_api_nodes(doc, label["api"])
                             + check_hashes(doc, label, old[label_id]))
        except Invalid as e:
            problems.append(str(e))
        errors += [f"{where}: {e}" for e in problems]
    errors += [f"{HASHES}: \"{label_id}\" has no label in {LABELS}/. Add {label_id}.json, "
               f"or run: python3 tools/check_blockflow.py --update"
               for label_id in sorted(old.keys() - found.keys())]
    errors += [f"{path}: has extra.blockflow, and the website publishes this file. "
               f"Move that to {LABELS}/<id>.json" for path in published(root)]
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the labels in .blockflow/.")
    parser.add_argument("--update", action="store_true",
                        help=f"only rewrite {HASHES}, after a new API export")
    if parser.parse_args().update:
        old = recorded(REPO)
        changed = update(REPO)
        new = recorded(REPO)
        for label_id in changed:
            print(f"updated {label_id}")
            if label_id in old and label_id in new and old[label_id].get("api") == new[label_id]["api"]:
                print("  ⚠️  The UI graph changed but api did not. That is only right "
                      "if a new export gives the same api.")
        print(f"{len(changed)} change(s) in {HASHES}. Now run the check without --update.")
        return 0
    errors = check_repo(REPO)
    for error in errors:
        print(f"❌ {error}")
    if not errors:
        print(f"✅ {len(labels(REPO))} BlockFlow label(s): manifest, models and "
              f"recorded export agree")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Self-check: check_blockflow.py catches each way a manifest can go wrong.

Every case edits a small valid workflow in a throwaway repo, so a failure
here is about the check, not about a shipped workflow. tools/check_blockflow.py
itself checks the shipped ones.

Run: python3 tools/test_check_blockflow.py
Stdlib only, no pytest. No network, no ComfyUI.
"""
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_blockflow as check  # noqa: E402

NAME = "workflows/Test/example.json"
REGISTRY = {
    "dit.safetensors": {"url": "https://h/dit", "subdir": "diffusion_models"},
    "style.safetensors": {"url": "https://h/style", "subdir": "loras/h3"},
    "spare.safetensors": {"url": "https://h/spare", "subdir": "vae"},
}


def workflow() -> dict:
    """1 loader -> 2 LoRA slots -> (4 bypassed) -> 3 save; 5 is a note."""
    nodes = [
        {"id": 1, "type": "UNETLoader", "mode": 0, "widgets_values": ["dit.safetensors"]},
        {"id": 2, "type": "Power Lora Loader (rgthree)", "mode": 0},
        {"id": 3, "type": "SaveVideo", "mode": 0, "widgets_values": ["a", "x", 5, 7]},
        {"id": 4, "type": "Extra", "mode": 4},
        {"id": 5, "type": "MarkdownNote", "mode": 0, "widgets_values": ["hello"]},
    ]
    for order, node in enumerate(nodes):
        node.update(pos=[0, 0], size=[10, 10], flags={}, order=order)
    api = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "dit.safetensors"}},
        "2": {"class_type": "Power Lora Loader (rgthree)", "inputs": {
            "model": ["1", 0],
            "lora_1": {"on": True, "lora": "h3/style.safetensors", "strength": 1},
            "lora_2": {"on": False, "lora": "Your_LoRA.safetensors", "strength": 1}}},
        "3": {"class_type": "SaveVideo", "inputs": {
            "model": ["2", 0], "text": "a", "ratio": "x", "length": 5, "seed": 7}},
    }
    return {
        "id": "w", "revision": 0, "last_node_id": 5, "last_link_id": 3,
        "nodes": nodes,
        "links": [[1, 1, 0, 2, 0, "MODEL"], [2, 2, 0, 4, 0, "MODEL"],
                  [3, 4, 0, 3, 0, "MODEL"]],
        "groups": [{"title": "G", "bounding": [0, 0, 1, 1], "color": "#111"}],
        "config": {}, "version": 0.4,
        "extra": {"ds": {"scale": 1, "offset": [0, 0]}, "VHS_KeepIntermediate": True, "blockflow": {
            "schema": 1, "id": "example", "version": 1, "title": "Example", "api": api,
            "inputs": [{"name": "prompt", "kind": "text", "node": "3",
                        "input": "text", "min": 1, "max": 1}],
            "controls": [
                {"name": "ratio", "type": "select", "label": "Ratio", "node": "3",
                 "input": "ratio", "options": ["x", "y"], "default": "x"},
                {"name": "length", "type": "integer", "label": "Length", "unit": "s",
                 "node": "3", "input": "length", "min": 1, "max": 15, "default": 5},
                {"name": "seed", "type": "seed", "label": "Seed", "node": "3",
                 "input": "seed", "min": 0, "max": 2**53 - 1}],
            "output": {"kind": "video", "node": "3"},
            "stages": {"1": "Loading", "3": "Saving"},
            "models": [{"folder": "diffusion_models", "name": "dit.safetensors"},
                       {"folder": "loras", "name": "h3/style.safetensors"}]}},
    }


class Repo(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for folder in ("src", "tools", "workflows/Test", ".blockflow"):
            (self.root / folder).mkdir(parents=True)
        (self.root / "src/models_registry.json").write_text(json.dumps(REGISTRY))
        (self.root / check.HASHES).write_text(json.dumps({"example": {"workflow": NAME}}))
        self.doc = workflow()
        self.block = self.doc["extra"]["blockflow"]
        self.api = self.block["api"]
        self.save()
        check.update(self.root)

    def save(self):
        """self.doc holds the UI graph with its label in extra.blockflow, for
        convenience. On disk the label is its own file, as in the template."""
        ui = copy.deepcopy(self.doc)
        label = ui["extra"].pop("blockflow", None)
        (self.root / NAME).write_text(json.dumps(ui))
        (self.root / ".blockflow/example.json").write_text(json.dumps(label))

    def errors(self) -> str:
        self.save()
        return "\n".join(check.check_repo(self.root))

    def assert_manifest_error(self, text: str):
        """A manifest problem, reported by its own rule and not by a hash."""
        self.save()
        check.update(self.root)
        self.assertIn(text, self.errors())


class Manifest(Repo):
    def test_valid_repo_passes(self):
        self.assertEqual(self.errors(), "")

    def test_unlabelled_workflow_is_ignored(self):
        (self.root / "workflows/Test/plain.json").write_text('{"nodes": []}')
        self.assertEqual(self.errors(), "")

    def test_label_left_in_a_published_workflow(self):
        (self.root / "workflows/Test/leak.json").write_text(
            json.dumps({"nodes": [], "extra": {"blockflow": {}}}))
        self.assertIn("workflows/Test/leak.json: has extra.blockflow", self.errors())

    def test_select_values(self):
        def values(*numbers):
            return lambda b: b["controls"][0].update(values=list(numbers))

        cases = {
            "fewer values than options": (values(1), "one number for each option"),
            "more values than options": (values(1, 2, 3), "one number for each option"),
            "repeated values": (values(1, 1.0), "values must not repeat"),
            "a value as text": (values(1, "2"), "values[1]"),
            "a value as a bool": (values(1, True), "values[1]"),
            "a value that is not a number": (values(1, float("nan")), "values[1]"),
            "values not a list": (lambda b: b["controls"][0].update(values=1),
                                  "values must be a list"),
            "values on an integer": (lambda b: b["controls"][1].update(values=[1]),
                                     "controls[1] has an unknown field: values"),
        }
        for label, (edit, expected) in cases.items():
            with self.subTest(label):
                self.doc = workflow()
                edit(self.doc["extra"]["blockflow"])
                self.assert_manifest_error(expected)
        for numbers in ([0.5, 1], [-1.5, 0]):
            with self.subTest(numbers=numbers):
                self.doc = workflow()
                values(*numbers)(self.doc["extra"]["blockflow"])
                self.save()
                check.update(self.root)
                self.assertEqual(self.errors(), "")
        with self.subTest("more than 200 options"):
            self.doc = workflow()
            control = self.doc["extra"]["blockflow"]["controls"][0]
            control.update(options=[str(i) for i in range(201)], default="0",
                           values=list(range(201)))
            self.assert_manifest_error("too many entries")

    def test_schema_violations(self):
        def put(*path, value):
            def edit(block):
                for key in path[:-1]:
                    block = block[key]
                block[path[-1]] = value
            return edit

        cases = {
            "unknown top-level field": (put("ui_hash", value="x"), "unknown field"),
            "missing field": (lambda b: b.pop("stages"), "missing stages"),
            "wrong schema": (put("schema", value=2), "schema must be 1"),
            "schema as a bool": (put("schema", value=True), "schema must be 1"),
            "bad id": (put("id", value="Bad Id"), "id is not a valid name"),
            "version zero": (put("version", value=0), "version"),
            "empty title": (put("title", value=" "), "title must be text"),
            "empty api": (put("api", value={}), "api must be"),
            "node without inputs": (put("api", "1", value={"class_type": "X"}), "api node 1"),
            "inputs not a list": (put("inputs", value={}), "inputs must be a list"),
            "entry not an object": (put("models", 0, value="x"), "models[0] must be an object"),
            "unknown input field": (put("inputs", 0, "extra", value=1), "unknown field"),
            "bad input kind": (put("inputs", 0, "kind", value="file"), "inputs[0].kind"),
            "old required field": (put("inputs", 0, "required", value=True), "unknown field"),
            "input min above max": (put("inputs", 0, "min", value=2), "inputs[0].min"),
            "two prompts": (put("inputs", 0, "max", value=2), "inputs[0].max"),
            "mention on a prompt": (put("inputs", 0, "mention", value="<P>"), "only for files"),
            "references on a prompt": (put("inputs", 0, "as", value="references"), "only for files"),
            "min_files without files": (put("min_files", value=1), "min_files"),
            "bad control type": (put("controls", 0, "type", value="text"), "controls[0].type"),
            "unhashable control type": (put("controls", 0, "type", value=[]), "controls[0].type"),
            "field of another control": (put("controls", 2, "default", value=1), "unknown field"),
            "default not an option": (put("controls", 0, "default", value="z"), "controls[0].default"),
            "repeated options": (put("controls", 0, "options", value=["x", "x"]), "controls[0].options"),
            "fractional limit": (put("controls", 1, "max", value=1.5), "controls[1].max"),
            "default past the limit": (put("controls", 1, "default", value=16), "controls[1].default"),
            "limits reversed": (put("controls", 1, "min", value=20), "controls[1].max"),
            "unit not text": (put("controls", 1, "unit", value=3), "controls[1].unit"),
            "negative seed": (put("controls", 2, "min", value=-1), "controls[2].min"),
            "seed past 2^53-1": (put("controls", 2, "max", value=2**53), "controls[2].max"),
            "repeated name": (put("controls", 0, "name", value="prompt"), "names must be unique"),
            "same target twice": (put("controls", 0, "input", value="text"), "same node input twice"),
            "bad output kind": (put("output", "kind", value="audio"), "output.kind"),
            "empty stage label": (put("stages", "1", value=""), "stages"),
            "repeated model": (lambda b: b["models"].append(b["models"][0]), "models must be unique"),
            "bad model folder": (put("models", 0, "folder", value="../vae"), "models[0].folder"),
        }
        for label, (edit, expected) in cases.items():
            with self.subTest(label):
                self.doc = workflow()
                edit(self.doc["extra"]["blockflow"])
                self.assert_manifest_error(expected)

    def test_manifest_that_is_not_an_object(self):
        for value in (None, [], "x"):
            with self.subTest(value=value):
                self.doc["extra"]["blockflow"] = value
                self.assertIn("must be an object", self.errors())

    def test_second_input_of_one_kind(self):
        self.api["3"]["inputs"]["more"] = "b"
        self.block["inputs"].append({"name": "more", "kind": "text", "node": "3",
                                     "input": "more", "min": 0, "max": 1})
        self.assert_manifest_error("one input of each kind")

    def test_names_missing_from_api(self):
        cases = {
            "input node": (("inputs", 0, "node"), "99"),
            "input name": (("inputs", 0, "input"), "nope"),
            "control node": (("controls", 1, "node"), "99"),
            "control name": (("controls", 1, "input"), "nope"),
            "output node": (("output", "node"), "99"),
        }
        for label, (path, value) in cases.items():
            with self.subTest(label):
                self.doc = workflow()
                target = self.doc["extra"]["blockflow"]
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                self.assert_manifest_error("in api")
        with self.subTest("stage"):
            self.doc = workflow()
            self.doc["extra"]["blockflow"]["stages"]["99"] = "Ghost"
            self.assert_manifest_error("stages: 99 is not a node in api")


class Models(Repo):
    def test_api_model_not_listed(self):
        self.block["models"].pop()
        self.assert_manifest_error("h3/style.safetensors is used in api but not listed")

    def test_listed_model_not_in_api(self):
        self.block["models"].append({"folder": "vae", "name": "spare.safetensors"})
        self.assert_manifest_error("spare.safetensors is listed but not used in api")

    def test_listed_model_not_in_registry(self):
        self.api["1"]["inputs"]["unet_name"] = "new.safetensors"
        self.block["models"][0]["name"] = "new.safetensors"
        self.assert_manifest_error("new.safetensors is not in src/models_registry.json")

    def test_listed_model_in_another_folder(self):
        self.block["models"][0]["folder"] = "vae"
        self.assert_manifest_error("registry has diffusion_models")

    def test_model_subfolder_must_match_too(self):
        self.api["2"]["inputs"]["lora_1"]["lora"] = "style.safetensors"
        self.block["models"][1]["name"] = "style.safetensors"
        self.assert_manifest_error("registry has loras/h3")

    def test_a_lora_slot_that_is_on_needs_its_model(self):
        self.api["2"]["inputs"]["lora_2"]["on"] = True
        self.assert_manifest_error("Your_LoRA.safetensors is used in api but not listed")

    def test_prompt_text_is_not_a_model(self):
        self.api["3"]["inputs"]["text"] = "See https://h/x.safetensors"
        self.save()
        check.update(self.root)
        self.assertEqual(self.errors(), "")


class Loras(Repo):
    """With `loras`, Studio deletes every lora_* input and adds the user's own."""

    def setUp(self):
        super().setUp()
        self.reset()

    def reset(self):
        self.doc = workflow()
        self.block = self.doc["extra"]["blockflow"]
        self.api = self.block["api"]
        self.slots = self.api["2"]["inputs"]
        self.slots["lora_1"]["on"] = False
        self.block["models"].pop()
        self.block["loras"] = {"node": "2", "max": 8, "strength": {
            "min": -2, "max": 2, "step": 0.05, "default": 1}}

    def test_disabled_placeholders_are_not_models(self):
        self.save()
        check.update(self.root)
        self.assertEqual(self.errors(), "")

    def test_bad_sections(self):
        def strength(**values):
            return lambda loras: loras["strength"].update(values)

        cases = {
            "node not in api": (lambda l: l.update(node="99"), "loras.node is not a node in api"),
            "another loader type": (lambda l: l.update(node="1"),
                                    "must be a Power Lora Loader (rgthree) node"),
            "unknown field": (lambda l: l.update(extra=1), "unknown field"),
            "missing field": (lambda l: l.pop("max"), "missing max"),
            "max zero": (lambda l: l.update(max=0), "loras.max"),
            "max 17": (lambda l: l.update(max=17), "loras.max"),
            "max as a bool": (lambda l: l.update(max=True), "loras.max"),
            "max as a fraction": (lambda l: l.update(max=8.0), "loras.max"),
            "strength not an object": (lambda l: l.update(strength=1), "loras.strength must be an object"),
            "unknown strength field": (strength(unit="x"), "unknown field"),
            "strength as a bool": (strength(default=True), "loras.strength.default"),
            "strength as text": (strength(min="-2"), "loras.strength.min"),
            "not a number": (strength(step=float("nan")), "loras.strength.step"),
            "infinite": (strength(max=float("inf")), "loras.strength.max"),
            "too large an integer": (strength(max=10**400), "loras.strength.max"),
            "below -10": (strength(min=-10.5), "loras.strength.min"),
            "above 10": (strength(max=10.5), "loras.strength.max"),
            "min equals max": (strength(min=1, max=1), "min must be below max"),
            "default outside": (strength(default=3), "default must be from min to max"),
            "step zero": (strength(step=0), "step must be above 0"),
            "step too large": (strength(step=4.5), "step must be above 0"),
        }
        for label, (edit, expected) in cases.items():
            with self.subTest(label):
                self.reset()
                edit(self.block["loras"])
                self.assert_manifest_error(expected)
        for value in (None, []):
            with self.subTest(loras=value):
                self.reset()
                self.block["loras"] = value
                self.assert_manifest_error("loras must be an object")

    def test_limits_themselves_are_allowed(self):
        for most, low, high, step in ((1, -10, 10, 20), (16, 0.5, 1.5, 1)):
            with self.subTest(max=most):
                self.reset()
                self.block["loras"] = {"node": "2", "max": most, "strength": {
                    "min": low, "max": high, "step": step, "default": high}}
                self.save()
                check.update(self.root)
                self.assertEqual(self.errors(), "")

    def test_enabled_lora_in_that_node(self):
        for key in ("lora_1", "LORA_1"):
            with self.subTest(key=key):
                self.reset()
                self.slots.pop("lora_1")
                self.slots[key] = {"on": True, "lora": "h3/style.safetensors", "strength": 1}
                self.block["models"].append(
                    {"folder": "loras", "name": "h3/style.safetensors"})
                self.assert_manifest_error("Studio removes it before each run")

    def test_slot_that_is_not_clearly_off(self):
        for value in (["1", 0], {"lora": "x"}, {"on": 0, "lora": "x"}):
            with self.subTest(value=value):
                self.reset()
                self.slots["lora_2"] = value
                self.assert_manifest_error("Studio removes it before each run")

    def test_no_input_or_control_may_set_a_slot(self):
        for group, index in (("inputs", 0), ("controls", 0)):
            for key in ("lora_1", "LORA_9"):
                with self.subTest(group=group, key=key):
                    self.reset()
                    self.slots[key] = {"on": False}
                    self.block[group][index].update(node="2", input=key)
                    self.assert_manifest_error("sets a LoRA slot of the loras node")


class Sync(Repo):
    def assert_stale(self):
        errors = self.errors()
        self.assertIn("changed since the API export", errors)
        for hint in ("Export (API)", "the label's api", "check_blockflow.py --update"):
            self.assertIn(hint, errors)

    def test_graph_changes_fail(self):
        edits = {
            "widget": lambda d: d["nodes"][0].update(widgets_values=["other"]),
            "mode": lambda d: d["nodes"][3].update(mode=0),
            "link": lambda d: d["links"].pop(),
            "type": lambda d: d["nodes"][2].update(type="Other"),
            "new node": lambda d: d["nodes"].append({"id": 9, "type": "X"}),
            "unknown node field": lambda d: d["nodes"][0].update(future=1),
            "unknown top-level field": lambda d: d.update(future=1),
            "extra setting": lambda d: d["extra"].update(VHS_KeepIntermediate=False),
        }
        for label, edit in edits.items():
            with self.subTest(label):
                self.doc = workflow()
                edit(self.doc)
                self.assert_stale()

    def test_layout_and_notes_do_not_matter(self):
        def layout(d):
            for node in d["nodes"]:
                node.update(pos=[9, 9], size=[1, 1], color="#222", bgcolor="#333",
                            flags={"collapsed": True}, order=50 - node["id"])
            d["groups"] = []
            d["extra"]["ds"] = {"scale": 2}
            d["extra"]["frontendVersion"] = "9"
            d["nodes"].reverse()
            d["links"].reverse()

        def add_note(d):
            d["nodes"].append({"id": 8, "type": "Note", "widgets_values": ["new"]})
            d.update(last_node_id=8, revision=3)

        edits = {
            "layout": layout,
            "note text": lambda d: d["nodes"][4].update(widgets_values=["bye"]),
            "new note": add_note,
            "manifest wording": lambda d: d["extra"]["blockflow"].update(title="Other"),
        }
        for label, edit in edits.items():
            with self.subTest(label):
                self.doc = workflow()
                edit(self.doc)
                self.assertEqual(self.errors(), "")

    def test_hashing_does_not_change_the_workflow(self):
        before = copy.deepcopy(self.doc)
        check.graph_hash(self.doc)
        self.assertEqual(self.doc, before)

    def test_api_edited_by_hand(self):
        self.api["3"]["inputs"]["text"] = "edited"
        self.assertIn("api changed without updating its hash", self.errors())

    def test_update_changes_only_the_hash_file(self):
        self.doc["nodes"][0]["widgets_values"] = ["other"]
        self.save()
        before = {p: p.read_bytes() for p in self.root.rglob("*.json")}
        self.assertEqual(check.update(self.root), ["example"])
        after = {p: p.read_bytes() for p in self.root.rglob("*.json")}
        changed = {p for p in after if before.get(p) != after[p]}
        self.assertEqual(changed, {self.root / check.HASHES})
        self.assertEqual(check.recorded(self.root)["example"]["workflow"], NAME)
        self.assertEqual(check.update(self.root), [], "second run changes nothing")


class Pairing(Repo):
    """Each label is paired with its UI workflow by an entry in blockflow_exports.json."""

    def entries(self, value):
        (self.root / check.HASHES).write_text(json.dumps(value))

    def test_label_without_an_entry(self):
        self.entries({})
        errors = self.errors()
        self.assertIn(".blockflow/example.json: has no entry in tools/blockflow_exports.json",
                      errors)
        self.assertIn('Add "example"', errors)
        self.assertEqual(check.update(self.root), [], "update cannot guess the workflow")
        self.assertEqual(check.recorded(self.root), {})

    def test_entry_whose_workflow_is_missing(self):
        (self.root / NAME).unlink()
        self.assertIn("workflows/Test/example.json' in tools/blockflow_exports.json is missing",
                      "\n".join(check.check_repo(self.root)))
        self.entries({"example": {}})
        self.assertIn("is missing", self.errors())

    def test_entry_without_a_label(self):
        (self.root / ".blockflow/example.json").unlink()
        errors = "\n".join(check.check_repo(self.root))
        self.assertIn('"example" has no label in .blockflow/', errors)
        self.assertEqual(check.update(self.root), ["example"], "update drops it")
        self.assertEqual(check.check_repo(self.root), [])

    def test_entry_without_hashes(self):
        self.entries({"example": {"workflow": NAME}})
        self.assertIn("has no recorded hashes", self.errors())
        check.update(self.root)
        self.assertEqual(self.errors(), "")

    def test_file_name_must_be_the_id(self):
        self.block["id"] = "other"
        self.assertIn("id must be example, the file name", self.errors())


class ApiAgainstGraph(Repo):
    def test_api_node_missing_from_graph(self):
        self.api["77"] = {"class_type": "X", "inputs": {}}
        self.assert_manifest_error("api node 77 is not in the UI graph")

    def test_api_node_of_another_type(self):
        self.api["1"]["class_type"] = "OtherLoader"
        self.assert_manifest_error("api node 1 is OtherLoader")

    def test_muted_and_bypassed_nodes(self):
        for mode in (2, 4):
            with self.subTest(mode=mode):
                self.doc = workflow()
                self.doc["nodes"][3]["mode"] = mode
                self.doc["extra"]["blockflow"]["api"]["4"] = {
                    "class_type": "Extra", "inputs": {}}
                self.assert_manifest_error("api node 4 is muted or bypassed")

    def test_api_link_to_a_missing_node(self):
        self.api["3"]["inputs"]["model"] = ["4", 0]
        self.assert_manifest_error("api node 3 links to node 4, which is not in api")


class Subgraphs(Repo):
    """20 is an instance of "outer" (node 21), which holds an instance, 22, of
    "inner" (node 23)."""

    def setUp(self):
        super().setUp()
        self.reset()
        self.save()
        check.update(self.root)

    def reset(self):
        self.doc = workflow()
        self.doc["nodes"].append({"id": 20, "type": "outer", "mode": 0})
        self.outer = {"id": "outer", "revision": 0, "state": {"lastNodeId": 22},
                      "inputNode": {"id": -10, "bounding": [0, 0, 1, 1]},
                      "inputs": [{"id": "a", "name": "a", "pos": [0, 0]}],
                      "nodes": [{"id": 21, "type": "Blur", "mode": 0, "pos": [0, 0]},
                                {"id": 22, "type": "inner", "mode": 0}],
                      "links": [{"id": 1, "origin_id": 21, "target_id": 22}]}
        self.inner = {"id": "inner", "links": [],
                      "nodes": [{"id": 23, "type": "Sharpen", "mode": 0}]}
        self.doc["definitions"] = {"subgraphs": [self.outer, self.inner]}
        self.api = self.doc["extra"]["blockflow"]["api"]
        self.api["20:21"] = {"class_type": "Blur", "inputs": {}}
        self.api["20:22:23"] = {"class_type": "Sharpen", "inputs": {"image": ["20:21", 0]}}

    def test_inner_and_nested_nodes_pass(self):
        self.assertEqual(self.errors(), "")

    def test_bad_inner_nodes(self):
        def add(node_id):
            return lambda: self.api.update({node_id: {"class_type": "Blur", "inputs": {}}})

        cases = {
            "wrong inner id": (add("20:99"), "api node 20:99 is not in the UI graph"),
            "wrong instance": (add("1:21"), "api node 1:21 is not in the UI graph"),
            "the instance itself": (add("20"), "api node 20 is not in the UI graph"),
            "inner id alone": (add("21"), "api node 21 is not in the UI graph"),
            "nested type": (lambda: self.api["20:22:23"].update(class_type="X"),
                            "api node 20:22:23 is X"),
        }
        for label, (edit, expected) in cases.items():
            with self.subTest(label):
                self.reset()
                edit()
                self.assert_manifest_error(expected)

    def test_muted_and_bypassed_at_every_level(self):
        for mode in (2, 4):
            for find in (lambda: self.doc["nodes"][-1], lambda: self.outer["nodes"][1],
                         lambda: self.inner["nodes"][0]):
                with self.subTest(mode=mode):
                    self.reset()
                    find()["mode"] = mode
                    self.assert_manifest_error("api node 20:22:23 is muted or bypassed")

    def test_hash_covers_definitions_but_not_their_layout(self):
        def layout():
            self.outer["nodes"][0]["pos"] = [5, 5]
            self.outer["inputs"][0]["pos"] = [5, 5]
            self.outer["inputNode"]["bounding"] = [5, 5, 5, 5]
            self.outer["state"]["lastNodeId"] = 50
            self.outer["nodes"].append({"id": 50, "type": "Note"})
            self.outer["nodes"].reverse()
            self.doc["definitions"]["subgraphs"].reverse()

        layout()
        self.assertEqual(self.errors(), "")
        for label, edit in {
            "widget": lambda: self.inner["nodes"][0].update(widgets_values=[2]),
            "link": lambda: self.outer["links"].pop(),
            "input": lambda: self.outer["inputs"][0].update(name="b"),
        }.items():
            with self.subTest(label):
                self.reset()
                edit()
                self.assertIn("changed since the API export", self.errors())


class References(Repo):
    def setUp(self):
        super().setUp()
        self.reset()

    def reset(self):
        self.doc = workflow()
        self.doc["nodes"].append({"id": 6, "type": "MiniMaxH3ReferencePack", "mode": 0,
                                  "widgets_values": ["openrouter"]})
        self.block = self.doc["extra"]["blockflow"]
        self.api = self.block["api"]
        self.pack = {"references_json": "", "prompt_provider": "none", "openrouter_api_key": ""}
        self.api["6"] = {"class_type": "MiniMaxH3ReferencePack", "inputs": self.pack}
        self.block["inputs"] += [
            {"name": kind, "kind": kind, "node": "6", "input": "references_json",
             "as": "references", "min": 0, "max": most, "mention": f"<{kind} {{n}}>"}
            for kind, most in (("image", 9), ("video", 3), ("audio", 3))]
        self.block["min_files"] = 15

    def test_shared_references_pass(self):
        self.save()
        check.update(self.root)
        self.assertEqual(self.errors(), "")

    def test_bad_references(self):
        image = lambda **values: lambda: self.block["inputs"][1].update(values)  # noqa: E731
        cases = {
            "too many images": (image(max=10), "inputs[1].max"),
            "several without {n}": (image(mention="<Picture>"), "needs {n}"),
            "another way to connect": (image(**{"as": "list"}), "inputs[1].as"),
            "several without references": (lambda: self.block["inputs"][1].pop("as"),
                                           "inputs[1].max"),
            "another input": (image(input="prompt_provider"), "references must use"),
            "another node": (image(node="3", input="text"), "references must use"),
            "too many min_files": (lambda: self.block.update(min_files=16), "min_files"),
            "control sets the list": (
                lambda: self.block["controls"][0].update(node="6", input="references_json"),
                "same node input twice"),
        }
        for label, (edit, expected) in cases.items():
            with self.subTest(label):
                self.reset()
                edit()
                self.assert_manifest_error(expected)

    def test_openrouter_is_refused_and_a_key_never_printed(self):
        for values, expected in (
            ({"prompt_provider": "openrouter"}, "prompt_provider must be"),
            ({"prompt_provider": ["1", 0]}, "prompt_provider must be"),
            ({"openrouter_api_key": "SECRET"}, "openrouter_api_key must be empty"),
            ({"openrouter_api_key": ["1", 0]}, "openrouter_api_key must be empty"),
        ):
            with self.subTest(values=values):
                self.reset()
                self.pack.update(values)
                self.assert_manifest_error(expected)
                self.assertNotIn("SECRET", self.errors())
        for key in ("prompt_provider", "openrouter_api_key"):
            with self.subTest(missing=key):
                self.reset()
                del self.pack[key]
                self.assert_manifest_error(f"{key} must be")


class Hook(unittest.TestCase):
    """The step of src/hooks/pre_launch.sh that copies the labels to ComfyUI.

    Only that step runs: the lines before it make folders under /workspace or
    /ComfyUI, which a test must never do.
    """

    MARK = "# BlockFlow Studio reads its workflow labels"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        hook = (check.REPO / "src/hooks/pre_launch.sh").read_text()
        self.assertIn(self.MARK, hook)
        self.step = self.tmp / "step.sh"
        self.step.write_text(hook[hook.index(self.MARK):])
        self.template = self.tmp / "template"
        (self.template / ".blockflow").mkdir(parents=True)
        (self.template / ".blockflow/a.json").write_text('{"a": 1}')
        self.persist = self.tmp / "persist"
        self.labels = self.persist / "user/default/blockflow"
        (self.labels / "minimax").mkdir(parents=True)
        (self.labels / "minimax/old.json").write_text("old")
        (self.labels / "other").mkdir()
        (self.labels / "other/keep.json").write_text("keep")
        (self.labels / "loose.json").write_text("loose")

    def run_step(self, **env):
        # Sourced, as start.sh does, and from a folder that is not the repo.
        return subprocess.run(["bash", "-c", 'source "$1"', "_", str(self.step)],
                              env={"PATH": os.environ["PATH"], **env}, cwd=self.tmp,
                              capture_output=True, text=True)

    def files(self) -> dict:
        return {p.relative_to(self.tmp).as_posix(): p.read_text()
                for p in sorted(self.tmp.rglob("*")) if p.is_file()}

    def run_normally(self):
        return self.run_step(TEMPLATE_DIR=str(self.template), PERSIST_ROOT=str(self.persist))

    def test_replaces_only_its_own_folder(self):
        for _ in range(2):  # every boot, so it must be safe to repeat
            result = self.run_normally()
            self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))
            files = self.files()
            self.assertEqual(files["persist/user/default/blockflow/minimax/a.json"], '{"a": 1}')
            self.assertNotIn("persist/user/default/blockflow/minimax/old.json", files)
            self.assertEqual(files["persist/user/default/blockflow/other/keep.json"], "keep")
            self.assertEqual(files["persist/user/default/blockflow/loose.json"], "loose")

    def test_a_label_that_was_removed_goes_away(self):
        self.run_normally()
        (self.template / ".blockflow/a.json").rename(self.template / ".blockflow/b.json")
        self.run_normally()
        minimax = sorted(p.name for p in (self.labels / "minimax").iterdir())
        self.assertEqual(minimax, ["b.json"])

    def test_nothing_changes_without_label_files(self):
        (self.template / ".blockflow/a.json").unlink()
        before = self.files()
        self.run_normally()
        self.assertEqual(self.files(), before)

    def test_nothing_changes_when_a_variable_is_empty(self):
        before = self.files()
        for env in ({"TEMPLATE_DIR": str(self.template), "PERSIST_ROOT": ""},
                    {"TEMPLATE_DIR": "", "PERSIST_ROOT": str(self.persist)},
                    {"TEMPLATE_DIR": str(self.template)}, {}):
            with self.subTest(env=env):
                result = self.run_step(**env)
                self.assertEqual((result.returncode, result.stderr), (0, ""))
                self.assertEqual(self.files(), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)

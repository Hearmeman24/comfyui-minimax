#!/usr/bin/env python3
"""Self-check: a provisioned pod must be internally consistent, per profile.

Drives the shared runtime's provisioner (comfyui-runtime/src/provisioner.py,
pinned by pins.json) against this repo's REAL template.json,
models_registry.json and workflows/ across every supported `minimax_quant`
value, case/whitespace normalization, and invalid-value fallback. For each, the
workflows copied to the user's ComfyUI must declare exactly the model files the
download manifest pulled: in the loader widgets AND in each node's
`properties.models`, which is what the ComfyUI frontend's "Missing Models"
dialog reads. A mismatch there tells the customer a file is missing and
offers to download it to their own PC. It also checks the source workflow
links and the tuned loader/scheduler defaults before the provisioner rewrites
copies for another quant profile.

This is also the ONLY gate on template.json's `extra_models` key (the bundled
Turbo LoRAs and latent upscaler): the runtime validator ignores the key and
the provisioner only prints an error line at boot, so a typo there is
invisible everywhere else.

Run: python3 tools/test_provisioner.py
Stdlib only, no pytest. Needs template.json + pins.json in the repo root.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_models import runtime_dir  # noqa: E402

TEXT_ENCODER = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
BF16_MODELS = {
    "fl2va": "minimax_h3_fl2va_bf16.safetensors",
    "ref2va": "minimax_h3_ref2va_bf16.safetensors",
}

# Drafts use the Pika 8-step build for their transformer. The latest LightX2V
# 8-step builds are bundled as manual dropdown alternatives. All four stay
# explicit in template.json's extra_models contract.
PIKA_FL2VA = "pika_h3_flex_turbo_8step_hd_fl2va.safetensors"
PIKA_REF2VA = "pika_h3_flex_turbo_8step_hd_ref2va.safetensors"
TURBO_LORA_URLS = {
    name: f"https://huggingface.co/{repo}/resolve/main/{name}"
    for repo, name in (
        ("Pika-Labs/Pika-H3-Flex-Turbo-LoRA", PIKA_FL2VA),
        ("Pika-Labs/Pika-H3-Flex-Turbo-LoRA", PIKA_REF2VA),
        ("lightx2v/Minimax-h3-Turbo",
         "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors"),
        ("lightx2v/Minimax-h3-Turbo",
         "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors"),
    )
}
BUNDLED_LORAS = list(TURBO_LORA_URLS)
TURBO_LORAS = BUNDLED_LORAS
LMS_LORA = "minimax_h3_lms_v1.0_r64.safetensors"
IC_LORA = "minimax_h3_open_regenerate_2k_ic_comfy_bf16.safetensors"
IC_SIGMAS = "0.834942, 0.696852, 0.468753, 0.0"
REMOVED_TURBO_LORAS = {
    "minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16.safetensors",
    "minimax_h3_fl2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
    "minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors",
    "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
    "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
    "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
    "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
    "minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
}
LATENT_UPSCALER = "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors"
LATENT_UPSCALER_URL = (
    "https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/"
    "main/minimax_h3_latent_upscaler_3d_conv_v1/"
    "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors"
)
LATENT_UPSCALER_NODE = (
    "https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler.git|"
    "d7c01b9011f2e8439493f6c02c29995a27df276f"
)
REMOVED_HYPERFLOW = {
    "minimax_h3_hyperflow_8step_v1.0_comfyui_bf16.safetensors",
    "minimax_h3_hyperflow_8step_v1.0_comfyui_pruned_bf16.safetensors",
    "custom_node_hyperflow_8step_v1.0_comfyui.safetensors",
}
HYPERFLOW_NODE = (
    "https://github.com/jalberty2018/ComfyUI-Hyperflow.git|"
    "90fac72fe147007c6fdfdeb10d5b9068f8eaf919"
)
SOL_VAE = "minimax_h3_sol_vae_int8_convrot.safetensors"
SOL_VAE_URL = (
    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/"
    + SOL_VAE
)
EXTRA_MODELS = BUNDLED_LORAS + [LATENT_UPSCALER, SOL_VAE]
FL2VA_INT8 = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
REF2VA_INT8 = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
RES4LYF_NODE = (
    "https://github.com/ClownsharkBatwing/RES4LYF.git|"
    "56e44755d866c87ff9cb4b6608c8e42155db6ecc"
)
NVIDIA_VFX_NODE = (
    "https://github.com/Comfy-Org/ComfyUI_Nvidia_VFX_Nodes.git|"
    "38d790ded00650681fa3645362efe28c8560cf40"
)
SOURCE_WORKFLOW_DEFAULTS = {
    "MiniMax - I2V - Auto Prompt.json":
        (FL2VA_INT8, PIKA_FL2VA, 1, True),
    "MiniMax - I2V - Custom Prompt.json":
        (FL2VA_INT8, PIKA_FL2VA, 1, True),
    "MiniMax - R2V - Auto Prompt.json":
        (REF2VA_INT8, PIKA_REF2VA, 1, False),
    "MiniMax - T2V - Auto Prompt.json":
        (FL2VA_INT8, PIKA_FL2VA, 1, False),
    "MiniMax - T2V - Custom Prompt.json":
        (FL2VA_INT8, PIKA_FL2VA, 1, False),
}
UPSCALING_WORKFLOWS = {
    "MiniMax - I2V - Auto Prompt - Upscaling.json",
    "MiniMax - I2V - Custom Prompt - Upscaling.json",
    "MiniMax - R2V - Auto Prompt - Upscaling.json",
    "MiniMax - T2V - Auto Prompt - Upscaling.json",
    "MiniMax - T2V - Custom Prompt - Upscaling.json",
}
REFMOD_NODE = "https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod.git|22ca77e247375dd47fc7340286b5f391887d3410"
REFMOD_WORKFLOWS = {"MiniMax - RefMod.json"} | {f"RefMod Studio/RefMod - {kind}.json" for kind in ("Images", "Video", "Audio")}

CHARACTER_LORA_PLACEHOLDER = "Your_Character_LoRA_Here.safetensors"

# label, minimax_quant, expected profile, expected warning fragment. The false
# profile selects full bf16; invalid values keep booting on int8 with a warning.
CASES = [
    ("unset", None, "int8", None),
    ("int8", "int8", "int8", None),
    ("fp8", "fp8", "fp8", None),
    ("FP8", "FP8", "fp8", None),
    ("nvfp4", "nvfp4", "nvfp4", None),
    ("false", "false", "false", None),
    ("bf16", "bf16", "bf16", None),
    ("BF16", "BF16", "bf16", None),
    ("FALSE", "FALSE", "false", None),
    ("false-whitespace", " false ", "false", None),
    ("invalid-quant", "not-a-quant", "int8",
     "warning: unknown minimax_quant"),
]


def load_json(path: Path, hint: str) -> dict:
    try:
        return json.loads(path.read_text())
    except OSError as e:
        raise SystemExit(f"FATAL: cannot read {path.name} ({hint}): {e}")
    except ValueError as e:
        raise SystemExit(f"FATAL: {path.name} is not valid JSON: {e}")


def declared(workflow_dir: Path, quantized: set, registry: dict) -> set:
    """Every managed (quant-swappable) basename the copied workflows claim
    to load, from widgets and properties.models, top level and subgraphs."""
    names = set()
    for wf in workflow_dir.rglob("*.json"):
        doc = json.loads(wf.read_text())
        groups = [doc.get("nodes", [])] + [
            sg.get("nodes", [])
            for sg in doc.get("definitions", {}).get("subgraphs", [])
        ]
        for group in groups:
            for n in group:
                for v in n.get("widgets_values") or []:
                    if isinstance(v, str) and v in quantized:
                        names.add(v)
                for m in (n.get("properties") or {}).get("models") or []:
                    if m.get("name") in quantized:
                        names.add(m["name"])
                        assert m.get("url") == registry[m["name"]]["url"], (
                            f"{wf.name}: {m['name']} declares url "
                            f"{m.get('url')}, registry says "
                            f"{registry[m['name']]['url']}"
                        )
    return names


def normalized_links(raw_links: list) -> list:
    """Normalize root array links and subgraph object links."""
    result = []
    for link in raw_links or []:
        if isinstance(link, list):
            assert len(link) >= 5, f"malformed root link: {link}"
            result.append({
                "id": link[0], "origin_id": link[1],
                "origin_slot": link[2], "target_id": link[3],
                "target_slot": link[4],
            })
        else:
            result.append(link)
    return result


def assert_graph_integrity(graph: dict, label: str, root: bool = False) -> None:
    """Every serialized link must resolve through both endpoint slots."""
    nodes = graph.get("nodes") or []
    node_ids = [node["id"] for node in nodes]
    assert len(node_ids) == len(set(node_ids)), f"{label}: duplicate node id"
    by_id = {node["id"]: node for node in nodes}
    pseudo_ids = {
        node["id"] for node in (graph.get("inputNode"),
                                graph.get("outputNode"))
        if isinstance(node, dict)
    }

    links = normalized_links(graph.get("links") or [])
    link_ids = [link["id"] for link in links]
    assert len(link_ids) == len(set(link_ids)), f"{label}: duplicate link id"
    by_link_id = {link["id"]: link for link in links}

    for link in links:
        link_id = link["id"]
        origin_id = link["origin_id"]
        target_id = link["target_id"]
        assert origin_id in by_id or origin_id in pseudo_ids, (
            f"{label}: link {link_id} has missing origin {origin_id}"
        )
        assert target_id in by_id or target_id in pseudo_ids, (
            f"{label}: link {link_id} has missing target {target_id}"
        )
        if origin_id in by_id:
            outputs = by_id[origin_id].get("outputs") or []
            slot = link["origin_slot"]
            assert isinstance(slot, int) and slot < len(outputs), (
                f"{label}: link {link_id} has invalid origin slot {slot}"
            )
            assert link_id in (outputs[slot].get("links") or []), (
                f"{label}: origin {origin_id}:{slot} omits link {link_id}"
            )
        if target_id in by_id:
            inputs = by_id[target_id].get("inputs") or []
            slot = link["target_slot"]
            assert isinstance(slot, int) and slot < len(inputs), (
                f"{label}: link {link_id} has invalid target slot {slot}"
            )
            assert inputs[slot].get("link") == link_id, (
                f"{label}: target {target_id}:{slot} omits link {link_id}"
            )

    for node in nodes:
        for output in node.get("outputs") or []:
            for link_id in output.get("links") or []:
                assert link_id in by_link_id, (
                    f"{label}: node {node['id']} output references missing "
                    f"link {link_id}"
                )
        for input_slot in node.get("inputs") or []:
            link_id = input_slot.get("link")
            assert link_id is None or link_id in by_link_id, (
                f"{label}: node {node['id']} input references missing "
                f"link {link_id}"
            )

    if root and node_ids:
        assert graph["last_node_id"] >= max(node_ids), (
            f"{label}: last_node_id is below a live node id"
        )
    if root and link_ids:
        assert graph["last_link_id"] >= max(link_ids), (
            f"{label}: last_link_id is below a live link id"
        )


def assert_nodes_inside_groups(graph: dict, label: str) -> None:
    """No open node may cross a group's edge. Uses saved sizes, so a node must
    be saved at least as large as ComfyUI draws it."""
    title = 30
    for node in graph.get("nodes") or []:
        if (node.get("flags") or {}).get("collapsed"):
            continue
        size = node["size"]
        width, height = (size if isinstance(size, list)
                         else (size["0"], size["1"]))
        left, top = node["pos"][0], node["pos"][1] - title
        right, bottom = left + width, node["pos"][1] + height
        for group in graph.get("groups") or []:
            x, y, w, h = group["bounding"]
            apart = (right <= x or left >= x + w
                     or bottom <= y or top >= y + h)
            inside = (left >= x and right <= x + w
                      and top >= y and bottom <= y + h)
            assert apart or inside, (
                f"{label}: {node.get('title') or node['type']} crosses the "
                f"edge of {group['title']}"
            )


def assert_source_workflows(registry: dict) -> None:
    workflow_root = REPO / "workflows" / "MiniMax H3"
    workflow_files = sorted(workflow_root.rglob("*.json"))
    expected_workflows = set(SOURCE_WORKFLOW_DEFAULTS) | {
        f"Upscaling/{name}" for name in UPSCALING_WORKFLOWS
    } | REFMOD_WORKFLOWS
    found_workflows = {
        workflow_file.relative_to(workflow_root).as_posix()
        for workflow_file in workflow_files
    }
    assert found_workflows == expected_workflows, (
        "unexpected MiniMax workflow set: "
        f"missing={sorted(expected_workflows - found_workflows)}, "
        f"extra={sorted(found_workflows - expected_workflows)}"
    )

    for workflow_file in workflow_files:
        doc = load_json(workflow_file, "workflow")
        label = workflow_file.relative_to(workflow_root).as_posix()
        assert_graph_integrity(doc, label, root=True)
        for subgraph in doc.get("definitions", {}).get("subgraphs", []):
            assert_graph_integrity(
                subgraph,
                f"{label}/{subgraph.get('name', subgraph['id'])}",
            )

    for name in sorted(UPSCALING_WORKFLOWS):
        doc = load_json(workflow_root / "Upscaling" / name,
                        "upscaling workflow")
        names = [sg["name"] for sg in doc["definitions"]["subgraphs"]]
        assert names.count("IC Upscale") == names.count("RTX Finish") == 1, (
            f"{name}: expected the IC Upscale and RTX Finish subgraphs: {names}"
        )
        inner = {
            sg["name"]: {node["type"]: node for node in sg["nodes"]
                         if node["type"] != "LoraLoaderModelOnly"}
            for sg in doc["definitions"]["subgraphs"]
        }
        ic_nodes = next(sg["nodes"] for sg in doc["definitions"]["subgraphs"]
                        if sg["name"] == "IC Upscale")
        ic_loras = [node["widgets_values"] for node in ic_nodes
                    if node["type"] == "LoraLoaderModelOnly"]
        assert [lora for lora, _ in ic_loras][1:] == [LMS_LORA, IC_LORA] and (
            ic_loras[0][0] == PIKA_REF2VA
        ) and all(strength == 1 for _, strength in ic_loras), (
            f"{name}: IC LoRA chain drifted: {ic_loras}"
        )
        ic = inner["IC Upscale"]
        assert ic["ManualSigmas"]["widgets_values"] == [IC_SIGMAS], name
        assert ic["KSamplerSelect"]["widgets_values"] == ["euler"], name
        assert ic["MiniMaxH3SigmaShift"]["widgets_values"] == [12, 3], name
        # IC starts from the draft, enlarged by RTX and encoded by the VAE.
        # There is no latent upscaler anywhere in the workflow.
        assert ic["RTXVideoSuperResolution"]["widgets_values"][0] == (
            "target dimensions") and "VAEEncode" in ic, name
        assert "LatentUpscale" not in json.dumps(doc) and (
            LATENT_UPSCALER not in json.dumps(doc)
        ), f"{name}: IC and RTX replace the latent upscaler"
        rtx = inner["RTX Finish"]
        assert rtx["RTXVideoSuperResolution"]["widgets_values"] == [
            "scale by multiplier", 1.5, "ULTRA", 1, "8-bit RGB"], name
        assert rtx["RTXVideoFrameGeneration"]["widgets_values"] == [
            "frame rate multiplier", 2, "HIGH", True, False, "8-bit RGB"], name
        final = next(node for node in doc["nodes"]
                     if node.get("title") == "UpscaledVideo")
        assert final["widgets_values"]["frame_rate"] == 48, name

        # Users never open a subgraph: their LoRA loaders stay on the page.
        power_lora_nodes = [
            node for node in doc["nodes"]
            if node.get("type") == "Power Lora Loader (rgthree)"
        ]
        # T2V and I2V refine on a separate Ref2VA model with its own loader.
        expected_loaders = 1 if "R2V" in name else 2
        assert len(power_lora_nodes) == expected_loaders, (
            f"{name}: expected {expected_loaders} character LoRA placeholders"
        )
        expected_lora_widget = {
            "on": False,
            "lora": CHARACTER_LORA_PLACEHOLDER,
            "strength": 1,
            "strengthTwo": None,
        }
        for power_lora in power_lora_nodes:
            assert power_lora["widgets_values"][2] == expected_lora_widget, (
                f"{name}: character LoRA widget is not the safe placeholder"
            )
            assert power_lora["widgets_values_named"]["lora_1"] == (
                expected_lora_widget
            ), f"{name}: named character LoRA widget is not the safe placeholder"

    video_workflows = {name: PIKA_REF2VA if "R2V" in name else PIKA_FL2VA
                       for name in SOURCE_WORKFLOW_DEFAULTS}
    video_workflows |= {
        f"Upscaling/{name}": PIKA_REF2VA if "R2V" in name else PIKA_FL2VA
        for name in UPSCALING_WORKFLOWS
    }
    for name, pika in video_workflows.items():
        doc = load_json(workflow_root / name, "draft settings")
        nodes = {}
        for node in doc["nodes"]:
            nodes.setdefault(node["type"], []).append(node)
        assert "ExtendIntermediateSigmas" not in nodes, name
        for graph in [doc] + doc.get("definitions", {}).get("subgraphs", []):
            assert_nodes_inside_groups(graph, name)
        assert not any(
            node["type"] == "Power Lora Loader (rgthree)"
            for sg in doc.get("definitions", {}).get("subgraphs", [])
            for node in sg["nodes"]
        ), f"{name}: user LoRA loaders must stay on the front page"
        assert all(not node["widgets_values"]["videopreview"]["params"]
                   for node in nodes["VHS_VideoCombine"]), (
            f"{name}: stale video preview remains"
        )
        for node_type, values in (
            ("LoraLoaderModelOnly", [pika, 1]),
            ("KSamplerSelect", ["euler"]),
            ("BasicScheduler", ["simple", 8, 1]),
            ("MiniMaxH3SigmaShift", [12, 3]),
        ):
            assert [node["widgets_values"] for node in nodes[node_type]] == [
                values], f"{name}: {node_type} drifted from {values}"

    for name, defaults in SOURCE_WORKFLOW_DEFAULTS.items():
        diffusion, lora, strength, has_input_image = defaults
        doc = load_json(workflow_root / name, "workflow defaults")
        loaders = [node for node in doc["nodes"]
                   if node.get("type") == "UNETLoader"]
        assert len(loaders) == 1, f"{name}: expected one UNETLoader"
        loader = loaders[0]
        assert loader.get("widgets_values") == [diffusion, "default"], (
            f"{name}: wrong default diffusion model: "
            f"{loader.get('widgets_values')}"
        )
        assert (loader.get("widgets_values_named") or {}).get(
            "unet_name") == diffusion, f"{name}: named UNET value drifted"
        assert (loader.get("properties") or {}).get("models") == [{
            "name": diffusion,
            "url": registry[diffusion]["url"],
            "directory": registry[diffusion]["subdir"],
        }], f"{name}: UNET properties.models does not match the registry"

        lora_nodes = [node for node in doc["nodes"]
                      if node.get("type") == "LoraLoaderModelOnly"]
        assert len(lora_nodes) == 1, f"{name}: expected one Turbo LoRA loader"
        lora_node = lora_nodes[0]
        assert lora_node.get("widgets_values") == [lora, strength], (
            f"{name}: Turbo LoRA does not match its 8-step schedule"
        )
        assert lora_node.get("widgets_values_named") == {
            "lora_name": lora, "strength_model": strength,
        }, f"{name}: named Turbo LoRA values drifted"

        schedulers = [node for node in doc["nodes"]
                      if node.get("type") == "BasicScheduler"]
        assert len(schedulers) == 1, f"{name}: expected one BasicScheduler"
        assert schedulers[0].get("widgets_values") == ["simple", 8, 1], (
            f"{name}: expected the tuned 8-step simple schedule"
        )
        assert not any(node.get("type") == "BetaSamplingScheduler"
                       for node in doc["nodes"]), (
            f"{name}: obsolete BetaSamplingScheduler remains"
        )

        if has_input_image:
            image_nodes = [node for node in doc["nodes"]
                           if node.get("type") == "LoadImage"]
            assert len(image_nodes) == 1, f"{name}: expected one LoadImage"
            assert image_nodes[0].get("widgets_values") == [
                "your_input_image.png", "image"
            ], f"{name}: stale local image default remains"

    print("✅ all fifteen workflow graphs have internally consistent links")
    print("✅ ten video workflows draft with Pika, Euler/Simple, 8 steps, shift 12/3")
    print("✅ five upscaling workflows use the IC Upscale and RTX Finish chain")


def main() -> int:
    template = load_json(REPO / "template.json",
                         "written by the migration's slice A; this test only "
                         "goes green once the slices are integrated")
    registry = load_json(REPO / "src" / "models_registry.json", "registry")

    assert_source_workflows(registry)

    groups = template.get("swap_groups") or []
    # Two groups share minimax_quant: video (download_minimax_h3) and
    # MiniMax H3 Image (download_minimax_image, tools/test_minimax_image_provisioner.py).
    # Each is scoped to its own flag so enabling one never pulls the other's DiT.
    assert sorted(tuple(g.get("flags", [])) for g in groups) == [
        ("download_minimax_h3",), ("download_minimax_image",)
    ], [g.get("flags") for g in groups]
    group = next(g for g in groups if g["flags"] == ["download_minimax_h3"])
    assert group["env"] == "minimax_quant", group["env"]
    assert group["default"] == "int8", group["default"]
    profiles = group["profiles"]
    assert set(profiles) == {"int8", "fp8", "nvfp4", "false", "bf16"}, profiles
    quantized = {
        p[role] for p in profiles.values()
        for role in ("fl2va", "ref2va", "text_encoder")
    }
    diffusion_models = {
        profile[role]
        for profile in profiles.values()
        for role in ("fl2va", "ref2va")
    }

    assert {role: profiles["false"][role] for role in BF16_MODELS} == (
        BF16_MODELS
    ), profiles["false"]
    for role, basename in BF16_MODELS.items():
        assert registry[basename]["subdir"] == "diffusion_models", (
            f"{role}: {basename} must install under diffusion_models"
        )
        assert registry[basename]["url"] == (
            "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/"
            f"diffusion_models/{basename}"
        ), f"{role}: unexpected bf16 URL {registry[basename]['url']}"
    print("✅ bf16 profile points at the two requested Comfy-Org models")

    # The DiT quant varies by card. The text encoder does not: every profile
    # ships Comfy-Org's stock int8 build, so no quant can pull a second
    # encoder onto the volume.
    for quant, profile in sorted(profiles.items()):
        assert profile["text_encoder"] == TEXT_ENCODER, (
            f"{quant}: text_encoder is {profile['text_encoder']}, "
            f"expected {TEXT_ENCODER}"
        )
    strays = [b for b in registry
              if b.startswith("qwen3vl") and b != TEXT_ENCODER]
    assert not strays, f"registry carries unused text encoders: {sorted(strays)}"
    print(f"✅ every model profile loads {TEXT_ENCODER}")

    for quant, profile in profiles.items():
        assert "hyperflow" not in profile, (
            f"{quant}: HyperFlow LoRA must not be queued"
        )
    leftover_hyperflow = REMOVED_HYPERFLOW & set(registry)
    assert not leftover_hyperflow, (
        f"HyperFlow files remain registered: {sorted(leftover_hyperflow)}"
    )
    assert all(
        "hyperflow_node" not in profile for profile in profiles.values()
    ), "HyperFlow node weight must not be queued"
    assert all(
        basename not in workflow.read_text()
        for workflow in (REPO / "workflows").rglob("*.json")
        for basename in REMOVED_HYPERFLOW
    ), "retired HyperFlow files must not appear in shipped workflows"

    for b in TURBO_LORAS:
        assert b in registry, f"turbo LoRA missing from registry: {b}"
        assert registry[b]["subdir"] == "loras", (
            f"{b}: subdir is {registry[b]['subdir']}, expected loras"
        )
    for b, url in TURBO_LORA_URLS.items():
        assert registry[b]["url"] == url, (
            f"{b}: unexpected turbo LoRA URL {registry[b]['url']}"
        )
    assert {b for b in registry if "turbo" in b} == set(TURBO_LORA_URLS), (
        "registry must carry only the Pika and latest LightX2V turbo LoRAs"
    )
    flag = template["flags"]["download_minimax_h3"]
    removed_from_registry = REMOVED_TURBO_LORAS & set(registry)
    assert not removed_from_registry, (
        f"retired Turbo LoRAs remain registered: {sorted(removed_from_registry)}"
    )
    removed_from_extras = REMOVED_TURBO_LORAS & set(
        flag.get("extra_models", [])
    )
    assert not removed_from_extras, (
        f"retired Turbo LoRAs remain bundled: {sorted(removed_from_extras)}"
    )
    assert registry[SOL_VAE] == {
        "url": SOL_VAE_URL,
        "subdir": "vae",
        "min_size_mb": 1800,
    }, f"unexpected Sol VAE registry entry: {registry.get(SOL_VAE)}"
    assert all(
        SOL_VAE not in workflow.read_text()
        for workflow in (REPO / "workflows").rglob("*.json")
    ), "bundled workflows must keep the stock video VAE selected"
    assert LATENT_UPSCALER in registry, "latent upscaler missing from registry"
    assert registry[LATENT_UPSCALER] == {
        "url": LATENT_UPSCALER_URL,
        "subdir": "latent_upscale_models",
        "min_size_mb": 650,
    }, f"unexpected latent upscaler registry entry: {registry[LATENT_UPSCALER]}"
    assert sorted(flag.get("extra_models", [])) == sorted(EXTRA_MODELS), (
        f"extra_models must list exactly the {len(EXTRA_MODELS)} bundled "
        f"models, got {flag.get('extra_models')}"
    )
    print(f"✅ {len(TURBO_LORAS)} turbo LoRAs registered, "
          f"{len(BUNDLED_LORAS)} bundled via extra_models")

    custom_nodes = template["custom_nodes"]
    assert custom_nodes["target"] == "image", custom_nodes
    assert custom_nodes.get("repos") == [
        LATENT_UPSCALER_NODE, REFMOD_NODE,
        RES4LYF_NODE, NVIDIA_VFX_NODE,
    ], (
        f"template custom-node list must preserve exact pins, got {custom_nodes}"
    )
    assert "profile_repos" not in custom_nodes, (
        "HyperFlow profile node pack must be removed")
    assert HYPERFLOW_NODE not in custom_nodes.get("repos", []), (
        "HyperFlow node must not install on every boot")
    assert "hyperflow" not in template.get("extra_model_paths", []), (
        "HyperFlow model folder must not be registered")
    print("✅ latent upscaler model destination and custom-node pin are exact")

    assert "refmods" in template.get("extra_model_paths", []), "RefMods must persist on the volume"

    # Run the real hook against an isolated filesystem. Only absolute path
    # probes and mkdir are redirected; branch selection remains in the hook.
    hook_driver = r"""
        test() {
            if [[ "$1" == "-d" && "$2" == "/workspace" ]]; then
                builtin test -d "$TEST_FS/workspace"
            else
                builtin test "$@"
            fi
        }
        mkdir() {
            local args=() arg
            for arg in "$@"; do
                if [[ "$arg" == /* ]]; then
                    args+=("$TEST_FS$arg")
                else
                    args+=("$arg")
                fi
            done
            command mkdir "${args[@]}"
        }
        source "$1"
    """
    for workspace_exists in (False, True):
        with tempfile.TemporaryDirectory() as hook_tmp:
            fs = Path(hook_tmp) / "test filesystem"
            fs.mkdir()
            if workspace_exists:
                (fs / "workspace").mkdir()
            root = fs / ("workspace/ComfyUI" if workspace_exists else "ComfyUI")
            env = dict(os.environ, TEST_FS=str(fs))
            env.pop("PERSIST_ROOT", None)
            for iteration in range(2):
                subprocess.run(["bash", "-c", hook_driver, "hook",
                                str(REPO / "src/hooks/pre_launch.sh")],
                               env=env, check=True)
                assert (root / "input/refmod_images").is_dir()
                assert (root / "input/refmod_video").is_dir()
                marker = root / "input/refmod_images/keep.txt"
                if iteration:
                    assert marker.read_text() == "user reference"
                marker.write_text("user reference")
            other = fs / ("ComfyUI" if workspace_exists else "workspace")
            assert not other.exists(), "hook wrote into the wrong root"
    print("✅ RefMod input folders exist with/without workspace and survive repeated boots")

    provisioner = runtime_dir() / "src" / "provisioner.py"
    assert provisioner.is_file(), f"no provisioner at {provisioner}"
    from test_viggle_provisioner import check as check_viggle
    check_viggle(provisioner)

    manifests: dict = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for label, raw_quant, key, warning in CASES:
            slug = re.sub(r"[^A-Za-z0-9]", "_", label)
            dst = tmp / f"wf-{slug}"
            manifest = tmp / f"manifest-{slug}.tsv"
            env = dict(os.environ)
            env["download_minimax_h3"] = "true"
            env.pop("minimax_quant", None)
            if raw_quant is not None:
                env["minimax_quant"] = raw_quant
            proc = subprocess.run(
                [sys.executable, str(provisioner),
                 "--template", str(REPO / "template.json"),
                 "--registry", str(REPO / "src" / "models_registry.json"),
                 "--workflows-src", str(REPO / "workflows"),
                 "--workflows-dst", str(dst),
                 "--models-root", str(tmp / f"models-{slug}"),
                 "--manifest", str(manifest)],
                env=env, capture_output=True, text=True,
            )
            assert proc.returncode == 0, (
                f"{label}: provisioner exited {proc.returncode}\n"
                f"{proc.stdout}\n{proc.stderr}"
            )
            lines = [l for l in manifest.read_text().splitlines() if l]
            deployed_upscalers = {
                path.name
                for path in (dst / "MiniMax H3" / "Upscaling").glob("*.json")
            }
            assert deployed_upscalers == UPSCALING_WORKFLOWS, (
                f"{label}: deployed upscaling workflows are "
                f"{sorted(deployed_upscalers)}, expected "
                f"{sorted(UPSCALING_WORKFLOWS)}"
            )
            for relative in REFMOD_WORKFLOWS:
                assert (dst / "MiniMax H3" / relative).is_file(), f"{label}: missing {relative}"
            downloaded = {l.split("\t")[1].rsplit("/", 1)[1] for l in lines}
            destinations = {
                Path(line.split("\t")[1]).name:
                    Path(line.split("\t")[1])
                for line in lines
            }
            manifests[label] = {l.split("\t", 1)[0] for l in lines}

            wanted = {
                profiles[key][role]
                for role in ("fl2va", "ref2va", "text_encoder")
            }
            got = declared(dst, quantized, registry)
            assert got == wanted, (
                f"{label}: workflows declare {sorted(got)}, "
                f"selected profile {key!r} is {sorted(wanted)}"
            )
            assert wanted <= downloaded, (
                f"{label}: profile files missing from manifest: "
                f"{sorted(wanted - downloaded)}"
            )
            selected_diffusion = downloaded & diffusion_models
            wanted_diffusion = {
                profiles[key]["fl2va"], profiles[key]["ref2va"]
            }
            assert selected_diffusion == wanted_diffusion, (
                f"{label}: queued diffusion files {sorted(selected_diffusion)}, "
                f"expected only {sorted(wanted_diffusion)}"
            )
            assert set(TURBO_LORAS) <= downloaded, (
                f"{label}: turbo LoRAs missing from manifest: "
                f"{sorted(set(TURBO_LORAS) - downloaded)}"
            )
            assert not (downloaded & REMOVED_HYPERFLOW), (
                f"{label}: retired HyperFlow file was queued"
            )
            assert destinations.get(SOL_VAE) == (
                tmp / f"models-{slug}" / "vae" / SOL_VAE
            ), f"{label}: Sol VAE destination must be models/vae"
            assert [SOL_VAE_URL, str(destinations[SOL_VAE]), "1800"] in [
                line.split("\t") for line in lines
            ], f"{label}: Sol VAE manifest URL or size floor drifted"
            expected_upscaler_path = (
                tmp / f"models-{slug}" / "latent_upscale_models" /
                LATENT_UPSCALER
            )
            assert destinations.get(LATENT_UPSCALER) == expected_upscaler_path, (
                f"{label}: latent upscaler destination is "
                f"{destinations.get(LATENT_UPSCALER)}, expected "
                f"{expected_upscaler_path}"
            )
            assert [LATENT_UPSCALER_URL, str(expected_upscaler_path)] in [
                line.split("\t")[:2] for line in lines
            ], (
                f"{label}: upscaler manifest must use the versioned upstream URL"
            )
            for workflow in (dst / "MiniMax H3" / "Upscaling").glob("*.json"):
                content = workflow.read_text()
                assert "latent_upscaler" not in content, (
                    f"{workflow.name}: latent upscaler survived provisioning"
                )
            if warning:
                assert warning in proc.stdout, (
                    f"{label}: expected warning {warning!r}, got:\n{proc.stdout}"
                )
            print(f"✅ {label} -> {key}: workflows and manifest agree on "
                  f"{len(wanted)} files, all {len(TURBO_LORAS)} turbo LoRAs "
                  f"and the latent upscaler queued")

    # Fallback and aliases must be byte-identical in URL terms, not merely
    # "some default-ish" sets.
    assert (manifests["invalid-quant"] == manifests["int8"] ==
            manifests["unset"]), (
        "unset / int8 / invalid quant must queue the same URLs"
    )
    assert manifests["fp8"] == manifests["FP8"], (
        "quant matching must ignore case"
    )
    assert (manifests["false"] == manifests["FALSE"] ==
            manifests["false-whitespace"]), (
        "false must select bf16 regardless of case or surrounding whitespace"
    )
    assert manifests["bf16"] == manifests["BF16"] == manifests["false"], (
        "bf16 and false must queue identical model URLs")
    subprocess.run([sys.executable, str(REPO / "tools" / "test_ph3_provisioner.py")], check=True)
    subprocess.run([sys.executable, str(REPO / "tools" / "test_minimax_image_provisioner.py")], check=True)
    subprocess.run([sys.executable, str(REPO / "tools" / "test_auto_prompt.py")], check=True)
    subprocess.run([sys.executable, str(REPO / "tools" / "test_check_blockflow.py")], check=True)
    subprocess.run([sys.executable, str(REPO / "tools" / "check_blockflow.py")], check=True)
    print("✅ all minimax_quant profiles consistent; fallbacks are safe")
    return 0


if __name__ == "__main__":
    sys.exit(main())

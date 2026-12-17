## What is in this template

This template runs MiniMax-H3, which generates the picture and its
soundtrack in one pass. Dialogue, footsteps, music and room tone come
out of the same generation, with nothing to sync afterwards. Clips are
768p, 4 to 15 seconds, at 24 fps.

It comes with fifteen workflows. These are the six standard workflows:

- MiniMax - T2V - Custom Prompt: text to video and audio.
- MiniMax - T2V - Auto Prompt: same, but writes the full H3 prompt for
  you from a one-line idea.
- MiniMax - I2V - Custom Prompt: one image to video and audio.
- MiniMax - I2V - Auto Prompt: same, with the prompt written for you.
- MiniMax - R2V - Auto Prompt: reference-driven, with the reference
  manager and the prompt written for you. See below.

The MiniMax H3/Upscaling folder adds five upscaling variants
of the curated T2V, I2V and R2V workflows.

MiniMax - RefMod generates with saved RefMods. Select one in Load H3 RefMods
before running, or first create one using MiniMax H3/RefMod Studio:

- RefMod - Images: a folder of portraits, using the H3 video VAE.
- RefMod - Video: one clip, using the H3 video VAE.
- RefMod - Audio: an uploaded audio reference, using the H3 audio VAE.

The RefMod node pack is installed automatically. The image and video input
folders are input/refmod_images and input/refmod_video. Deployment creates
them under /workspace/ComfyUI when /workspace exists, or /ComfyUI otherwise.
Jupyter opens on your volume so you can upload there. RefMods save in models/refmods on that same
volume. Creation needs a VAE, not the diffusion model. Voice identity transfer
is not validated. Refresh RefMods in the loader after saving a new reference.
These references preserve appearance and other content; they do not train H3.

The three Auto Prompt workflows need an OpenRouter key. Set the LLM_KEY
variable to your key, or paste it into the OpenRouter API Key node in
the graph. Prompt writing is billed by OpenRouter; everything else runs
on your pod.

## The R2V reference manager

Reference-to-video is the hardest of the three to prompt by hand. You
are not describing a scene, you are telling H3 which parts of which
reference to keep and which to throw away, and it wants that written
out reference by reference in named sections.

MiniMax - R2V - Auto Prompt does that part for you. The MiniMax
References Manager node in that graph has its own panel: click it, add
your images, video clips and audio clips, and the panel handles the tags
H3 expects (<Picture 1>, <Video 1>, <Audio 1>) and the order they go in.
Then write one line saying what you actually want in the direction box,
and the node writes the full six-section prompt.

Two things worth knowing:

The job_type setting picks which register it writes in. "standard"
writes a scene. "replacement" swaps one thing in a reference video for
the thing in a reference image, which is a different prompt shape
entirely. "auto" is the default and decides for you, and it only bothers
deciding when you have given it at least one video and one image.

Video references are resampled to 24 fps, because that is what H3
generates at. A 30 fps clip keeps its real duration, not its frame
count.

The Generated Prompt panel shows you what the node wrote and sent. If a
clip surprises you, read that before you change anything else. The node
also has a second output called debug, which nothing is wired to in the
shipped graph: connect it to a Display Any node and it reports the
model, the settings and the reference list it used, and on auto it tells
you which register it resolved to.

## Writing a prompt H3 responds to

ComfyUI hands your prompt to H3 exactly as you typed it. Nothing
rewrites it on the way in, which is why the local model can feel worse
than MiniMax's demo reels. The demos are fed a structured prompt and
most people type a sentence. This is the single biggest thing you can
fix, and it costs nothing.

H3 wants named sections. For text to video, three:

```
integrated_multimodal_description: ...
overall_soundscape: ...
non_diegetic_music: ...
```

A thin overall_soundscape gives you a near-silent clip. The audio is
generated, not attached, so describe the ambience, the sounds of the
action, the breathing. non_diegetic_music wants instrumentation, tempo
and dynamics rather than mood words: "sparse fingerpicked guitar, slow,
dropping to near silence" works, "melancholy and hopeful" does not.

Aim for 350 to 500 words of description. MiniMax's own prompt-writing
guides cover shot-cut timestamps and dialogue blocks. If you would
rather not write all that, use one of the two Auto Prompt workflows and
give it a one-line idea instead.

## Settings you can change

Set these in the environment variables tab. Click Edit Template before
you deploy, or edit the variables on this pod and restart it.

| Variable | Default | What it does |
|---|---|---|
| download_minimax_h3 | true on the RunPod template | Downloads the models and installs the workflows. If you remove it, the pod boots with no models. |
| minimax_quant | int8 | Which build to download: int8, fp8, nvfp4, or false for full bf16. See below. |
| LLM_KEY | empty | Your OpenRouter key, for the Auto Prompt workflows. |

## Picking a quant

You can skip this. The default int8 runs natively on every GPU RunPod
rents and the workflows are already set up for it.

| minimax_quant | What you get |
|---|---|
| int8 (default) | The int8 model. Works well everywhere. |
| fp8 | The fp8 model. Native on 4090, L40, H100, H200 and RTX 50xx cards. Slower than int8 on older cards. |
| nvfp4 | Same files as fp8. NVFP4 only accelerates on Blackwell cards (RTX 50xx); other GPUs fall back. |
| false | The full bf16 FL2VA and Ref2VA models. Needs a much larger network volume. |

The text encoder is the same int8 build whichever quant you pick. Only
the quant you ask for is downloaded, and the workflows are pointed at
those files automatically, so you never touch a dropdown. If you set a
value that is not on the list, the pod tells you and uses int8.

The default quantized set needs at least a 110 GB network volume. The full
bf16 set needs at least 200 GB; 220 GB leaves comfortable room for outputs.

## Turbo LoRAs

The T2V, I2V and R2V workflows make the draft with a Pika 8-step turbo
LoRA: Euler, Simple, 8 steps, shift 12 video / 3 audio. The template also
downloads the latest LightX2V 8-step builds as manual options.

| LoRA in the dropdown | Steps | Used by |
|---|---|---|
| pika_h3_flex_turbo_8step_hd_fl2va | 8 | T2V and I2V |
| pika_h3_flex_turbo_8step_hd_ref2va | 8 | R2V |
| minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16 | 8 | Manual option for T2V and I2V |
| minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16 | 8 | Manual option for R2V |

## Sol video decoder

With download_minimax_h3 set to true, the template also downloads
minimax_h3_sol_vae_int8_convrot.safetensors into models/vae. It is an
int8 Sol-H3 decoder, faster than the stock H3 video VAE. The bundled
workflows keep minimax_h3_video_vae_fp16 on the VAE loader, because
image-to-video and RefMod still encode with that file. Pick the Sol
file in the VAE dropdown when you only need a faster decode.

## Upscaling

The five workflows in MiniMax H3/Upscaling save the normal draft, then a
finished version with a 2160 px short edge at 48 fps and the draft's audio.
Every setting you need is on the main page. The steps run in two
subgraphs you never need to open:

- IC Upscale: enlarges the draft to a 1440 px short edge with RTX Super
  Resolution, then refines it in 3 steps with the Pika, Sharp and IC
  LoRAs, using the draft as its reference. In T2V and I2V, add LoRAs for this step in
  the Upscaling LoRAs (Ref2VA) box on the main page. R2V uses its normal
  LoRA box for both the draft and this step.
- RTX Finish: 1.5x RTX Super Resolution, then 2x RTX Frame
  Interpolation.

If a clip is too slow or runs out of memory, try setting short_edge on
IC Upscale to 1088. These workflows don't use the Minimax H3
Latent Upscaler (3D) node; it and its weight are still installed for
your own graphs.

## Spectrum

Spectrum is baked into the image. It skips some of H3's transformer
evaluations by forecasting the features they would have produced, which
makes sampling faster. Add the node "Spectrum Apply MiniMax H3", under
sampling/spectrum, to a graph to use it. Nothing uses it unless you add
it yourself.

The speedup is not free. Forecasting changes the denoising trajectory,
so the same prompt and seed will not give you the clip you get without
the node. A/B a seed before you commit to it, and turn it off for
finals.

## Dynamic VRAM is turned off here

This template starts ComfyUI with --disable-dynamic-vram. It is not a
performance choice. ComfyUI's dynamic VRAM mode has an open bug that hits
the MiniMax int8 models, and it shows up as a CUDA "illegal memory access"
that kills the run partway through. Turning it off avoids it.

You do not need to do anything. It is on your pod already.

If you want it back, set COMFY_EXTRA_ARGS to --enable-dynamic-vram and
restart the pod. Your setting is applied last, so it wins.

One thing worth knowing if you do hit that error: it breaks the whole pod,
not just the one job. Every later run fails the same way until ComfyUI is
restarted. Restart the pod and it clears.

## Live previews while sampling

The bundled workflows show an animated preview of the video while it is
sampling. That part has not changed.

For graphs you build from scratch, the animated preview now follows
VideoHelperSuite's own default, which is off. Earlier versions of this
template switched it on for you. To turn it on, open Settings, find the
VHS section, and enable animated previews.

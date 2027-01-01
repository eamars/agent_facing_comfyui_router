# Design decisions

Why the service works the way it does. Current behaviour lives in the [README](../README.md),
[`workflows/catalog.json`](../workflows/catalog.json) and the agent manifest
(`/.well-known/agent-manifest.json`); this file keeps the reasons and the evidence behind them.
The dated reports it replaces (interface audit 2026-09-17, Qwen integration 2026-09-22, Qwen
uncensored swap 2026-09-26, MOSS integration 2026-10-16) are in git history before this file.

## Runtime and resources

**One serial worker; models switch inside it** (2026-09-17, `48a8bcd`). Named jobs run through
ComfyUI's native serial prompt worker. `project_nodes/runtime_guard.py` wraps it: a different
workflow clears executor caches and unloads models before running, the same workflow keeps them,
and a failed job resets what is assumed resident. An earlier coordinator unloaded models from a
background thread while a native job was running; doing it inside the worker removed that race.

**No memory pre-checks** (2026-10-15, `3ddbe71`). A free RAM/VRAM snapshot cannot predict whether
a job fits (Windows pages, ComfyUI offloads). The old 20 GiB gate refused Qwen jobs that ran fine:
one succeeded with 15.4 GiB free. Jobs now always run; a real out-of-memory failure is reported as
`error.code: out_of_memory`, and the pixel budget only adds a warning.

**CPU VAE commit misses become clean OOM** (2026-10-25, `81b1994`). With `--cpu-vae`, torch's
mimalloc arena wrote into uncommitted pages when Windows refused a commit (error 1455), crashing
the server with an access violation instead of raising. `MIMALLOC_DISALLOW_ARENA_ALLOC=1` in the
launcher turns that into a "not enough memory" error that the API reports as `out_of_memory`
(about +0.3 s per 512² decode). The page file was also raised to 128,000 MB.

**The VAE runs on the GPU** (2026-12-31). The launcher had passed `--cpu-vae` since the first commit
with no recorded reason. On the CPU the VAE took most of each job; on the GPU, with the same seeds:

| Job | CPU VAE | GPU VAE |
| --- | --- | --- |
| Qwen text-to-image 1024² | 31 s | 6.5 s |
| Qwen edit 1024² | 41 s | 9 s |
| Qwen edit 1344² | 74 s | 16 s |
| Anima 896×1152 | 9 s | 2 s |
| JANKU 1024×1536 | 19 s | 6 s |

The pictures match by eye. No job ran out of VRAM or fell back to tiled decoding, including Qwen
at 2048², JANKU at 1536² and in a batch of 4, Moody Desire and MOSS at 1536², and Qwen, JANKU and
Moody Desire with another process holding 4 GiB. If a decode ever does run out, ComfyUI retries it in tiles.

**The GPU is pinned by UUID.** CUDA's device order differs from `nvidia-smi`'s on this machine, so
the launcher exposes only the RTX 4090's UUID and refuses device-override arguments.

## Models and routing

**Qwen-Image 2.1 ran the uncensored Q4_K_M GGUF** (2026-09-26, `ad14afc`; replaced by Turbo, below). It replaced the
official INT8 ConvRot diffusion model with the same graphs and API contract (Hugging Face revision
`40319fb15542f0ad22921e0124a191a8a935a60a`, SHA-256 `e79c8a00…41b41`). The INT8 file stays on disk
as a rollback copy and no route loads it. The publisher's uncensored LoRA was added later
(`861b066`, default strength 1.0). On the 4090 a 1024² text-to-image job takes about 52 s and a
single-reference edit about 63 s; edit output follows the source size, rounded to 32 px.

**Qwen-Image 2.1 runs the official Turbo checkpoint** (2026-11-20). abenzerps turned the pinned
repo into a Turbo-only one and dropped the uncensored LoRA, so the remaining files were repinned
to a SHA-256-identical mirror and the alternatives were tested at 1024² with fixed seeds (photo,
text poster, anime, two nudes, two explicit scenes). The "UC" GGUF is the official base weights,
and the base is not censored: plain BF16 without any LoRA drew the nude and explicit prompts, and
the uncensored LoRA changed almost nothing (Q4 + LoRA, BF16 + LoRA and plain BF16 were near
identical). Official Qwen-Image-2.1-Turbo (8 steps, the template's ManualSigmas, CFG 1) was the
best overall: correct text, good photo and anime, the best adherence and anatomy on the adult
prompts, and 3 s of sampling against 17 s for the Q4 GGUF. ChatR's Omni LoRA at CFG 5 took 33 s
to sample and exaggerated anatomy; Omni plus its Turbo LoRA came close to official Turbo but adds
two third-party LoRAs. The INT8 text encoder matched BF16. A whole 1024² job is about 33 s (was
about 45 s), most of it text encoding, the CPU VAE decode and model moves. The Fusal anime LoRA
was tested too: more anime polish than plain Qwen but below JANKU and One Obsession, and it needs
the non-Turbo base and its own 17.5 GB text encoder, so no route uses it.

**Qwen for real-world images, MOSS for layouts** (2026-10-16, `8eff134`). Twelve shared prompts
at seed 4242, plus layout JSON for MOSS:

| Test | Winner | Deciding detail |
| --- | --- | --- |
| Photo portrait, product label, chalkboard menu, counting, anime tags, prose poster | Tie | Both met the prompt |
| Chinese poster | Qwen | MOSS invented a garbled subtitle and seal |
| 12-detail scene | MOSS | 12/12; Qwen missed one object |
| NZ landscape | Qwen | Recognisably Central Otago |
| Weather-app UI mock-up | MOSS | Qwen sparse, garbled glyph |
| Macro at 1456² | Qwen | More authentic, 87 s vs 110 s |
| "a cat" | Qwen | MOSS deformed the face on a terse prompt |
| Poster as layout JSON | MOSS only | Every box within ~10 px, two seeds |

Qwen is the default for `photo`, `product`, `landscape`, `poster` and `realistic` because it
tolerates short prompts, knows real places and does not invent text. MOSS is exclusive: only
`layout`, `ui mockup`, `moss` or its id select it, and it needs full descriptive prompts. MOSS's
explicit output is untested.

**Checkpoint versions are styles** (`f3fb305`). JANKU v5.0 stays beside v7.77 because they look
different: 'visual novel' selects v5, 'mainstream anime' selects v7.77.

**Content does not route** (2026-11-04, `6be7f30`). The model families here all make explicit
images (the owner's assessment; seen on JANKU, Anima Turbo and its character routes, Qwen-Image and
Moody Desire; MOSS is untested), so resolve chooses by subject and look, never by SFW/NSFW. A same-seed comparison showed
JANKU v7.77 (glossy doujin) and Anima Turbo (flat cel) both handle explicit anime well; choosing
between them is a style preference left to each agent's skill. `content_mode`, `input_type` and
`prompt_granularity` are accepted but ignored with a `deprecated_selector` warning, so older
callers keep working. A route's `best_for` may still name a specialty: Moody Desire (Flux.2
Klein) is a realism-first model ranked below Qwen-Image, MOSS and Anima Turbo, selected by style
'moody desire', with explicit realistic people as its stated specialty (`3cd4a6d`).

**One Anima route per AI girl** (2026-11-03, `9d6a18c`, `4aedb4c`). Character LoRAs are judged
against the public setting sheets (Lanpose's muse sheets), not only their own cards. The JANKU
LoRAs for Claude and DeepSeek drew a different design; those for ChatGPT, Qwen and Gemini were
less faithful than Anima. A same-seed NSFW check showed each Anima character route keeps its
identity, so every AI girl has exactly one route. GLM, Grok and Kimi use aiseaK's multi-character
aigirls LoRA. Doubao was skipped by choice.

**Anima Turbo stays on v1.1** (2027-01-01). v1.2 and v1.2b were compared with it at the same seeds on
51 cases. With this project's settings v1.2 holds poses equally (PCK 0.75), but its colour is purer and its
blacks heavier, so figures stand apart from the scene where v1.1 tints them with its light; the owner
prefers v1.1. Steps, sampler, shift, quality tags and prompt words did not close the gap. The developer's
settings (Euler, 8 steps, no quality tags) also dropped pose PCK to 0.53 and broke both inpaint cases.

**AI girls LoRA v2.5** (2027-01-01). aiseaK's v2.5 replaces v1.0 for GLM, Grok and Kimi and siling40's
LoRA for Claude, whose black and orange overskirt it draws and the old one dropped. It also adds Llama,
New Bing, Wenxin, MiniMax, OpenCode, MiMo and Seedance; those seven were not checked against public
setting sheets. Triggers are now plain names at strength 0.8. DeepSeek, ChatGPT, Qwen and Gemini keep
their dedicated LoRAs. Explicit output with v2.5 is untested.

**Animagine XL 3.1 retired** (2027-01-01). The oldest checkpoint here (March 2024) appeared in 2 of
the 1,454 images saved since 2026-11-06, both of them face-reference tests. Its NIKKE route went with
it and has no replacement: whether JANKU draws NIKKE characters is untested. The SDXL face-reference
route went too, because Anima has one with the same parameters; the old id now points there. Moody
Anima Mix had no use in the same period and was kept by the owner's choice.

## Agent interface

**API 2.0: a short manifest** (2026-11-04, `6be7f30`). The manifest went from 552 KB to about
31 KB: a five-step quick start, the route table and the input, pose, warning and error rules.
Full route detail comes from `/project/resolve` or `/project/workflows/{id}`. In the same 12 blind
tasks (a local LLM through tool calls, and a Haiku client that only saw the HTTP API) both agents
had every request accepted on the first try afterwards; the local model managed 10 of 12 before,
and Haiku went from eight partial manifest fetches to one full read.

**Face references are cropped to the face** (2026-11-20). Neither face adapter looks for a face:
IPAdapter Plus Face (SDXL) centre-crops a 224 px square, which on the full-body reference
(1116×2000) holds the dress and no head, and the Anima adapter letterboxes the whole frame into
512 px, leaving the face about 35 px wide. `face_image` is now cropped to a square 2.4 times the
DWPose face box, from the same cached skeleton the pose add-on uses, so agents can send any
picture of the character. Same seed, prompt without hair or eye colour: SDXL went from beige-grey
hair to her orange hair and amber eyes; Anima also picked up her sunflower ornament and ribbon.
A head shot is used as is, `input_fit=none` keeps the whole image, and both face-reference routes
now list DWPose among their models.

**Extend runs on the Qwen edit route, with an aligned paste-back** (2026-11-20). A waist-up crop of
the reference, padded below, was continued by four methods (seed 4242): Anima inpaint and Qwen
text-to-image with a masked latent (with or without the padded image as a reference) all left a
visible join; Qwen edit, given grey padding and an instruction naming the grey areas, continued
the dress, hair and feet seamlessly. Qwen edit redraws the whole frame, so the service pastes the
original pixels back, but a plain blend ghosted on two of three later probes (desk scene grown up
and right, photo 1.75x wider): Qwen had shrunk the original to 0.79-0.82 and shifted it by 130-190
px. An affine fit over the original region (ECC, 128 px -> 512 px -> full size) brought the
difference from 41-51 to 3.8-6.6 out of 255, and the blended seams came out clean on all four
probes. Above a residual of 15, or when the fit does not cover the canvas, the model's own redraw
is returned with a job warning. MOSS takes no image; Anima and SDXL would need inpaint-trained
models. MOSS's graph is a plain loader, sampler and VAE, so a masked latent could run there, but it
was not tried.

**Crop and resize are a synchronous tool, not a route** (2026-11-20). Agents often have no image
library, so the service crops and resizes for them (`POST /project/images/transform`, Pillow in the
API process, 30-450 ms). A queued route would have been more uniform, but the worker unloads every
model when the route changes, so cropping one picture would have cost the next job a full model
reload. Only super-resolution needs a model; it would be a queued route, and none exists yet. Resizing to a width and
height of another shape crops the centre instead of stretching; enlarging is Lanczos only and warns
`upscaled_without_model`. Job outputs are accepted as sources by their `/view` URL, which removes the
download and re-upload step. `crop {"around": "face"}` frames the largest face DWPose finds: a blind Haiku client, with no way
to locate the head, had read the face box out of a face-reference dry run's warning instead.
Framings were set by eye on an anime full figure, a seated figure and a photo: head 1.9x the
brow-to-chin box with the head centred (1.6x cut the hair), head-and-shoulders 3x with the head
40% down (2.4x, the face-reference crop, showed no shoulders, which Haiku also flagged), upper
body 4.5x with the head 30% down. The response reports face_box so an agent that cannot see the
picture can check the framing.

**Upscaling is a light tool with two models; Qwen redraw stays an alternative** (2026-11-20).
`POST /project/images/upscale` runs ComfyUI's upscale nodes through the serial worker, marked light
so runtime_guard does not reset caches or unload models around it. ComfyUI's own memory manager still
moves Qwen out of VRAM for the upscaler's tiles: the next Qwen job took 28.1 s against 25.6 s warm.
Models came from an A/B of four candidates (4x from a quarter-size copy against the original, and 2x
on full-size pictures): 4x-AnimeSharp for anime and painted pictures (RealESRGAN_x4plus_anime_6B
redrew faces), RealESRGAN_x4plus for photos (4x-UltraSharp broke up on a small source). Against a
Qwen edit redraw at 2x (768 to 1536): the upscaler took 2.5 s and changed the picture least (mean
difference after shrinking back 4.1 photo, 1.5 anime); the redraw took 134-143 s and changed more
(9.3, 4.9) but gave a photo wall natural texture that the upscaler smoothed away, and it cannot go
past Qwen's 2.4 MP. The manifest offers the redraw as the photo alternative.

**Contract rules from the 2026-09-17 audit, still in force.**
- Unknown fields return 400 and an unknown workflow 404, with one error shape: `type`, `message`,
  `route`, `expected` and optional `details`. A missing prompt returns 422.
- `job_id` is an alias of `prompt_id`.
- A dry run runs ComfyUI's native graph validation.
- Uploaded inputs persist until deleted, with no TTL.
- Inpaint composites the unmasked source pixels back exactly.
- At CFG 1 the sampler skips negative conditioning. The API warns only when the caller sent a
  negative prompt.

## Pose add-on

**One `pose` parameter for every family** (2026-11-03). It takes a library view id or an
uploaded image. A blind test chose this interface: with a mock API, a local LLM and Haiku each
handled 11 tasks, and library ids plus uploads scored 11/11 after two doc fixes, while
text-matched descriptions and agent-written keypoints lost. DWPose turns either input into a
whole-body skeleton, and each family's adapter draws it in the style that adapter was trained on.
Fidelity is PCK@0.1 with and without the pose, measured through the API with
`scripts/verify_pose_fidelity.py`. The test subject is Xiaoman, a prompt-only character: a
character LoRA (Claude 娘) held its own stance and hid the adapter's effect.

| Family | Mechanism | With pose | Without | Commit |
| --- | --- | --- | --- | --- |
| SDXL / Illustrious | Xinsir OpenPose ControlNet | 0.75 | 0.34 | `c0242b3` |
| Anima | Anima Control Pose Preview-2 (control LoRA + embedder) | 0.77 | 0.28 | `560b401` |
| Qwen-Image 2.1 text-to-image | Skeleton as a reference image of the text encoder | 0.96 | 0.44 | `b0aa46c` |
| Moody Desire (Flux.2 Klein) | Skeleton as a `ReferenceLatent` | 0.83 | 0.44 | `6d72fee` |

What was tried and rejected:
- **Kohya's Anima LLLite pose-1** gained only +0.09.
- **Anima any-test-v2** copied the sketch's mannequin shape instead of the pose.
- **Qwen's edit route** pasted the pose image into the picture instead of re-posing the character
  (4 of 4 tries).

Pose therefore applies only to generation from text, with or without a face reference. Edit,
image-to-image and inpaint requests are refused, since the pose fights the source image, and
Anima inpaint also crashed on odd latent sizes. MOSS accepts no image input, so it takes no pose.

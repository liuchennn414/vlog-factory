# Capstone Proposal: Pocket Animal Vlog Factory

## 1. Problem and User

People who enjoy cozy, character-led vlogs want short, shareable stories without filming real people. Pocket Animal Vlog Factory turns a fictional animal character's day into a consistent illustrated vlog: a scene image and narrated voice clip for each record, plus an animated clip for selected scenes. The character, Pip, is a red panda who wears clothes and lives an everyday city life: coffee, work, the gym, shopping, cooking, dates and time with friends. Using an animal character avoids depicting or impersonating real people.

## 2. Input Records (`CSV`)

- **Dataset:** `data/vlog_scenes.csv`, a synthetic, hand-authored set with no personal data.
- **Columns:** `id`, `day_id`, `scene_name`, `time_of_day`, `location`, `activity`, `character_description`, `visual_style`, `narration_text`.
- **Batch:** 100 scenes, from 10 themed fictional days of 10 scenes each, produce 100 images and 100 narration clips. A deterministic sample of 10 records (`seed=42`) produces 10 videos.

## 3. GPU Media Models

| Role | Exact Model ID & Revision | Modality | Target GPU & Preset | Licence |
|---|---|---|---|---|
| `image` | `Efficient-Large-Model/Sana_1600M_1024px_diffusers` (`ac0da2ff55fbe434795be0dce883042e4d49e2fc`) | Text-to-image (`1280x736` PNG, close to the video's shape) | `gpu-l40s-a` (`1gpu-8vcpu-32gb`) | [Apache-2.0](https://huggingface.co/Efficient-Large-Model/Sana_1600M_1024px_diffusers/blob/main/LICENSE) |
| `speech` | `hexgrad/Kokoro-82M` (`f3ff3571791e39611d31c381e3a41a3af07b4987`) | Text-to-speech (MP3 narration) | `gpu-l40s-a` (`1gpu-8vcpu-32gb`) | [Apache-2.0](https://huggingface.co/hexgrad/Kokoro-82M) |
| `video` | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` (`b8fff7315c768468a5333511427288870b2e9635`) | Image/text-to-video (`1280x704` MP4, 5 s) | `gpu-l40s-a` (`1gpu-8vcpu-32gb`) | [Apache-2.0](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) |

## 4. Pipeline and Quality Checks

1. **Plan (`llm`):** An OpenAI-compatible planner (`zai-org/GLM-5.3-Flash`) produces validated JSON with a pose, background details and a motion. Code combines them with the fixed character, style and narration from the CSV into `image_prompt` and `motion_prompt`, so the planner can't change how Pip looks. Prompts and model revisions are versioned with the run.
2. **Generate (`image` + `speech`):** Submit image and narration work to Nebius Serverless AI GPU jobs. Persist each job ID and per-record stage in a manifest; use idempotent record/stage keys so a resumed run skips completed work.
3. **Judge and retry:** A vision model (`zai-org/GLM-5.3-Flash`) answers fixed yes/no questions, and code turns the answers into the verdict. Check each image against the requested character and scene, and reject readable text, watermarks, or severe visual defects. Check narration against the approved script and reject empty or failed audio. Retry failed generation up to two times and record each verdict and reason.
4. **Animate (`video`, async):** Once its keyframe passes, submit video jobs asynchronously for the 10 sampled records. Store job IDs and state, poll/resume without blocking the whole batch, and judge that each clip follows its keyframe and requested motion.
5. **Store and evaluate:** Save accepted assets and a per-record trace to S3-compatible object storage. Compare judge verdicts on a 20-record, human-labeled golden set; report agreement and a quality baseline.

The agent exposes separate tools to submit media jobs and inspect/resume their status. Each trace records prompts and revisions, job IDs, stage timings, retries, judge decisions, and GPU cost. The run report includes success rate, p95 time per asset, cost per accepted asset, and an explicit pass/fail and go/no-go decision. Initial SLO targets: at least 95% of records accepted and total GPU cost no more than $5. Targets for p95 time per asset (separately for image, narration, and video) and for cost per accepted asset are set from the 10-record pilot and fixed before the full run. Time is measured per asset type because only 10% of records have a video, so a single p95 across all records would mostly measure video Job startup.

## 5. Initial Budget Estimate

Estimate uses the course's measured L40S baseline in `eu-north1`: `$1.5484/h` (`$0.0004301/s`), with image/speech/video generation times of `4.42 s`, `1.88 s`, and `157.49 s`. Allow 20% additional generation attempts across all three modalities. Fixed startup and model-load overhead is based on the filled example's shard counts.

- **Images:** 2 shard Jobs; `F = $0.1140` per worker run, `c = $0.0004301 × 4.42 s`. For 120 attempts: fixed `$0.2280` + marginal `$0.2281`.
- **Narration:** 1 shard Job; `F = $0.1042`, `c = $0.0004301 × 1.88 s`. For 120 attempts: fixed `$0.1042` + marginal `$0.0970`.
- **Videos:** 2 shard Jobs; `F = $0.0004301 × 722.20 s` per worker run, `c = $0.0004301 × 157.49 s`. For 12 attempts: fixed `$0.6212` + marginal `$0.8128`.
- **Update, 1 January 2027, from our own runs:** the first real clip showed that 832x480 distorts the character, and the model officially supports only 1280x704 in landscape. A clip at that size took 469 s and peaked at 34.7 GB. With measured startup times, the full run is estimated at about `$4.30` on demand on `gpu-l40s-d` before retries (images `$1.11`, narration `$0.15`, videos `$3.03`). That leaves little room for retries under `$5`, so the limit is reviewed after the 10-record pilot.
- **Original estimate of total GPU compute (832x480):** approximately **$2.09**, within the proposed `$5` run budget. This counts retries inside the original Jobs; each separate retry round also pays Job startup again, so the estimate is revised after the pilot. Actual spend will be measured from job timings and reported per accepted asset.

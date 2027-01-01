# Guide: how the vlog factory works

For anyone new to the project. You only need to know how to open a terminal.

## The idea

Each row of `data/vlog_scenes.csv` is one moment in Pip's day: where Pip is, what Pip is doing and wearing, and what Pip says. The program turns each row into media, in this order:

```
CSV row -> prompt -> image -> judge -> voice clip -> check -> video (some scenes) -> judge
```

The image comes before the video because the video model brings the approved image to life.

Three AI models do the work:

| Makes | Model | Result |
|---|---|---|
| Image | Sana 1600M | 1280x736 picture |
| Voice | Kokoro 82M | MP3 |
| Video | Wan2.2 TI2V-5B | 5-second MP4 with no sound |

They need a powerful graphics card (GPU), so we rent one from Nebius for a few minutes at a time.

## Words you will see

- **Job:** one rental of a GPU machine. It starts, loads a model, makes files, and shuts down. Starting up usually takes longer than making the files, so we put many scenes in one Job.
- **Bucket:** online storage. Jobs save their files there, and we copy them to our computer.
- **Run:** one attempt at making a batch, with a name such as `smoke-1`. That name is the **run ID**.
- **Manifest:** the run's save file. It records what is finished, what failed and what it cost.
- **Resume:** continue from the save file without redoing finished work.
- **Spot and on-demand:** two ways to rent. Spot costs about half as much, but Nebius can take the machine back at any time. On-demand is not taken back this way.
- **Preempted:** Nebius took a spot machine back.
- **LLM:** a large language model, like the one behind a chatbot. Ours can also look at pictures. We pay per use, usually a fraction of a cent.
- **Agent:** an LLM that can use tools. Ours starts Jobs, waits for them and decides what to do next.
- **Smoke test:** a tiny real run that shows whether the basics work before we pay for a big one.

## What we have built

| Phase | What it added | State |
|---|---|---|
| 0 | Project setup and an updated proposal | Done |
| 1 | The full pipeline with a pretend GPU: saving, resuming, retries and a spending limit | Done |
| 2 | Real GPU Jobs for images, voice and video | Done |
| 3 | AI planner, AI judge, the agent, and a 10-scene pilot | Built and tested offline. The real pilot is next |
| 4 to 7 | Scoring the judge against human labels, the 100-scene run, the report, publishing | Not started |

## The Phase 2 smoke test, command by command

Each command tests one more part than the last, starting with the cheapest. If one fails, you know where to look. Run them from the project folder.

Before you start, you need:
- `uv` installed
- a Nebius account, signed in with the Nebius command-line tool
- a `.env` file copied from `.env.example`, with your `BUCKET` name
- access keys for that bucket. Never share or commit them

`uv run` at the start of each command means "use this project's own Python setup".

### 1. `check`: is everything connected?

```
uv run vlog-factory check
```

- **Does:** writes one small file to the bucket and reads it back. Then asks Nebius, "would you accept these three Jobs?"
- **Tests:** sign-in, bucket access, and the Job settings.
- **Cost:** no GPU is rented.
- **Good result:** `Ready.`

### 2. `run`: can we make images?

```
uv run vlog-factory run --run-id smoke-1 --backend nebius --limit 2 --videos 1 --budget 1 --stop-after image
```

- **Does:** shows the estimated cost, asks you to confirm, then rents a GPU and makes two images.
- **Tests:** the whole path for the first time: start a Job, load a model, save to the bucket, check the file, record the cost.
- **Good result:** a table with 2 accepted images.

| Option | Meaning |
|---|---|
| `--run-id smoke-1` | The run's name. You need it for every later command |
| `--backend nebius` | Use real GPUs. Without it, the run is a free simulation |
| `--limit 2` | Use only the first 2 scenes |
| `--videos 1` | Make 1 video later in this run |
| `--budget 1` | Don't start a Job if the estimated total would pass $1 |
| `--stop-after image` | Stop after the images so a person can look at them |

The budget is checked **before** each Job starts, using an estimate. It can't stop a Job that is already running, so the final cost can end up slightly higher.

### 3. `fetch`: let a person look

```
uv run vlog-factory fetch --run-id smoke-1
open runs/smoke-1/files
```

- **Does:** copies the finished files from the bucket to your computer. Costs no GPU time.
- **Why it matters:** the automatic check only catches broken, blank or wrong-sized images. It can't tell whether Pip is in the right place, or has two tails. Until the AI judge arrives in Phase 3, **you** are the quality check.

### 4. `resume` to voice: can we continue, and make speech?

```
uv run vlog-factory resume --run-id smoke-1 --stop-after speech
```

- **Does:** opens the save file, sees that the images are done, and makes only the two voice clips. It starts a paid Job **without asking again**.
- **Tests:** the voice model, and that finished images are not made or paid for twice.
- **Automatic check:** the clip isn't silent and has a sensible length. A second AI model writes down what it hears, and that must closely match the script.

### 5. `resume` to the end: can we make a video?

```
uv run vlog-factory resume --run-id smoke-1
```

- **Does:** makes the one video from its approved image. This is the slowest and most expensive step. It also starts **without asking**.
- **Tests:** whether the big video model fits on this GPU, how long it takes, and whether Pip still looks like Pip when moving.
- **Automatic check:** the MP4 is complete and has the right number of frames. It does not judge whether the movement looks good.

If Nebius keeps taking the spot machine back, switch to on-demand and raise the limit:

```
uv run vlog-factory resume --run-id smoke-1 --pricing on-demand --budget 2
```

`--budget` is the limit for the **whole run**, including what was already spent. Both changes are saved, so later resumes of this run use them too.

### 6. `status`: what happened, and what did it cost?

```
uv run vlog-factory status --run-id smoke-1
```

- **Does:** reads the save file. It starts nothing, and you can run it at any time.
- **Look at:** `accepted` and `rejected` (quality), `load s` and `s per asset` (speed), `GPU GB` (memory used), and `USD`.

Costs are our calculation, not the Nebius bill. We count from when a Job is created until it ends, including any wait for a machine, so the number may be higher than the real charge.

### 7. `cleanup`: stop paying

```
uv run vlog-factory cleanup --run-id smoke-1
```

- **Does:** cancels this run's unfinished Jobs. It keeps all finished files.
- **When:** after you stop a run early. **Ctrl-C only stops the program on your computer. The rented GPU keeps running and costing money.** To continue instead, use `resume`, which picks up the Job that is still running.

## What the smoke test taught us

Results from `smoke-1` on 1 January 2027, $1.05 in total:

| Job | Result | Calculated cost |
|---|---|---|
| 2 images, spot | Worked. Model loading took 137 s, then 2 to 5 s per image | $0.20 |
| 2 voice clips, spot | Worked. Loading took 22 s, then under 2 s per clip | $0.04 |
| Video, spot, try 1 | Machine taken back after 9 minutes | $0.11 |
| Video, spot, try 2 | Machine taken back after 17 minutes | $0.21 |
| Video, spot, try 3 | Cancelled | $0.08 |
| Video, on-demand, default machine | No free machine after about 28 minutes, so it never started | $0.00 |
| Video, on-demand, `l40s-amd` | Worked. Loading took 464 s and the clip 173 s, using 33.9 GB of GPU memory. But Pip looked wrong | $0.41 |

- **Use on-demand for video.** Two spot machines were taken back before the video was finished, and a lost video starts again from the beginning. Images and voice are quick, so spot worked for them.
- **On-demand does not guarantee a machine.** It means nobody takes it away once you have it. If Nebius has none free, try another machine type with `--gpu`.
- **"Accepted" does not mean good.** The video passed every automatic check, but after one second Pip turned around, the back of the head became black hair, and the nose floated away from the face. Always watch the clips.
- **Use the size a model was made for.** We asked for 832x480, but this video model officially supports only 1280x704 (or the same size upright). We now use 1280x704, which takes longer and costs more.
- **Ask for small movements.** When a character turns around, the model has to invent a side it has never seen. Our video prompt now asks Pip to keep facing the same way and move gently.
- **The fix worked.** The next video, in run `city-1`, shows Pip calmly sipping coffee. At the larger size it took 469 s, and that Job cost $0.57.
- **A bad picture makes a worse video.** That image already had two tails. Check images before paying for video.
- **The prompts needed work.** One image had two tails and another lost its kitchen. The scenes now take place in the city, and each prompt describes Pip's clothes, a human-like pose and a background that fills the picture.
- **Waiting can cost more than making.** The image Job counted 981 seconds, and only about 6 of them were spent making images.

## Phase 3: the planner, the judge and the agent

Until now, a fixed template wrote the prompts, a person had to spot bad pictures, and a person typed every command. Phase 3 gives these jobs to an LLM, with limits set by our code.

| Part | What it does | What it can't do |
|---|---|---|
| **Planner** | Adds a pose, background details and a movement to each scene | Change how Pip looks, the style or the narration. If it fails, the old template is used |
| **Judge** | Looks at each image and at five frames of each video, and answers yes/no questions. Is it the right character, with the right clothes, activity and place? Any writing? Any broken body parts? | Accept something without a complete answer. Any "no" means reject |
| **Agent** | Runs the stages in order, waits for Jobs, starts retries and writes a report | Skip your approval, pass the spending limit, retry more than twice, or repeat a broken Job |

A rejected image or video is made again with the judge's suggestion added, up to two more times.

The instructions for all three are text files in `src/vlog_factory/prompts/`. To change one, copy it to a new version, such as `judge-image-v2.md`, and update the version name in the code.

### Try the agent for free

```
uv run vlog-factory agent --run-id demo-agent
```

This follows the same steps with a simple script instead of an LLM, and placeholder files.

### The real pilot

**1. `check` now also checks the LLM.** It confirms that your key works and shows the price. It costs nothing.

```
uv run vlog-factory check --gpu l40s-amd --pricing on-demand
```

**2. `judge` tries the AI judge on pictures you already have.** It needs no GPU, changes nothing, and should cost a few cents at most.

```
uv run vlog-factory judge --run-id smoke-1
uv run vlog-factory judge --run-id city-1
```

We know the answers, so this tests the judge. It should **reject** the `smoke-1` video with the floating nose and the image with two tails, and **accept** most of `city-1`. If it gets these wrong, improve its instructions before paying for a GPU.

**3. `agent` runs 10 scenes and 2 videos.**

```
uv run vlog-factory agent --run-id pilot-1 --backend nebius --limit 10 --videos 2 --budget 3 --gpu l40s-amd --pricing on-demand
```

- It asks you before each stage and shows the estimated cost. Before the voice and video stages, it also copies the files so far to `runs/pilot-1/files`. **Look at them before you answer `y`.**
- Approval covers that stage's retries too, within the budget.
- If you answer `n`, press Ctrl-C or lose your connection, repeat the same command. It continues where it stopped.
- The table is the measured result. The agent's report is written by an LLM, so trust the table if they disagree.

## Changing the scenes

Edit `data/vlog_scenes.csv`, then start a **new run ID**. Each run keeps its own copy of its scenes in `runs/<run-id>/scenes.csv`, so editing the CSV never breaks a run you still want to resume.

- Keep the description of Pip's body the same in every row. Only change the part after `wearing`.
- Keep `visual_style` the same in every row, or the vlog will look like several different films.
- The wording around each scene is in `src/vlog_factory/planner.py`.

To test new scenes, make a few images and look at them before paying for a video. Five images cost about the same as two, because most of the cost is starting the machine:

```
uv run vlog-factory run --run-id city-1 --backend nebius --limit 5 --videos 1 --budget 2 --stop-after image
uv run vlog-factory fetch --run-id city-1
open runs/city-1/files
```

If the images look good, make the voice clips and the one video, then watch it:

```
uv run vlog-factory resume --run-id city-1 --gpu l40s-amd --pricing on-demand
uv run vlog-factory fetch --run-id city-1
```

## The automatic code tests

These are different from the smoke test. They check our **code**, and use no GPU, internet service or money:

```
uv run pytest
```

Run them after every code change. Everything should say `passed`.

| Test file | Question it answers |
|---|---|
| `test_records_storage.py` | Is the CSV valid, and do files save and load correctly? |
| `test_pipeline.py` | Do steps run in order, with the right retries and spending limit? |
| `test_resume.py` | If the program is killed at any save point, can it continue without repeating work? |
| `test_cli.py` | Do the commands work, give clear errors, and ask before paid runs? |
| `test_nebius.py` | Are our Job requests valid, and do we read Nebius's answers correctly? |
| `test_judge_workers.py` | Do the automatic checks catch bad files, and are black bars removed? |
| `test_llm.py` | Do the planner and AI judge handle good, bad and missing answers? |
| `test_agent.py` | Does the agent finish a run, and do its limits hold? |
| `test_rehearsal.py` | Do the smoke test commands work against a pretend Nebius and bucket? |

Passing tests do **not** prove that pictures look good or that a model fits on the GPU. Only a real run shows that.

## When something goes wrong

| What you see | What to do |
|---|---|
| `Set BUCKET in .env` | Add your bucket name to `.env`, without `s3://` |
| `preempted` | Nothing at first: the program tries again by itself, up to 3 Jobs. If it keeps happening, resume with `--pricing on-demand` |
| `Nebius had no free ... machine` | Nothing ran and it cost nothing. Resume with another machine type (see below), or try again later |
| `The model ... is not available` | Models get retired. Choose another with `--llm-model` and `--judge-model` |
| `gave no usable answer` | Repeat the command. Finished work is kept |
| `Budget stop` | Check `status`. If the cost makes sense, resume with a higher `--budget` |
| A Job `failed` | Read its log with `nebius ai job logs <job-id>` before resuming, or you may pay for the same failure again |
| `different scenes, models or settings` | The run can't mix old and new inputs. Use a new run ID |
| You pressed Ctrl-C | Use `resume` to continue, or `cleanup` to cancel the GPU Job |

### Choosing another machine type

Each type has its own stock of machines, so one can be free when another is not. The choice is saved for later resumes.

| `--gpu` | What it is | On-demand price per hour |
|---|---|---|
| `l40s` | The default | $1.55 |
| `l40s-amd` | The same graphics card with a different processor and more memory (96 GB) | $1.82 |
| `h100` | A faster, more expensive card. Works only with `--pricing on-demand` here | $4.50 |

```
uv run vlog-factory resume --run-id smoke-1 --gpu l40s-amd --pricing on-demand
```

## Where things are

| Path | What it holds |
|---|---|
| `data/vlog_scenes.csv` | The 100 scenes |
| `runs/<run-id>/manifest.json` | The save file. Don't edit it |
| `runs/<run-id>/events.jsonl` | A diary of the run, one line per event |
| `runs/<run-id>/files/` | Images, sound and video copied by `fetch` |
| `src/vlog_factory/cli.py` | The commands |
| `src/vlog_factory/pipeline.py` | The order of steps, retries and budget |
| `src/vlog_factory/planner.py` | Turns a scene into a prompt |
| `src/vlog_factory/judge.py` | The automatic checks and the AI judge |
| `src/vlog_factory/agent.py` | The agent and its four tools |
| `src/vlog_factory/prompts/` | Instructions for the planner, judge and agent |
| `src/vlog_factory/workers/` | The code that runs on the rented GPU |
| `src/vlog_factory/config.py` | Models, prices and limits |

`runs/` is not saved to Git. The bucket holds the original files.

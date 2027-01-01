# Pocket Animal Vlog Factory

Turns a spreadsheet of scenes into a narrated animal vlog. The star is Pip, a red panda who wears clothes and lives an ordinary city life: coffee, work, the gym, shopping, cooking, dates and friends.

From 100 scenes, the goal is 100 images, 100 voice clips and 10 short videos, made by open models on rented cloud GPUs (Nebius). All media is AI-generated.

**Status:** work in progress. The pipeline runs end to end in a free simulation. Real images, voice clips and videos have been made on GPUs. An AI planner, judge and operator agent are built and tested offline, and their first real run is next. The full 100-scene run and the report are still to come.

## Try it free

You need [uv](https://docs.astral.sh/uv/). This needs no account or GPU, and writes placeholder files instead of real media.

```
uv sync
uv run vlog-factory plan
uv run vlog-factory run --run-id demo-1
uv run vlog-factory status --run-id demo-1
uv run vlog-factory agent --run-id demo-agent
```

## Learn more

- [docs/guide.md](docs/guide.md): how it works, what every command does, and how to run it on real GPUs
- [proposal.md](proposal.md): goals, models, budget and quality targets

Code is under the [MIT licence](LICENSE). Model licences are listed in the proposal.

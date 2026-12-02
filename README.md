![MotionChallenge Core — An open, reproducible benchmark for humanoid motion tracking.](docs/images/motionchallenge-banner.svg)

<p align="center">
  <a href="https://motionchallenge-project.github.io/motionchallenge/">🏆 <b>Leaderboard</b></a> &nbsp; · &nbsp;
  <a href="https://motionchallenge-project.github.io/motionchallenge/models/">🤖 <b>Models</b></a> &nbsp; · &nbsp;
  <a href="https://motionchallenge-project.github.io/motionchallenge/protocol/">📖 <b>Protocol</b></a> &nbsp; · &nbsp;
  <a href="https://motionchallenge-project.github.io/motionchallenge/submit/">📤 <b>Submit</b></a>
</p>

MotionChallenge evaluates humanoid motion tracking with MuJoCo Warp. Each model repository provides an adapter, original author checkpoint, local weight conversion and pinned dependencies.

## Evaluate

Download the original motion dataset, then use a model repository:

~~~sh
git clone --recurse-submodules https://github.com/MotionChallenge-Project/MotionChallenge-heft
cd MotionChallenge-heft
uv run --locked python evaluate.py --dataset seed --data /data/seed/g1.tar.gz --output results/seed
uv run --locked python evaluate.py --dataset lafan --data /data/lafan --output results/lafan
~~~

Requires Linux x86-64, Python 3.12, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU compatible with the locked CUDA dependencies. Each command downloads and checks the author weights, converts and caches them locally, evaluates the full selected dataset and verifies the recorded trajectories.

- **BONES-SEED:** download the original `g1.tar.gz` from [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) and keep it intact. The benchmark uses 129,561 motions selected by the [feasibility inclusion list](suites/seed/selection.jsonl.gz).
- **LAFAN1:** download the 40 G1 CSV files from [LAFAN1 Retargeting Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset). The data directory contains `g1/*.csv`.

Data stays local and is used under the upstream terms. Use `--cache PATH` to share downloaded weights, conversions and reference caches across runs; `--device cuda:0` selects a GPU and `--weights PATH` supplies a local original checkpoint. See [dataset preparation](docs/BENCHMARKS.md) for supported inputs.

## Verify and reproduce

Results record the protocol, checkpoint, source, dataset and trajectory hashes. Independent CPU MuJoCo recomputes the recorded body poses and metrics. Run the evaluation again into a separate directory to compare reproducibility:

~~~sh
uv run motionchallenge-verify results/lafan/result.json --jobs 8
uv run motionchallenge-reproduce results/lafan results/lafan-repeat --output reproduction.json
~~~

The comparison checks matching data, checkpoint, adapter and simulator identities, then reports aggregate and per-motion numerical differences.

Ranked entries require an observation audit, author-inference and batch-conversion validation, and verified full-suite results. See the [model registry](docs/mjwarp-model-admissions.json) for admission records.

## Citation

If you use MotionChallenge in your work, please cite:

```bibtex
@misc{motionchallenge2026,
  author       = {{MotionChallenge Team}},
  title        = {{MotionChallenge}: An Open, Reproducible Benchmark for Humanoid Motion Tracking},
  year         = {2026},
  url          = {https://motionchallenge-project.github.io/motionchallenge/}
}
```

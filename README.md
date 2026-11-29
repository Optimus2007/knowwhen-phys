# KnowWhen-Phys

A small model that does physical reasoning for engineering checks (robotics, aerospace) and knows when its answer should not be trusted.

KnowWhen-Phys is a model with open weights and under 10B parameters, fine tuned with the Adaption platform. For a question about mechanics, dynamics or control it gives:

* a short reasoning trace,
* a numeric (or yes/no) answer,
* a confidence from 0 to 100,
* the answer "unpredictable" when the system is chaotic or the horizon is too long to forecast.

I am also releasing KnowWhen-Phys-Bench, a benchmark generated from simulators with exact ground truth, so it cannot be in any pretraining corpus.

## Status

Work in progress. The benchmark design is in docs/BENCHMARK.md.

## Output format

    <short reasoning paragraph>
    {"answer": <number|"yes"|"no"|"unpredictable">, "units": "...", "confidence": 0-100}

## Setup

    uv venv --python 3.12 ~/.venvs/knowwhen-phys
    uv pip install -r requirements.txt --python ~/.venvs/knowwhen-phys/bin/python
    cp .env.example .env   # then fill in your keys

## Layout

    src/sims/    simulators
    src/gen/     question and data generator
    src/eval/    scorer and benchmark harness
    scripts/     Adaption pipeline and checks
    bench/       test manifest
    docs/        notes, rules, experiment log

## Results

No results yet. I will only report numbers I have measured.

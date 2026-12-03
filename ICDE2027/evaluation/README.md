# Evaluation code

This directory contains the prompts, scoring code, and model runners for DataAmbigBench.

- `four_settings/`: code for Detection, Condition-Given, Hinted E2E, and E2E-open.
- `multimodel/`: batch runner for SEC, AmbigDocs, OpinionQA, Online Retail II, USC, SF311, and NYC311 Geography.
- `tatqa/`: the TAT-QA runner for five configured models.
- `resume/`: tools for resuming interrupted runs.
- `subset_specific/`: dataset-specific scoring and diagnostics.

The released eight-subset inputs are in [../data/](../data/). The reported scores are in [../results/](../results/). The seven-subset batch runner and the TAT-QA runner have separate entry points and configurations.

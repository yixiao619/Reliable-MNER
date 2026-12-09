# Reliable Multimodal NER via Score-Drift Calibration

Research code associated with the WWW manuscript *Reliable Multimodal NER via Score-Drift Calibration*. The code studies entity-level uncertainty from CRF top-K sequences, decoder reachability, conformal calibration, score drift, and visual-response analysis for multimodal named entity recognition.

## Contents

- `cp/`: decoding, uncertainty scores, calibration, visual-response analysis, and unit tests.
- `analysis/`: reliability, reachability, score-drift, and selective-prediction audits.
- `UMT/` and `HVPNeT/`: local backbone implementations used by the experiments. See their original READMEs for attribution and backbone-specific setup.

## Data and running the code

The Twitter-2015/2017 datasets, images, pretrained models, checkpoints, intermediate caches, and generated results are not included. Obtain them separately from the respective dataset and backbone providers, subject to their terms. Some scripts contain paths from the original research environment; update those paths and check each script's arguments before running. The backbone READMEs describe their original distributions, so references there to bundled data or logs do not apply to this repository.

The scripts use Python and, depending on the analysis, packages including NumPy, PyTorch, torchvision, and other backbone-specific dependencies. See `HVPNeT/requirements.txt` and the backbone READMEs; a fully pinned environment is not yet provided. Run the available unit tests from the repository root with `python -m pytest cp/tests` after installing the required dependencies.

This release preserves the research scripts and has not yet been verified as an end-to-end reproduction from a clean environment.

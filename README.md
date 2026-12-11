# NeuroFed-XAI

## Explainable and Uncertainty-Aware Federated Learning for Brain Tumour MRI Classification: Leakage-Aware Evaluation and External Generalization

NeuroFed-XAI is a research framework for brain tumour MRI classification that integrates lightweight federated deep learning, confidence calibration, uncertainty-aware prediction deferral and explainable artificial intelligence.

The framework investigates the performance and reliability of federated learning under simulated non-IID data distributions, leakage-aware evaluation and external dataset shift.

## Research Contributions

- Lightweight brain tumour MRI classification using MobileNetV3-Small.
- Comparative evaluation of centralized learning, FedAvg and FedProx across three random seeds.
- Leakage-aware dataset partitioning and external image-overlap screening.
- Confidence calibration using temperature scaling.
- Uncertainty-aware prediction deferral under internal and external evaluation.
- Grad-CAM spatial alignment and perturbation-based faithfulness evaluation.
- Lightweight TensorFlow Lite model conversion and a mobile-accessible research prototype.

## Repository Structure

| Directory or File | Description |
|---|---|
| configs/ | Experimental configuration files |
| docs/ | Supporting research and reproducibility documentation |
| results/ | Aggregated experimental results and publication tables |
| scripts/ | Metric verification and reproduction scripts |
| src/ | Organized research source code |
| requirements-metrics.txt | Metric reproduction dependencies |
| SHA256SUMS.txt | File integrity verification records |
| CITATION.cff | Software citation information |
| LICENSE | MIT software licence |

## Principal Experimental Results

The centralized and federated models were evaluated using a frozen internal test dataset and an overlap-screened external dataset.

| Learning Approach | Internal Macro-F1 | External Macro-F1 |
|---|---:|---:|
| Centralized | 0.9729 | 0.7214 |
| FedAvg | 0.9603 | 0.7327 |
| FedProx | 0.9588 | 0.7264 |

The reported values represent mean performance across three random seeds. External results correspond to the primary overlap-screened cohort of 3,079 MRI images.

The findings demonstrate substantial performance degradation under external dataset shift, highlighting the importance of evaluating model reliability beyond internal test performance.

## Installation

Install the dependencies required for metric reproduction:

```bash
pip install -r requirements-metrics.txt
```

## Reproducibility

Nine trained model checkpoints were successfully restored during a prior smoke test. Additionally, 36 numerical verification checks were successfully reproduced using saved experimental prediction records.

With authorized prediction files organized into internal/ and external/ subdirectories, the metric reproduction script can be executed using:

```bash
python scripts/reproduce_metrics.py --predictions PATH
```

Replace PATH with the directory containing the authorized prediction records.

Full end-to-end training portability has not been independently established. The successful numerical verification checks should not be interpreted as independent reproduction of the complete training pipeline.

## Dataset Availability

The study utilized publicly available brain MRI datasets obtained from Kaggle, BraTS and Figshare.

External evaluation was conducted using BDNeuro-MRI Version 7:

https://doi.org/10.17632/zwr4ntf94j.7

The original MRI datasets remain available through their respective repositories, subject to applicable access conditions and licensing requirements.

Raw MRI images, individual prediction records, trained model weights, dataset manifests, application files and publication figures are not distributed in this repository.

## Research Limitations

- Federated learning clients were simulated rather than deployed across independent clinical institutions.
- Complete patient-level independence could not be established for all source datasets.
- External overlap screening reduces detectable image overlap but cannot guarantee complete dataset independence.
- Confidence calibration and prediction deferral showed reduced reliability under external dataset shift.
- Grad-CAM explanations do not necessarily provide accurate tumour localization or clinically valid reasoning.
- Mobile model inference latency was evaluated on a host CPU rather than directly on a physical smartphone.
- Formal privacy guarantees and clinical effectiveness were not established.

## Citation

Researchers using this software should cite the repository using the information provided in CITATION.cff.

Associated journal publication details will be added when available.

## Licence

The original research software is licensed under the MIT License, as specified in LICENSE.

Third-party datasets and dependencies remain subject to their respective licences and terms of use.

## Disclaimer

NeuroFed-XAI is intended for academic research and experimental evaluation only. It has not been clinically validated and must not be used as a substitute for professional medical diagnosis or clinical decision-making.

## Release Status

Initial research software release candidate (v0.1.0).

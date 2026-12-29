# Drift Detection on Deep Embeddings

Experiments in detecting, classifying and explaining data drift using the embeddings of a pretrained neural network. The approach is inspired by [DriftLens](https://github.com/grecosalvatore/drift-lens).

The project adds controlled synthetic drift to an image stream (CIFAR-10 by default), extracts ResNet embeddings, and measures how far each class moves from a reference baseline over time.

> **Status: research prototype.** Drift scores rise clearly when drift is introduced, but the detection threshold and the pattern classifier are not yet reliable. See [Results](#results) and [Known limitations](#known-limitations).

![Drift score over time with sudden drift introduced at sample 500](results/phase1_20260304_201031/sudden_drift.png)

*Sudden drift introduced at sample 500. The score jumps from about 0.19 to 0.35.*

## How it works

```mermaid
flowchart LR
    A[Training images] --> B[ResNet18 embeddings]
    B --> C[Baseline class centroids<br/>and threshold]
    D[Test images] --> E[Synthetic drift]
    E --> F[ResNet18 embeddings]
    F --> G[Sliding windows]
    C --> H[Drift score per window]
    G --> H
    H --> I[Pattern classification]
    H --> J[Explanation dashboard]
```

1. **Baseline.** Embeddings of 5,000 training images give one centroid (average embedding) per class, plus a drift threshold.
2. **Stream.** The test set is read in order through a sliding window of 200 samples with a stride of 10.
3. **Score.** Each window's class centroids are compared with the baseline. The score is 50% cosine distance and 50% normalised Euclidean distance, averaged over classes.
4. **Decision.** A window is flagged as drift when its score exceeds the threshold.

Centroids are computed from the ground-truth labels, so the stream must be labelled.

## Drift types

Drift is simulated by adding Gaussian noise and rotating the images. Labels do not change, so this is **covariate shift** rather than concept drift.

| Type | Behaviour | Main parameters |
|---|---|---|
| Sudden | Jumps to a fixed severity at one point | `change_point`, `severity` |
| Incremental | Grows linearly, capped at 0.9 | `start_point`, `speed` |
| Periodic | Rises and falls as a sine wave | `period`, `amplitude` |

## Experiments

| Phase | What it does | Main outputs |
|---|---|---|
| 1. Detection | Scores a clean stream and one stream per drift type | Score plots, `results_summary.json` |
| 2. Pattern analysis | Tries to identify the drift type across 12 settings | Confusion matrix, `pattern_analysis_results.json` |
| 3. Explanation | Reports the most affected classes and severity for sudden drift | Dashboard, `explanation.txt` |

## Getting started

The project was developed with Python 3.10 on Windows and runs on a CPU.

```bash
git clone <repository-url>
cd <repository-folder>

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

pip install -r requirements.txt
```

Run all phases, or just one:

```bash
python main.py
python main.py --phase 1        # 1, 2, 3 or all
```

The first run downloads CIFAR-10 (about 170 MB) and the pretrained ResNet weights. Each run saves its plots, metrics and a copy of the configuration in `results/phase<N>_<timestamp>/`.

## Configuration

Settings are in [`config.yaml`](config.yaml). The most useful ones are:

| Setting | Default | Description |
|---|---|---|
| `model.type` | `resnet18` | `resnet18` or `resnet50` |
| `driftlens.window_size` | `200` | Samples per window |
| `driftlens.stride` | `10` | Samples between windows |
| `driftlens.threshold_percentile` | `98` | Baseline percentile that feeds into the threshold |
| `data.drift.sudden.severity_levels` | `0.1` to `0.9` | Severities tested in phase 2 |
| `data.drift.incremental.speeds` | `0.001` to `0.05` | Speeds tested in phase 2 |
| `data.drift.periodic.periods` | `100, 250, 500` | Periods tested in phase 2 |

The drift settings for phases 1 and 3 are set in the experiment scripts.

## Results

These figures come from the saved runs of 4 March 2026, using CIFAR-10 and ResNet18.

### Phase 1: detection

The threshold was 0.092, with 981 windows per stream.

| Stream | Mean score | Min | Max | Windows flagged |
|---|---|---|---|---|
| Clean (no drift added) | 0.183 | 0.168 | 0.202 | 100% |
| Sudden (severity 0.7) | 0.345 | 0.181 | 0.370 | 100% |
| Incremental (speed 0.02) | 0.347 | 0.181 | 0.377 | 100% |
| Periodic (period 200) | 0.342 | 0.328 | 0.358 | 100% |

Mean scores on the drifted streams are nearly double the clean score, so the score does respond to drift. However, the clean stream is also flagged in every window. **The current threshold therefore cannot separate clean data from drifted data.**

### Phase 2: pattern classification

Accuracy was **25% (3 of 12)**. The classifier labelled every case as periodic, so only the three truly periodic cases were correct.

### Phase 3: explanation

For sudden drift, the most affected classes in the report were automobile (0.405), truck (0.391) and ship (0.365).

![Explanation dashboard with drift scores, a per-class heatmap and the most affected classes](results/phase3_20260304_201948/explanation_dashboard.png)

## Known limitations

- **False alarms on clean data.** One likely cause is that the baseline uses augmented training images (random crops and flips), while the test stream is not augmented.
- **Severity has little effect on the score.** Mean scores only range from 0.337 to 0.352 for sudden severities of 0.1 to 0.9. A likely cause is that the generator clips images to `[0, 1]` after they have been normalised, which removes information at any severity above zero.
- **The pattern classifier always predicts periodic.** Its periodicity score reaches its maximum too easily.
- **This is not a full DriftLens reproduction.** The saved results use the custom centroid-based detector, not the Fréchet distance used by DriftLens. The `distance_metric` setting currently has no effect.
- **Some options are incomplete.** The `--config` flag is accepted but ignored. MNIST and Fashion-MNIST have loaders, but their single-channel images do not fit the three-channel ResNet input.

## Roadmap

- [ ] Build the baseline from non-augmented data and recalibrate the threshold on held-out clean data
- [ ] Apply synthetic drift before normalisation
- [ ] Rework the periodicity score and re-evaluate pattern classification
- [ ] Add the Fréchet distance and compare it with the current score
- [ ] Extend the pipeline to text, using a transformer-based sentiment model

## Project structure

```text
├── main.py                          # Command-line entry point
├── config.yaml                      # Experiment settings
├── requirements.txt
├── data/
│   ├── data_loader.py               # Dataset loading and splits
│   └── synthetic_drift_generator.py # Sudden, incremental and periodic drift
├── models/
│   └── feature_extractor.py         # ResNet embeddings
├── detection/
│   └── driftlens_adapter.py         # Baseline, threshold and drift scoring
├── analysis/
│   ├── drift_patterns.py            # Drift pattern classification
│   └── explanation_module.py        # Text explanations and severity
├── experiments/                     # One script per phase
├── visualization/
│   └── plots.py                     # Plots and dashboard
└── results/                         # Saved outputs
```

## Acknowledgements

- [DriftLens](https://github.com/grecosalvatore/drift-lens), the unsupervised drift detection framework that inspired this project
- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton

## License

Released under the [MIT License](LICENSE).

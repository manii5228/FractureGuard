# FractureGuard

FractureGuard is a university research prototype for detecting possible fractures in pediatric wrist X-rays. It processes frontal and lateral views on a CPU, marks candidate fracture regions, and combines the two views into a study-level suggestion. A reviewer checks the images, writes the findings, and signs and releases a PDF report.

Use de-identified images for research and demonstrations. The prototype is for coursework and research use.

## Run the website locally

Use Python 3.11. The repository includes the frozen model and triage policy. The worker checks both file hashes before inference. [FP32 model](reports/models/m6/yolo26n_fp32.onnx) · [Triage policy](reports/predictions/m4/m4_frozen_triage_policy.json)

Run the following commands in PowerShell from the project folder.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[web,ml]"
python -m fractureguard.web migrate --noinput
python -m fractureguard.web bootstrap_admin operator
```

Start the worker and the web server in separate terminals with the project environment active.

```powershell
python -m fractureguard.web runworker
```

```powershell
python -m fractureguard.web serve --port 8765
```

Open the local site and sign in with the administrator account. The walkthrough covers invitations, paired uploads, reviewer sign-off, and PDF release. [Local site](http://127.0.0.1:8765) · [Website walkthrough](reports/M7_VERIFICATION.md)

## Run the tests

Install the test extras, then run the research suite and the synthetic website tests from the same project environment.

```powershell
python -m pip install -e ".[dev]"
python -m pytest
python -m fractureguard.web check
python -m fractureguard.web test fractureguard.web --exclude-tag real_model --noinput
```

The walkthrough also covers browser verification, recording a demo, and testing the worker with local public images. [Verification guide](reports/M7_VERIFICATION.md)

## Data and training

| Dataset | Role |
| --- | --- |
| [GRAZPEDWRI-DX](https://doi.org/10.6084/m9.figshare.14825193.v2) | The project uses the public fracture annotations for training, validation, and internal testing. Patients are assigned to one split only. |
| [FracAtlas](https://doi.org/10.6084/m9.figshare.22363012) | Candidate for external testing. That evaluation is pending independent verification of wrist-compatible labels. |

Obtain the frozen cohort and labels from the project team and place them under `data/manifests`. The bundle builder checks for both files. Attach the resulting bundle and the original 16-bit GRAZPEDWRI-DX images separately in Kaggle. [Training data setup](data/README.md) · [Kaggle notebook](notebooks/kaggle_m2_training.ipynb)

```powershell
python scripts/build_kaggle_bundle.py
```

The [training runner](scripts/run_m2_pipeline.py) prepares the detector inputs and fine-tunes Ultralytics pretrained detectors. The notebook documents the experiment stages and how to resume.

## Reproduce the evaluation

The internal evaluation uses the local held-out cohort manifest and PyTorch checkpoint.
Use the inference script to export detections and the plotting script with the saved
evaluation outputs. Both scripts document their inputs with `--help`.
[Evaluation inference](scripts/run_m5_inference.py) · [Evaluation plots](scripts/plot_m5_results.py)

The CPU benchmark also uses local benchmark images and model variants. To rebuild the
INT8 variant from the published FP32 model, use the quantization script with the local
calibration inputs. [CPU benchmark](scripts/evaluate_m6_cpu.py) · [Quantization](scripts/quantize_m6.py)

## Measured results

| Measure | Internal evaluation |
| --- | ---: |
| Held-out studies | 826 |
| Study AUROC | 0.9793 |
| Accuracy among 771 definitive suggestions | 97.02% |
| Studies deferred as uncertain | 55 |
| Annotated fractures among 411 no-fracture suggestions | 20 |
| Median time for a paired study on the benchmark CPU | 97.6 ms |

The findings come from one dataset and one benchmark CPU. The website workflow was tested locally. Clinical use and external performance remain unevaluated.

## Project files

| Path | Contents |
| --- | --- |
| [src/fractureguard](src/fractureguard) | Research pipeline and Django application |
| [configs](configs), [scripts](scripts), [notebooks](notebooks) | Experiment settings, training, and browser tooling |
| [tests](tests) | Research test suite |
| [reports/M7_VERIFICATION.md](reports/M7_VERIFICATION.md) | Website setup and verification |
| [FRACTUREGUARD_WEBSITE_REQUIREMENTS.md](FRACTUREGUARD_WEBSITE_REQUIREMENTS.md) | Website scope and acceptance checks |

The local research workspace holds the original images, study manifests, evaluation exports,
PyTorch checkpoint, and INT8 model. It also holds the demo recording, manuscript, and LaTeX package.

See [LICENSE](LICENSE) for the code license and the dataset repositories for their terms.

# FractureGuard

FractureGuard is a university research prototype for detecting possible fractures in pediatric wrist X-rays. It processes frontal and lateral views on a CPU, marks candidate fracture regions, and combines the two views into a study-level suggestion. A reviewer checks the images, writes the findings, and signs and releases a PDF report.

Use de-identified images for research and demonstrations. The prototype is for coursework and research use.

## Run the website locally

Use Python 3.11. A full inference demo also needs the saved model and policy from the project team. Place them at these paths.

- `reports/models/m6/yolo26n_fp32.onnx`
- `reports/predictions/m4/m4_frozen_triage_policy.json`

The worker checks both file hashes before running inference. Use the following commands in PowerShell from the project folder.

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

## Test the website

Run the synthetic Django tests with the project environment active. These tests exercise the review and report workflow using generated fixtures.

```powershell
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
| [reports/M7_VERIFICATION.md](reports/M7_VERIFICATION.md) | Website setup and verification |
| [FRACTUREGUARD_WEBSITE_REQUIREMENTS.md](FRACTUREGUARD_WEBSITE_REQUIREMENTS.md) | Website scope and acceptance checks |

The local research workspace holds the original images, study manifests, evaluation exports,
and model artifacts. It also holds the demo recording, the manuscript, and the LaTeX package.

See [LICENSE](LICENSE) for the code license and the dataset repositories for their terms.

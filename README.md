# Homework 3 — DDPM on Histopathology images

From-scratch DDPM (Ho et al., 2020) trained on the Kaggle `rushilprajapati/data-final` Histopathology
collection (5,179 images) at 64×64, evaluated with PyTorch-Ignite IS/FID.

## Layout
| Path | What |
|---|---|
| `ddpm/model.py` | U-Net noise predictor (ResBlocks, time embedding, self-attention) |
| `ddpm/diffusion.py` | Linear β schedule, `q_sample`, `L_simple`, DDPM ancestral + DDIM samplers |
| `ddpm/data.py` | Loads/resizes the dataset to a cached tensor; flip/rot90 augmentation |
| `ddpm/train.py` | Training loop (AdamW, warm-up, EMA, bf16, checkpoint/resume, loss CSV) |
| `ddpm/sample.py` | Generates N images from the EMA weights |
| `ddpm/evaluate.py` | IS + FID with Ignite (`Engine` + `FID`/`InceptionScore`, as in the course-linked blog) |
| `ddpm/nn_check.py` | Nearest-neighbour memorization check |
| `ddpm/plot_loss.py`, `ddpm/make_figures.py` | Report figures |
| `report/main.tex` | NeurIPS-format report (official `neurips_2025.sty` included; `pdflatex main.tex` twice) |
| `Homework_3_DGM_Gargeya_Parab.pdf` | Compiled report |
| `runs/ddpm64/` | Config, loss log, sample grids, `metrics.json`, `nn_check.json` (checkpoints and `samples.pt` are not committed because of their size; regenerate them with the commands below) |

## Reproduce
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe torch torchvision --torch-backend=auto
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
python -c "import kagglehub; kagglehub.dataset_download('rushilprajapati/data-final')"

python -m ddpm.train                                   # 60k steps, ~3.8 h on an RTX 5060 Laptop
python -m ddpm.sample --sampler ddpm                   # 1000-step ancestral, 5179 images
python -m ddpm.sample --sampler ddim --steps 100
python -m ddpm.evaluate --reference                    # real-vs-real baseline
python -m ddpm.evaluate --fake runs/ddpm64/samples_ddpm1000/samples.pt
python -m ddpm.evaluate --fake runs/ddpm64/samples_ddim100/samples.pt
python -m ddpm.nn_check
python -m ddpm.plot_loss && python -m ddpm.make_figures
```

## Results (5,179 samples vs 5,179 real, 64×64)
| | IS ↑ | FID ↓ (n=5179) | FID ↓ (matched n=2589) |
|---|---|---|---|
| Real data | 3.01 | — | 9.1 (half vs half) |
| DDPM, 1000 steps | 2.81 | 9.4 | 13.3 |
| DDIM, 100 steps | 2.55 | 21.6 | 24.9 |

FID uses Ignite's 2048-d Inception pool features. Ignite's default `FID()` uses the 1000-d softmax
output instead, which gives values about 1000× smaller; those are also saved in `metrics.json`
(`fid_softmax1000`).

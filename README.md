# Explainable Deepfake Detection

Adapting **M2F2-Det** (CVPR 2025), a CLIP + DenseNet-121 + LLaVA detector that explains its verdicts in natural language, to AI-generated faces.
The released model was trained on face-forensics data and labels diffusion-generated faces as real. This project diagnoses why, retrains the detector on diffusion faces, and adds Grad-CAM visualisations.
It also includes a separate, tested implementation of three other detectors (CIFAKENet, AIDE, ZED).

*Machine Learning II project, MSc in Applied AI, Mondragon Unibertsitatea, February-March 2026. Team of two.*

## The problem

M2F2-Det classifies a face as real or fake with a CLIP image encoder, a DenseNet-121 deepfake encoder and a bridge adapter, and a LLaVA-7B language model explains the verdict. The released checkpoint is trained on face-manipulation data (GAN-based face swaps, FaceForensics++ style). In our manual tests, fully AI-generated faces from a diffusion model were classified as **real**, with high confidence.

## What this repository adds

| Contribution | Where |
|--------------|-------|
| Command-line inference on a single image | [`infer_single_image.py`](infer_single_image.py) |
| End-to-end Colab notebook (detection and explanation) | [`M2F2_Det_Colab.ipynb`](M2F2_Det_Colab.ipynb) |
| Fine-tuning scripts: Stage 1 detector, Stage 2/3 language-model stages, dataset preparation, DD-VQA-style data generation, evaluation | [`finetune_aigen/`](finetune_aigen/), design notes in [`PLAN_AIGEN_FINETUNE.md`](PLAN_AIGEN_FINETUNE.md) |
| Fine-tuning runs, per-branch diagnosis, retraining with diffusion faces, Grad-CAM on the DenseNet branch (cell 20) | [`M2F2_Det_Finetune_AIGen.ipynb`](M2F2_Det_Finetune_AIGen.ipynb) (outputs cleared) |
| Three more detectors with unit tests and CI: CIFAKENet (CNN + Grad-CAM), AIDE (frequency patches + CLIP), ZED (zero-shot, entropy-based) | [`3models_clean/aigi_detection/`](3models_clean/aigi_detection/) |

Everything else is the original M2F2-Det code, kept with its history (see [Credits](#credits-and-license)).

## Results and how to read them

| Step | Result | Context |
|------|--------|---------|
| First fine-tuning (Stage 1) | 99.7 % validation accuracy at epoch 10 | Real vs GAN/face-swap faces from `saakshigupta/gradcam-fake-real-faces-xception-chunked`. Test set of 1,000 images: 99.9 % accuracy. |
| Diagnosis | Both the CLIP and the DenseNet branch vote "real" on diffusion faces | Manual tests with a few images; no systematic evaluation. |
| Retraining with diffusion faces | 100 % validation accuracy from epoch 2 | 4,500 Stable Diffusion 1.5 / 2.1 / SDXL faces ([tobecwb/stable-diffusion-face-dataset](https://github.com/tobecwb/stable-diffusion-face-dataset), CC BY 4.0) against the same number of real faces. |

Limits you should keep in mind:

- The 100 % comes from a validation split of the same dataset used for training. It most likely reflects overfitting to that generator family and says little about unseen generators.
- No other generator (Grok, DALL-E, Midjourney, Flux...) was evaluated in a controlled way, so no claim is made about them.
- The numbers above were logged in the Colab runs. The notebook outputs were cleared before publishing because they contained face images, so they are not reproduced in this repository.
- The results in `3models_clean/aigi_detection/results/` come from a CPU smoke test with 100 images. They are near chance level and are **not** a comparison of CIFAKENet, AIDE and ZED.
- The language-model stages (2 and 3) are provided as scripts, but their explanations were not evaluated after retraining.

## Technical decisions

- **Keep CLIP frozen, train the rest of the detector.** The Stage 1 fine-tuning warm-starts from the released DenseNet-121 checkpoint, freezes the CLIP encoders, and trains the DenseNet-121 backbone, the bridge adapter and the classification head with a low learning rate. CLIP is large (ViT-L/14), already pretrained, and does not fit well with small Colab GPUs when fully trained. The artifacts that were missing are low-level, so the branch that sees them is the one that needs to change.
- **Diagnose by branch before retraining.** The model fuses CLIP scores, CLIP features and DenseNet features. Reading each branch's vote separately showed that both said "real" on diffusion faces. That pointed to a training-domain gap, not a bug in one component, and justified adding data instead of changing the architecture.
- **Stable Diffusion faces, CC BY 4.0.** The dataset covers three Stable Diffusion versions (1.5, 2.1, SDXL), is small enough for Colab, and has a license that allows reuse with attribution.
- **Grad-CAM on the DenseNet branch.** The language model explains in words, but its text can sound convincing and still be wrong. Grad-CAM on `denseblock4` shows which image regions drive the detector itself, a check that does not depend on the language model.
- **Honest evaluation notes.** A perfect validation score and a 100-image smoke test are reported as such, and not as evidence of generalisation.

## Installation and usage

M2F2-Det needs a CUDA GPU for the language model. The Colab notebooks are the simplest way to reproduce the experiments.

1. Get the released checkpoint and the FaceForensics++ / DD-VQA data from the [original repository](https://github.com/CHELSEA234/M2F2_Det). The DD-VQA face images are not included here.
2. Set up the environment following the [original instructions](docs/UPSTREAM_README.md) (based on LLaVA-v1.5). The `environment.yml` and `pyproject.toml` at the root come from the original project and pin a Linux/CUDA stack; they were not re-verified here.
3. Classify one image:

```bash
python infer_single_image.py --image path/to/image.jpg
```

Run `python infer_single_image.py --help` for the weights, vision tower and device options.

### The three extra detectors (CPU is enough)

```bash
cd 3models_clean/aigi_detection
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest                      # unit tests, no model weights are downloaded
python -m experiments.run_all --config configs/default.yaml --smoke-test
```

The smoke test downloads the CIFAKE dataset and, for AIDE, the CLIP ViT-B/32 weights. The unit tests run in GitHub Actions on every push.

## Repository structure

```
infer_single_image.py        single-image inference
finetune_aigen/              Stage 1 and Stage 2/3 fine-tuning, data preparation, evaluation
M2F2_Det_Colab.ipynb         end-to-end notebook
M2F2_Det_Finetune_AIGen.ipynb  fine-tuning, diagnosis, retraining, Grad-CAM
PLAN_AIGEN_FINETUNE.md       design notes for the fine-tuning
3models_clean/aigi_detection/  CIFAKENet, AIDE, ZED with tests
llava/, scripts/, eval/, ...   original M2F2-Det code
docs/UPSTREAM_README.md      original README
```

## Credits and license

The model and most of the code come from:

> Xiao Guo, Xiufeng Song, Yue Zhang, Xiaohong Liu, Xiaoming Liu. *Rethinking Vision-Language Model in Face Forensics: Multi-Modal Interpretable Forged Face Detector.* CVPR 2025 (Oral). [arXiv:2503.20188](https://arxiv.org/abs/2503.20188) · [original repository](https://github.com/CHELSEA234/M2F2_Det)

The history of the original repository is preserved with its authors. Released under the MIT license, see [LICENSE](LICENSE). Datasets and checkpoints keep their own licenses.

# Explainable Deepfake Detection

An adaptation of **M2F2-Det** to detect, and explain, AI-generated face images, including images from diffusion models.

This is a university project for *Machine Learning II* (MSc, Mondragon Unibertsitatea), developed in February and March 2026 by a team of two. It builds on the original M2F2-Det code and adds a single-image inference script, a Colab notebook, fine-tuning scripts, a diagnosis of why the released model fails on diffusion images, Grad-CAM visualisations, and a separate benchmark of three other detectors.

## Credit and license

The model and most of the code come from the paper:

> Xiao Guo, Xiufeng Song, Yue Zhang, Xiaohong Liu, Xiaoming Liu. *Rethinking Vision-Language Model in Face Forensics: Multi-Modal Interpretable Forged Face Detector.* CVPR 2025 (Oral). [arXiv:2503.20188](https://arxiv.org/abs/2503.20188) · [original repository](https://github.com/CHELSEA234/M2F2_Det)

The full history of the original repository is preserved here, with its original authors. The code is released under the MIT license (see [LICENSE](LICENSE)); the original README is in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md). Datasets and pretrained checkpoints keep their own licenses; follow the original repository to obtain the FaceForensics++ and DD-VQA data and the released checkpoint. The DD-VQA face images are not included here.

## What M2F2-Det does

M2F2-Det combines a CLIP ViT-L/14 image encoder, a DenseNet-121 deepfake encoder and a bridge adapter to classify a face as real or fake, and connects them to a LLaVA-7B language model that explains the verdict in natural language. See the paper for the details.

## What this project adds

| Path | Contents |
|------|----------|
| `infer_single_image.py` | Classify one image with the M2F2-Det detector from the command line. |
| `M2F2_Det_Colab.ipynb` | Notebook that runs the full pipeline (detection and explanation) on Google Colab. |
| `finetune_aigen/` | Scripts to fine-tune for AI-generated images: `prepare_dataset.py`, `stage_1_finetune.py`, `stage_23_finetune.py`, `generate_ddvqa_data.py`, `evaluate.py`. Design notes in [PLAN_AIGEN_FINETUNE.md](PLAN_AIGEN_FINETUNE.md). |
| `M2F2_Det_Finetune_AIGen.ipynb` | Colab notebook with the fine-tuning runs, the diagnosis, the retraining, and Grad-CAM on the DenseNet branch (cell 20). Outputs are cleared in this repository. |
| `3models_clean/` | Separate implementations of three other detectors, CIFAKENet, AIDE and ZED, with tests. See [its README](3models_clean/aigi_detection/README.md). |

## Findings

1. **First fine-tuning (GAN faces).** The Stage 1 detector reached 99.7 % validation accuracy at epoch 10 on GAN-generated faces versus real faces.
2. **Failure on diffusion images.** In our manual tests with images from a diffusion model, this model classified them as real. Inspecting its internal signals showed that both the CLIP branch and the DenseNet branch voted "real", which is consistent with a domain mismatch: it had never seen diffusion artifacts.
3. **Retraining with diffusion faces.** We retrained using Stable Diffusion face images ([tobecwb/stable-diffusion-face-dataset](https://github.com/tobecwb/stable-diffusion-face-dataset), CC BY 4.0) together with real faces. Validation accuracy reached 100 %.

Please read these results with caution:

- The 100 % validation score comes from the same distribution as the training data, so it most likely reflects overfitting to that domain, not general detection of diffusion images.
- We did not benchmark other generators (for example Grok, DALL·E or Midjourney) in a controlled way, so no claim is made about them.
- The `3models_clean` results saved in the repository come from a smoke test on CPU with 100 images. They are close to chance level and are **not** a meaningful comparison between CIFAKENet, AIDE and ZED.

## Usage

Install the environment as in the [original instructions](docs/UPSTREAM_README.md) (PyTorch, LLaVA dependencies) and download the released M2F2-Det checkpoint. Then, for a single image:

```bash
python infer_single_image.py --image path/to/image.jpg
```

Run `python infer_single_image.py --help` for the weights, vision tower and device options. A GPU is required for the language model; the Colab notebooks are the easiest way to reproduce the experiments.

For the other detectors:

```bash
cd 3models_clean/aigi_detection
pip install -e ".[dev]"
python -m experiments.run_all --config configs/default.yaml --smoke-test
```

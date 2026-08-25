# LC-Attack

Official PyTorch implementation of **Layered Composition Attack (LC-Attack)**.
LC-Attack decomposes an image into ordered RGBA layers, independently optimizes
the RGB content of each layer, and uses multiple rebuilt images to improve
adversarial transferability.

## Environment

The reported classifier results use Python 3.11.9, PyTorch 2.11.0,
TorchVision 0.26.0, and timm 1.0.26.

```bash
pip install torch==2.11.0 torchvision==0.26.0 timm==1.0.26 numpy pillow
pip install "transformers>=4.51.3" python-pptx psd-tools
pip install git+https://github.com/huggingface/diffusers
```

## Data

`data/clean` and `data/adversarial/resnet50` contain 1,000 paired PNG images
named from `1.png` to `1000.png`. Labels are stored in `data/labels.csv`.
The bundled adversarial images are the precomputed Res-50 evaluation set from
the experimental export and are provided for evaluation. New examples under
the current paper settings can be generated with the commands below.

## Evaluation

Evaluate the bundled Res-50 adversarial examples on all normally trained models
in Table 1:

```bash
python evaluate.py --device cuda:0
```

The released images give the following untargeted attack success rates (ASRs):

| Res-50* | Dense-121 | ResNeXt-50 | RegNet-Y | ViT-B | PiT-B | Visformer-S | Swin-T | Target Avg. |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 99.5 | 98.9 | 98.6 | 97.3 | 83.5 | 91.6 | 95.8 | 94.3 | 94.3 |

`*` denotes the white-box surrogate model. The evaluator also checks that all
image pairs satisfy the `16/255` perturbation budget.

## Attack

First, decompose the clean images into four ordered RGBA layers using
Qwen-Image-Layered:

```bash
python decompose.py --device cuda:0
```

Then generate adversarial examples on Res-50:

```bash
python generate.py --device cuda:0
```

The defaults reproduce the current paper settings: `L=4`, `N=20`, `M=20`,
`T=10`, `epsilon=16/255`, `alpha=epsilon/T`, `mu=1`, and random seed `0`.
Qwen layers are saved from bottom to top and are composed in the same order.

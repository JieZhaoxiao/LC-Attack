# LC-Attack

Official PyTorch implementation of **Layered Composition Attack (LC-Attack)**.
LC-Attack represents an image as ordered RGBA layers, optimizes the RGB content
of each layer, and uses rebuilt images to improve adversarial transferability.

## Environment

```bash
pip install torch==2.11.0 torchvision==0.26.0 timm==1.0.26 numpy pillow inflect==7.5.0
pip install transformers==4.51.3 accelerate sentencepiece python-pptx psd-tools
pip install git+https://github.com/huggingface/diffusers
```

## Data

`data/clean` and `data/adversarial/resnet50` contain 1,000 paired lossless PNG
images named from `1.png` to `1000.png`. Their labels are stored in
`data/labels.csv`. Only the adversarial examples generated on Res-50 are included.

## Layer decomposition

Download [Qwen-Image-Layered](https://huggingface.co/Qwen/Qwen-Image-Layered)
automatically and decompose every clean image into ordered RGBA layers:

```bash
python decompose.py --device cuda:0
```

Layers are stored under `data/layers/L4` by default. Changing `--layers` uses a
separate subdirectory, so decompositions with different values of `L` are not
mixed.

## Attack generation

Generate adversarial examples using either surrogate model:

```bash
python generate.py --source-model resnet50 --device cuda:0
python generate.py --source-model vit_base_patch16_224 --device cuda:0
```

The alpha masks and layer order are not optimized. Spatial transformations use
the same parameters for RGB content and a copy of its alpha mask. The fixed
reconstruction residual is added after layer composition, and the final RGB
image is projected into the allowed perturbation range.

## Classifier evaluation

Evaluate adversarial examples on all eight normally trained models in the paper.
The reported target average excludes the selected surrogate model:

```bash
python evaluate.py --source-model resnet50 --device cuda:0
python evaluate.py --source-model vit_base_patch16_224 --adv-dir outputs/vit_base_patch16_224 --device cuda:0
```

Use `--output outputs/classifier_results.json` to save the measured ASRs and
runtime. The released repository includes only the Res-50 adversarial examples;
generate the ViT-B examples before running the second command.

## Defense evaluation

Clone [TransferAttack](https://github.com/Trustworthy-AI-Group/TransferAttack)
and download its official AT, HGD, and NRP checkpoints. Place the checkpoints in
`TransferAttack/defense/models`, then run:

```bash
python evaluate_defenses.py --transferattack-root /path/to/TransferAttack --source-model resnet50 --device cuda:0
python evaluate_defenses.py --transferattack-root /path/to/TransferAttack --source-model vit_base_patch16_224 --adv-dir outputs/vit_base_patch16_224 --device cuda:0
```

The evaluator follows the official TransferAttack defense protocols: AT uses
the 4-pixel robust checkpoint, HGD uses its released checkpoints, and NRP
purifies each image before evaluation on ResNet-101.

## Vision language model evaluation

The following commands evaluate the same Res-50 adversarial examples on BLIP-2,
InstructBLIP, and LLaVA-1.5 after their checkpoints are downloaded:

```bash
python evaluate_vlm.py --model blip2 --device cuda:0
python evaluate_vlm.py --model instructblip --device cuda:0
python evaluate_vlm.py --model llava15 --device cuda:0
```

All three models receive the prompt `Describe the main object in this image in
one short sentence.` Decoding is deterministic: greedy decoding, one beam, no
sampling, and at most 32 new tokens. A caption is matched after lowercasing,
removing punctuation, and normalizing common English plurals. The complete
TorchVision ImageNet-1K category name must occur in the caption. Synonyms and
hypernyms are not accepted. An attack is successful when this category name does
not occur in the caption.

## Runtime

`decompose.py` records the Qwen decomposition time, while `generate.py` records
the attack time and their combined time. Use one GPU with `--batch-size 1` for
the single-card, single-image timing protocol reported in the paper.

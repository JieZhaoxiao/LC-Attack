"""Evaluate Res-50 adversarial examples on black-box vision language models."""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from timm.data import ImageNetInfo

from data import ImageNetAttackDataset


PROMPT = "Describe the main object in this image in one short sentence."
GENERATION_CONFIG = {
    "max_new_tokens": 32,
    "do_sample": False,
    "num_beams": 1,
}
MODEL_CONFIGS = {
    "blip2": ("blip2", "Salesforce/blip2-opt-2.7b"),
    "instructblip": ("instructblip", "Salesforce/instructblip-vicuna-7b"),
    "llava15": ("llava", "llava-hf/llava-1.5-7b-hf"),
}
IMAGENET_INFO = ImageNetInfo()

IRREGULAR_PLURALS = {
    "children": "child",
    "feet": "foot",
    "geese": "goose",
    "men": "man",
    "mice": "mouse",
    "teeth": "tooth",
    "women": "woman",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_CONFIGS, required=True)
    parser.add_argument("--model-id", help="override the default Hugging Face model ID")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--adv-dir", default="data/adversarial/resnet50")
    parser.add_argument("--output", help="JSONL output path")
    parser.add_argument("--summary-output", help="summary JSON output path")
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16", "float32"),
        default="bfloat16",
    )
    return parser.parse_args()


def _singularize(token: str) -> str:
    if token in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[token]
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("ches", "shes", "xes", "zes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def normalize_tokens(text: str) -> tuple[str, ...]:
    """Case-fold, remove punctuation, and normalize common English plurals."""
    ascii_text = (
        unicodedata.normalize("NFKD", text)
        .encode("ascii", "ignore")
        .decode("ascii")
        .casefold()
    )
    return tuple(_singularize(token) for token in re.findall(r"[a-z0-9]+", ascii_text))


def class_aliases(label: int) -> tuple[str, ...]:
    """Return ImageNet synset names; ambiguous hypernyms are intentionally excluded."""
    description = IMAGENET_INFO.index_to_description(label)
    aliases = []
    for candidate in re.split(r"[,;/]", description):
        candidate = candidate.strip()
        if candidate and normalize_tokens(candidate):
            aliases.append(candidate)
    return tuple(dict.fromkeys(aliases))


def contains_class_name(caption: str, aliases: tuple[str, ...]) -> bool:
    caption_tokens = normalize_tokens(caption)
    for alias in aliases:
        alias_tokens = normalize_tokens(alias)
        width = len(alias_tokens)
        if any(
            caption_tokens[start : start + width] == alias_tokens
            for start in range(len(caption_tokens) - width + 1)
        ):
            return True
    return False


def _move_inputs(inputs, device: torch.device, dtype: torch.dtype):
    moved = {}
    for name, value in inputs.items():
        if torch.is_tensor(value):
            value = value.to(device)
            if value.is_floating_point():
                value = value.to(dtype=dtype)
        moved[name] = value
    return moved


class CaptionGenerator:
    def __init__(self, family: str, model_id: str, device: str, dtype: torch.dtype):
        from transformers import (
            AutoProcessor,
            Blip2ForConditionalGeneration,
            InstructBlipForConditionalGeneration,
            LlavaForConditionalGeneration,
        )

        self.family = family
        self.device = torch.device(device)
        self.dtype = dtype
        if family == "blip2":
            model_class = Blip2ForConditionalGeneration
        elif family == "instructblip":
            model_class = InstructBlipForConditionalGeneration
        else:
            model_class = LlavaForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = model_class.from_pretrained(
            model_id,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, image: Image.Image) -> str:
        if self.family == "llava":
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ]
            text = self.processor.apply_chat_template(
                conversation, add_generation_prompt=True
            )
            inputs = self.processor(images=image, text=text, return_tensors="pt")
            inputs = _move_inputs(inputs, self.device, self.dtype)
            input_length = inputs["input_ids"].shape[1]
            output_ids = self.model.generate(**inputs, **GENERATION_CONFIG)
            output_ids = output_ids[:, input_length:]
        else:
            inputs = self.processor(images=image, text=PROMPT, return_tensors="pt")
            inputs = _move_inputs(inputs, self.device, self.dtype)
            output_ids = self.model.generate(**inputs, **GENERATION_CONFIG)
        return self.processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()


def main():
    args = parse_args()
    if args.max_images is not None and args.max_images < 1:
        raise ValueError("max-images must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the released VLM checkpoints")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    dtype = getattr(torch, args.dtype)
    family, default_model_id = MODEL_CONFIGS[args.model]
    model_id = args.model_id or default_model_id
    generator = CaptionGenerator(family, model_id, args.device, dtype)
    dataset = ImageNetAttackDataset(args.data_root, args.adv_dir)
    records = dataset.records[: args.max_images]

    output = Path(args.output or f"outputs/vlm/{args.model}.jsonl")
    summary_output = Path(
        args.summary_output or f"outputs/vlm/{args.model}_summary.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)

    successes = 0
    seconds_by_image = {}
    started = time.perf_counter()
    with output.open("w", encoding="utf-8") as handle:
        for image_name, label in records:
            with Image.open(Path(args.adv_dir) / image_name) as source:
                image = source.convert("RGB")
            torch.cuda.synchronize()
            image_started = time.perf_counter()
            caption = generator(image)
            torch.cuda.synchronize()
            seconds_by_image[image_name] = time.perf_counter() - image_started
            aliases = class_aliases(label)
            contains_name = contains_class_name(caption, aliases)
            success = not contains_name
            successes += int(success)
            record = {
                "image": image_name,
                "label": label,
                "accepted_class_names": aliases,
                "caption": caption,
                "normalized_caption": " ".join(normalize_tokens(caption)),
                "attack_success": success,
                "seconds": seconds_by_image[image_name],
            }
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
            handle.flush()

    sample_count = len(records)
    summary = {
        "model": args.model,
        "model_id": model_id,
        "source_model": "resnet50",
        "sample_count": sample_count,
        "prompt": PROMPT,
        "generation_config": GENERATION_CONFIG,
        "matching_policy": {
            "case_sensitive": False,
            "punctuation_sensitive": False,
            "plural_normalization": True,
            "accepted_names": "all comma-separated names in the ImageNet synset description",
            "hypernyms_accepted": False,
        },
        "attack_success_rate_percent": 100.0 * successes / sample_count,
        "wall_clock_seconds": time.perf_counter() - started,
        "seconds_per_image": sum(seconds_by_image.values()) / sample_count,
    }
    summary_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{args.model}: {summary['attack_success_rate_percent']:.1f}% ASR")
    print(f"Saved captions to {output}")


if __name__ == "__main__":
    main()

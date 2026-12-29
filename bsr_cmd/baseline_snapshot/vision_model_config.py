"""Qwen / GLM 数据集图像描述流程的独立配置。"""

import argparse
import json
import os
import re
from pathlib import Path

if __package__:
    from .imagenet_subsets import (
        IMAGENET_SUBSETS, IMAGENET_SUBSET_SIZES, get_class_ids,
        get_class_names, normalize_split,
    )
else:
    from imagenet_subsets import (
        IMAGENET_SUBSETS, IMAGENET_SUBSET_SIZES, get_class_ids,
        get_class_names, normalize_split,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"


def load_env_file(path: str = ".env") -> bool:
    """加载 .env；没有安装 python-dotenv 时使用轻量回退解析器。"""
    try:
        from dotenv import load_dotenv
    except ImportError:
        env_path = Path(path)
        if not env_path.is_file():
            return False
        with env_path.open("r", encoding="utf-8-sig") as env_file:
            for raw_line in env_file:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].lstrip()
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip()
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                    continue
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                os.environ.setdefault(key, value)
        return True
    return bool(load_dotenv(path))


load_env_file(str(ENV_FILE))


class VisionModelConfig:
    """共享原有生成流程，只按供应商切换模型、端点和凭据。"""

    MODEL_NAME = "qwen3.8-flash"
    API_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    API_KEY_ENV = "DASHSCOPE_API_KEY"
    PROVIDERS = {
        "qwen": {
            "model": MODEL_NAME,
            "base_url": API_BASE_URL,
            "key_env": API_KEY_ENV,
        },
        "glm": {
            "model": "glm-4.6v-flashx",
            "base_url": "https://open.bigmodel.cn/api/paas/v4",
            "key_env": "ZHIPU_API_KEY",
        },
    }

    DATASET_CLASSES = {
        "cifar10": [
            "airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck",
        ],
        "cifar20": [
            "aquatic mammals", "fish", "flowers", "food containers",
            "fruit and vegetables", "household electrical devices",
            "household furniture", "insects", "large carnivores",
            "large man-made outdoor things", "large natural outdoor scenes",
            "large omnivores and herbivores", "medium-sized mammals",
            "non-insect invertebrates", "people", "reptiles",
            "small mammals", "trees", "vehicles 1", "vehicles 2",
        ],
        "stl10": [
            "airplane", "bird", "car", "cat", "deer",
            "dog", "horse", "monkey", "ship", "truck",
        ],
        "imagenet10": get_class_names("imagenet10"),
        "imagenet_dogs": get_class_names("imagenet_dogs"),
    }
    DATASET_CLASS_IDS = {
        "cifar10": list(DATASET_CLASSES["cifar10"]),
        "cifar20": list(DATASET_CLASSES["cifar20"]),
        "stl10": list(DATASET_CLASSES["stl10"]),
        "imagenet10": get_class_ids("imagenet10"),
        "imagenet_dogs": get_class_ids("imagenet_dogs"),
    }
    DATASET_SIZES = {
        "cifar10": {"train": 50000, "test": 10000},
        "cifar20": {"train": 50000, "test": 10000},
        "stl10": {"train": 5000, "test": 8000},
        "imagenet10": dict(IMAGENET_SUBSET_SIZES["imagenet10"]),
        "imagenet_dogs": dict(IMAGENET_SUBSET_SIZES["imagenet_dogs"]),
    }

    DATASET_PROMPT_RULES = {'cifar10': 'Dataset-specific rule for CIFAR-10: the source image is only 32 by 32 pixels and the '
                'taxonomy contains ten broad object classes. Prefer robust silhouette, body-plan, '
                'major-part, and coarse color-pattern evidence. Do not claim a breed, species, vehicle '
                'model, or functional subtype unless it is unmistakably visible at this resolution. '
                'Distinguish cat from dog and deer from horse by head shape, ears, muzzle, limb '
                'proportions, torso outline, and coat pattern; distinguish airplane, automobile, ship, '
                'and truck by their principal structural parts rather than scene context.',
     'cifar20': 'Dataset-specific rule for CIFAR-20: the target labels are the twenty coarse CIFAR-100 '
                'superclasses, not the one hundred fine classes. Choose exactly one candidate '
                'superclass and keep it explicit in the opening noun phrase. When a fine subtype is '
                "visibly supported, state it together with the superclass, for example 'an aquatic "
                "mammal, specifically a dolphin' or 'a vehicles 1 road vehicle, specifically a bus'; "
                'never replace the superclass with the subtype alone. Interpret vehicles 1 as bicycle, '
                'bus, motorcycle, pickup truck, or train, and vehicles 2 as lawn mower, rocket, '
                'streetcar, tank, or tractor. Infer the superclass from subject anatomy or '
                'construction, not from habitat, room type, surrounding objects, or other background '
                'context. Because the image is only 32 by 32 pixels, omit uncertain fine-taxonomic '
                'claims while retaining concrete visible intrinsic features.',
     'stl10': 'Dataset-specific rule for STL-10: identify one of the ten broad object classes from the '
              '96 by 96 image and use the additional resolution for concrete part shapes, color '
              'placement, texture, and proportions. Give special attention to the easily confused '
              'animal classes: separate monkey, cat, dog, deer, horse, and bird using facial '
              'structure, ears or beak, muzzle, limb proportions, hoof or paw structure when visible, '
              'torso outline, and coat or plumage pattern. For airplane, car, ship, and truck, rely on '
              'structural components and overall geometry. Do not infer the class from sky, road, '
              'water, vegetation, or people.',
     'imagenet10': 'Dataset-specific rule for ImageNet-10: the candidate names are the actual target '
                   'classes, so begin with exactly one candidate class rather than replacing it with a '
                   'broader synonym. Use the higher-resolution evidence to describe diagnostic parts, '
                   'material or surface texture, markings, and proportions. Explicitly distinguish '
                   'airliner from airship, container ship from the aircraft classes, sports car from '
                   'trailer truck, and Maltese dog from snow leopard using subject structure only. '
                   'Treat soccer ball and orange as objects identified by their own shape and surface, '
                   'not by the playing field, fruit setting, or nearby items.',
     'imagenet_dogs': 'Dataset-specific rule for ImageNet Dogs: every candidate is a fine-grained dog '
                      "breed. Begin with exactly one candidate breed name followed by the word 'dog' "
                      'when the candidate name does not already contain it. Prioritize breed-relevant '
                      'intrinsic morphology: skull and muzzle length, ear set and shape, eye region, '
                      'coat length and texture, color distribution and markings, neck and torso '
                      'proportions, limb build, and tail form when visible. Compare visually similar '
                      'candidate breeds using combinations of these traits rather than a single color. '
                      'Ignore collars, harnesses, grooming ornaments, handlers, pose, and setting. Do '
                      'not introduce a breed outside the supplied candidate list.'}

    COMMON_OUTPUT_RULES = (
        "Write exactly one fluent English sentence for visual clustering, beginning "
        "with the category phrase, using at most 70 words and one final period only. "
        "Do not use headings, field names, bullet points, or JSON. "
        "Report only concrete visible evidence and omit uncertain or invented details.\n"
    )

    DESCRIPTION_PROMPT = (
        "Silently inspect the complete image before choosing the subject. Select exactly "
        "one dataset-compatible broad category from the candidate list below using only "
        "visible evidence. Treat the object belonging to that category as the main subject; "
        "do not switch to a nearby person, rider, handler, cargo, accessory, or background "
        "object. If several candidate-category objects are visible, choose the visually "
        "dominant object that occupies the largest meaningful image area and defines the "
        "overall image, not a smaller animal or person seen through a window, riding on, "
        "standing beside, or interacting with it. Compare plausible categories using the "
        "subject's silhouette, diagnostic "
        "parts, and structural proportions, and reject a category contradicted by those "
        "features. If the image clearly supports a subtype, breed, species, or functional "
        "type, name it together with its broad category, for example 'Alaskan Malamute dog', "
        "'macaque monkey', 'sedan car', or 'cargo ship'; otherwise use only the broad "
        "category and never invent a fine-grained taxonomy. Then describe several concrete, "
        "localized, discriminative features of that same subject: color placement and "
        "markings, overall silhouette, named visible parts and their shapes, part-to-body "
        "proportions, and specific surface texture or material. Avoid vague standalone "
        "words such as large, smooth, fur, metal, or proportional. Exclude pose, action, "
        "temporary state, clothing, accessories, cargo, nearby objects, background, scenery, "
        "supporting surface, lighting, camera viewpoint, framing, image quality, text, and "
        "logos. Before "
        "answering, verify that every stated color, part, texture, material, and proportion "
        "belongs to that same chosen subject and delete every feature belonging to another "
        "object.\n"
        + COMMON_OUTPUT_RULES +
        "{dataset_specific_rules}\n"
        "Dataset-wide candidate broad categories: {candidate_categories}"
    )

    def __init__(self):
        args = self._parse_args()
        if args.split == "val" and args.dataset not in IMAGENET_SUBSETS:
            raise ValueError("--split val 仅适用于 ImageNet 子集；其他数据集请使用 test")

        self.DATASET = args.dataset
        self.REQUESTED_SPLIT = args.split
        self.SPLIT = normalize_split(args.dataset, args.split)
        self.DATA_ROOT = args.data_root
        self.OUTPUT_DIR = args.output_dir
        inferred_provider = (
            "glm" if args.model_name and args.model_name.lower().startswith("glm-")
            else "qwen"
        )
        self.PROVIDER = args.provider or inferred_provider
        provider = self.PROVIDERS[self.PROVIDER]
        self.MODEL_NAME = args.model_name or provider["model"]
        if self.PROVIDER == "glm":
            self.MODEL_NAME = self.MODEL_NAME.lower()
        self.API_BASE_URL = (args.api_base_url or provider["base_url"]).rstrip("/")
        self.API_KEY_ENV = args.api_key_env or provider["key_env"]
        self.API_KEY = os.environ.get(self.API_KEY_ENV, "").strip()
        if not self.API_KEY:
            raise ValueError(f"请在 {ENV_FILE} 中设置 {self.API_KEY_ENV}")

        full_size = self.DATASET_SIZES[self.DATASET][self.SPLIT]
        self.NUM_SAMPLES = args.num_samples if args.num_samples is not None else full_size
        self.CLASSES = self.DATASET_CLASSES[self.DATASET]
        self.CLASS_IDS = self.DATASET_CLASS_IDS[self.DATASET]

        self.BATCH_SIZE = args.batch_size
        self.NUM_WORKERS = args.num_workers
        self.MAX_WORKERS = args.max_workers
        self.MAX_TOKENS = args.max_tokens
        self.TEMPERATURE = args.temperature
        self.REQUEST_TIMEOUT = args.request_timeout
        self.MAX_RETRIES = args.max_retries
        self.CHECKPOINT_INTERVAL = args.checkpoint_interval
        self.MIN_IMAGE_EDGE = args.min_image_edge
        self.MAX_IMAGE_EDGE = args.max_image_edge
        self.JPEG_QUALITY = args.jpeg_quality
        self.ENABLE_THINKING = args.enable_thinking
        self.RESUME = args.resume
        self.PROMPT = args.prompt or self.DESCRIPTION_PROMPT.format(
            dataset_specific_rules=self.DATASET_PROMPT_RULES[self.DATASET],
            candidate_categories=json.dumps(self.CLASSES, ensure_ascii=False)
        )

        safe_model_name = self.MODEL_NAME.replace("/", "-").replace("\\", "-")
        self.OUTPUT_FILE = args.output_file or str(
            Path(self.OUTPUT_DIR)
            / f"{self.DATASET}_{safe_model_name}_descriptions.json"
        )

    def _parse_args(self):
        parser = argparse.ArgumentParser(
            description="使用 Qwen / GLM 视觉 API 生成高细粒度聚类描述"
        )
        parser.add_argument(
            "--dataset", default="cifar10", choices=list(self.DATASET_CLASSES)
        )
        parser.add_argument(
            "--split", default="test", choices=["train", "val", "test"],
            help="ImageNet 的 test 会规范化为 val",
        )
        parser.add_argument("--num_samples", type=int, default=None)
        parser.add_argument("--data_root", default="./data")
        parser.add_argument("--output_dir", default="./text_results")
        parser.add_argument("--output_file", default=None)
        parser.add_argument(
            "--provider", choices=list(self.PROVIDERS), default=None,
            help="默认使用 Qwen；GLM 模型名会自动选择智谱端点",
        )
        parser.add_argument("--model_name", default=None)
        parser.add_argument("--api_base_url", default=None)
        parser.add_argument("--api_key_env", default=None)
        parser.add_argument("--batch_size", type=int, default=32)
        parser.add_argument("--num_workers", type=int, default=4)
        parser.add_argument("--max_workers", type=int, default=8)
        parser.add_argument("--max_tokens", type=int, default=220)
        parser.add_argument("--temperature", type=float, default=0.2)
        parser.add_argument("--request_timeout", type=float, default=120.0)
        parser.add_argument("--max_retries", type=int, default=4)
        parser.add_argument("--checkpoint_interval", type=int, default=100)
        parser.add_argument("--min_image_edge", type=int, default=448)
        parser.add_argument("--max_image_edge", type=int, default=1024)
        parser.add_argument("--jpeg_quality", type=int, default=90)
        parser.add_argument("--prompt", default=None)
        parser.add_argument(
            "--enable_thinking", action=argparse.BooleanOptionalAction, default=False,
            help="是否启用混合思考模式（描述生成默认关闭）",
        )
        parser.add_argument(
            "--resume", action=argparse.BooleanOptionalAction, default=True,
            help="从已有输出文件继续处理未完成样本",
        )
        args = parser.parse_args()

        positive_fields = (
            "batch_size", "max_workers", "max_tokens", "request_timeout",
            "checkpoint_interval", "min_image_edge", "max_image_edge",
        )
        for field in positive_fields:
            if getattr(args, field) <= 0:
                parser.error(f"--{field} 必须大于 0")
        if args.num_workers < 0:
            parser.error("--num_workers 不能小于 0")
        if args.num_samples is not None and args.num_samples <= 0:
            parser.error("--num_samples 必须大于 0")
        if args.max_retries < 0:
            parser.error("--max_retries 不能小于 0")
        if not 0 <= args.temperature <= 2:
            parser.error("--temperature 必须在 0 到 2 之间")
        if not 1 <= args.jpeg_quality <= 100:
            parser.error("--jpeg_quality 必须在 1 到 100 之间")
        if args.min_image_edge > args.max_image_edge:
            parser.error("--min_image_edge 不能大于 --max_image_edge")
        return args

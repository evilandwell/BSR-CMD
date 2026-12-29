"""使用 Qwen / GLM 视觉模型为数据集图像生成高细粒度文本描述。"""

import base64
import hashlib
import io
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image
from tqdm import tqdm

if __package__:
    from .cifar20 import to_cifar20_label
    from .imagenet_subsets import (
        get_split_directory, validate_and_build_label_mapping, validate_sample_count,
    )
    from .vision_model_config import VisionModelConfig
else:
    from cifar20 import to_cifar20_label
    from imagenet_subsets import (
        get_split_directory, validate_and_build_label_mapping, validate_sample_count,
    )
    from vision_model_config import VisionModelConfig


class CoarseLabelDataset:
    """将 CIFAR-100 官方细标签转换为 CIFAR-20 粗标签。"""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, fine_label = self.base[index]
        return image, to_cifar20_label(fine_label)


class RemapLabelDataset:
    """把 ImageFolder 标签重排为项目约定的类别顺序。"""

    def __init__(self, base, mapping):
        self.base = base
        self.mapping = mapping

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, label = self.base[index]
        return image, self.mapping[label]




def load_dataset(config: VisionModelConfig):
    """加载一个受支持的数据集，返回 PIL 图像和整数标签。"""
    try:
        import torch
        import torchvision
    except ImportError as exc:
        raise ModuleNotFoundError(
            "缺少数据集依赖，请安装 requirements.txt 中的 torch 和 torchvision"
        ) from exc

    is_train = config.SPLIT == "train"
    if config.DATASET == "cifar20":
        base = torchvision.datasets.CIFAR100(
            root=config.DATA_ROOT, train=is_train, download=True
        )
        dataset = CoarseLabelDataset(base)
    elif config.DATASET in ("imagenet10", "imagenet_dogs"):
        data_dir = get_split_directory(
            config.DATA_ROOT, config.DATASET, config.SPLIT
        )
        if not os.path.isdir(data_dir):
            raise FileNotFoundError(
                f"找不到 {config.DATASET} 数据目录: {data_dir}，"
                f"请使用 data/{config.DATASET}/<train|val>/<WNID>/ 的目录结构"
            )
        base = torchvision.datasets.ImageFolder(root=data_dir)
        mapping = validate_and_build_label_mapping(
            config.DATASET, base.class_to_idx
        )
        validate_sample_count(config.DATASET, config.SPLIT, len(base))
        dataset = RemapLabelDataset(base, mapping)
    elif config.DATASET == "stl10":
        dataset = torchvision.datasets.STL10(
            root=config.DATA_ROOT,
            split="train" if is_train else "test",
            download=True,
        )
    elif config.DATASET == "cifar10":
        dataset = torchvision.datasets.CIFAR10(
            root=config.DATA_ROOT, train=is_train, download=True
        )
    else:
        raise ValueError(f"不支持的数据集: {config.DATASET}")

    sample_count = min(config.NUM_SAMPLES, len(dataset))
    return torch.utils.data.Subset(dataset, range(sample_count))


def collate_pil(batch):
    return [item[0] for item in batch], [int(item[1]) for item in batch]


def _resize_for_api(image: Image.Image, min_edge: int, max_edge: int) -> Image.Image:
    image = image.convert("RGB")
    width, height = image.size
    shortest = min(width, height)
    longest = max(width, height)
    if longest > max_edge:
        scale = max_edge / longest
    elif shortest < min_edge:
        scale = min(min_edge / shortest, max_edge / longest)
    else:
        return image
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def image_to_data_uri(image: Image.Image, config: VisionModelConfig) -> str:
    """缩放并编码 PIL 图像；低分辨率图像用 PNG 避免额外压缩损失。"""
    image = _resize_for_api(
        image, config.MIN_IMAGE_EDGE, config.MAX_IMAGE_EDGE
    )
    buffer = io.BytesIO()
    if max(image.size) <= 512:
        mime_type = "image/png"
        image.save(buffer, format="PNG", optimize=True)
    else:
        mime_type = "image/jpeg"
        image.save(
            buffer, format="JPEG", quality=config.JPEG_QUALITY, optimize=True
        )
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def is_content_filter_error(error) -> bool:
    """Only a provider's explicit HTTP 400 / 1301 is a moderation rejection."""
    if getattr(error, "status_code", None) != 400:
        return False
    body = getattr(error, "body", None)
    if not isinstance(body, dict):
        return False
    detail = body.get("error", body)
    return isinstance(detail, dict) and str(detail.get("code")) == "1301"


def failure_record(sample_id, error):
    """Persist bounded diagnostics, never raw SDK messages, inputs or credentials."""
    blocked = is_content_filter_error(error)
    return {"sample_id": sample_id, "reason": "content_filter_rejected" if blocked else "request_failed",
            "error_type": type(error).__name__, "http_status": getattr(error, "status_code", None),
            "error_code": "1301" if blocked else None}


class VisionModelClient:
    def __init__(self, config: VisionModelConfig):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ModuleNotFoundError(
                "缺少 API 客户端，请安装 openai（见 requirements.txt）"
            ) from exc
        self.config = config
        self.client = OpenAI(
            api_key=config.API_KEY,
            base_url=config.API_BASE_URL,
            timeout=config.REQUEST_TIMEOUT,
        )

    def _request_description(self, data_uri: str, prompt: str) -> str:
        if self.config.PROVIDER == "glm":
            # 智谱的 image_url 支持原始 Base64；复用相同图像字节。
            image_url = data_uri.split(",", 1)[1]
            extra_body = {
                "thinking": {
                    "type": "enabled" if self.config.ENABLE_THINKING else "disabled"
                }
            }
        else:
            image_url = data_uri
            extra_body = {"enable_thinking": self.config.ENABLE_THINKING}
        for attempt in range(self.config.MAX_RETRIES + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.config.MODEL_NAME,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": image_url},
                                },
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ],
                    temperature=self.config.TEMPERATURE,
                    max_tokens=self.config.MAX_TOKENS,
                    extra_body=extra_body,
                )
                content = response.choices[0].message.content
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("API 返回了空描述")
                return content.strip()
            except Exception as error:
                if is_content_filter_error(error):
                    # Do not repeat a policy-rejected request or try to bypass the filter.
                    raise
                if attempt >= self.config.MAX_RETRIES:
                    raise
                delay = min(30.0, (2 ** attempt) + random.random())
                time.sleep(delay)
        raise RuntimeError("不可达的重试状态")

    def describe(self, image: Image.Image) -> str:
        """只生成并保留原始视觉观察，不在这一阶段强制单句格式。"""
        data_uri = image_to_data_uri(image, self.config)
        return self._request_description(data_uri, self.config.PROMPT)


def generation_settings(config: VisionModelConfig) -> dict:
    """Identify description settings without storing API credentials."""
    return {
        "provider": config.PROVIDER,
        "model": config.MODEL_NAME,
        "api_base_url": config.API_BASE_URL,
        "prompt_sha256": hashlib.sha256(config.PROMPT.encode("utf8")).hexdigest(),
        "temperature": config.TEMPERATURE,
        "max_tokens": config.MAX_TOKENS,
        "enable_thinking": config.ENABLE_THINKING,
        "min_image_edge": config.MIN_IMAGE_EDGE,
        "max_image_edge": config.MAX_IMAGE_EDGE,
        "jpeg_quality": config.JPEG_QUALITY,
    }


def _build_output(config: VisionModelConfig, results: List[dict], failures=None) -> dict:
    """保留原始结果字段，并记录生成配置。"""
    ordered = sorted(results, key=lambda item: item["sample_id"])
    saved_fields = (
        "sample_id",
        "true_label",
        "true_label_index",
        "raw_output",
    )
    expected = getattr(config, "_expected_samples", config.NUM_SAMPLES)
    failure_rows = sorted(failures or [], key=lambda item: item["sample_id"])
    output = {
        "dataset": config.DATASET,
        "split": config.SPLIT,
        "num_samples": len(ordered),
        "expected_num_samples": expected,
        "generation_status": "complete" if len(ordered) == expected and not failure_rows else "incomplete",
        "generation_failures": failure_rows,
        "generation_config": generation_settings(config),
        "results": [
            {field: item[field] for field in saved_fields if field in item}
            for item in ordered
        ],
    }
    return output


def save_results(config: VisionModelConfig, results: List[dict], failures=None) -> None:
    """使用同目录临时文件原子保存，避免中断时损坏已有结果。"""
    output_path = Path(config.OUTPUT_FILE)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as output_file:
        json.dump(
            _build_output(config, results, failures), output_file,
            indent=2, ensure_ascii=False,
        )
    os.replace(temp_path, output_path)


def load_completed_results(config: VisionModelConfig) -> Dict[int, dict]:
    output_path = Path(config.OUTPUT_FILE)
    if not config.RESUME or not output_path.is_file():
        return {}
    with output_path.open("r", encoding="utf-8") as input_file:
        existing = json.load(input_file)
    if existing.get("dataset") != config.DATASET or existing.get("split") != config.SPLIT:
        raise ValueError("已有输出文件的数据集或划分与本次运行不一致")
    if existing.get("results") and existing.get("generation_config") != generation_settings(config):
        raise ValueError(
            "已有描述的模型、提示词或生成参数与本次配置不一致，或缺少配置记录；"
            "请用新的 --output_file 保存结果，避免混用旧缓存"
        )

    completed = {}
    for item in existing.get("results", []):
        if "sample_id" in item and str(item.get("raw_output", "")).strip():
            saved = {
                key: item[key]
                for key in ("sample_id", "true_label", "true_label_index", "raw_output")
                if key in item
            }
            completed[int(saved["sample_id"])] = saved
    return completed


def generate_descriptions(dataset, config: VisionModelConfig) -> List[dict]:
    try:
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise ModuleNotFoundError("缺少 torch 数据加载依赖") from exc

    existing = {
        sample_id: item
        for sample_id, item in load_completed_results(config).items()
        if 0 <= sample_id < len(dataset)
    }
    if existing:
        print(f"从已有文件恢复 {len(existing)} 条原始描述")

    config._expected_samples = len(dataset)
    recorded_failures = {}
    if config.RESUME and Path(config.OUTPUT_FILE).is_file():
        previous = json.loads(Path(config.OUTPUT_FILE).read_text(encoding="utf8"))
        recorded_failures = {int(item["sample_id"]): item for item in previous.get("generation_failures", [])
                             if 0 <= int(item["sample_id"]) < len(dataset) and int(item["sample_id"]) not in existing}

    vision_client = VisionModelClient(config)
    dataloader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        collate_fn=collate_pil,
    )
    results = dict(existing)
    pending_since_checkpoint = 0
    progress = tqdm(
        total=len(dataset),
        initial=min(len(existing), len(dataset)),
        desc=f"{config.MODEL_NAME}视觉描述",
    )

    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as executor:
        for batch_index, (images, labels) in enumerate(dataloader):
            batch_start = batch_index * config.BATCH_SIZE
            futures: Dict[object, Tuple[int, int]] = {}
            for offset, (image, label_index) in enumerate(zip(images, labels)):
                sample_id = batch_start + offset
                existing_item = results.get(sample_id, {})
                if str(existing_item.get("raw_output", "")).strip():
                    # 数据集标签仅用于最终评估，不发送给模型请求。
                    existing_item["true_label"] = config.CLASSES[label_index]
                    existing_item["true_label_index"] = label_index
                    continue
                future = executor.submit(vision_client.describe, image)
                futures[future] = (sample_id, label_index)

            failures = []
            rejected_in_batch = 0
            for future in as_completed(futures):
                sample_id, label_index = futures[future]
                try:
                    raw_output = future.result()
                except Exception as exc:
                    recorded_failures[sample_id] = failure_record(sample_id, exc)
                    if is_content_filter_error(exc):
                        rejected_in_batch += 1
                        progress.update(1)
                        progress.set_postfix(successful=len(results), rejected=sum(
                            item["reason"] == "content_filter_rejected" for item in recorded_failures.values()))
                        tqdm.write(f"[CONTENT_FILTER] sample_id={sample_id} | code=1301 | 已记录审核拒绝，继续其他图片")
                        continue
                    failures.append((sample_id, exc))
                    continue
                recorded_failures.pop(sample_id, None)
                results[sample_id] = {
                    "sample_id": sample_id,
                    "true_label": config.CLASSES[label_index],
                    "true_label_index": label_index,
                    "raw_output": raw_output,
                }
                pending_since_checkpoint += 1
                progress.update(1)
                progress.set_postfix(successful=len(results), rejected=sum(
                    item["reason"] == "content_filter_rejected" for item in recorded_failures.values()))

            if pending_since_checkpoint >= config.CHECKPOINT_INTERVAL or failures or rejected_in_batch:
                save_results(config, list(results.values()), list(recorded_failures.values()))
                pending_since_checkpoint = 0
            if failures:
                progress.close()
                sample_id, error = failures[0]
                raise RuntimeError(
                    f"样本 {sample_id} 在重试后仍调用失败；已保存成功结果，"
                    f"可使用默认 --resume 继续。原始错误: {error}"
                ) from error

    progress.close()
    final_results = list(results.values())
    save_results(config, final_results, list(recorded_failures.values()))
    if len(final_results) != len(dataset):
        print(
            f"处理结束：期望 {len(dataset)} 条结果，成功保存 {len(final_results)} 条，"
            f"审核拒绝 {sum(item['reason'] == 'content_filter_rejected' for item in recorded_failures.values())} 条；"
            "输出标记为 incomplete，不可直接用于完整数据集实验。"
        )
    return sorted(final_results, key=lambda item: item["sample_id"])


def main():
    config = VisionModelConfig()
    print("=" * 60)
    print("视觉模型高细粒度描述生成")
    print(f"数据集: {config.DATASET} ({config.SPLIT})")
    print(f"模型: {config.MODEL_NAME}")
    print(f"样本数: {config.NUM_SAMPLES} | API并发: {config.MAX_WORKERS}")
    print(f"思考模式: {'开启' if config.ENABLE_THINKING else '关闭'}")
    print(f"输出文件: {config.OUTPUT_FILE}")
    print("=" * 60)

    dataset = load_dataset(config)
    started_at = time.time()
    results = generate_descriptions(dataset, config)
    elapsed = time.time() - started_at
    complete = len(results) == len(dataset)
    print(f"{'完成' if complete else '处理结束（结果不完整）'}：{len(results)}/{len(dataset)} 条描述，耗时 {elapsed:.1f} 秒")
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())

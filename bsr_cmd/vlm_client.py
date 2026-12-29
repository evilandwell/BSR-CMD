"""VLM requests shared by semantic review and BVG."""

import base64
import io
import json
import random
import threading
import time
from pathlib import Path

from PIL import Image

from .model_provider import configure_client, request_content, thinking_options, provider_label
from .visual_evidence import load_evidence_image


def _image_data_uri(path, max_edge=768):
    image, _ = load_evidence_image(path)
    if max(image.size) > max_edge:
        scale = max_edge / max(image.size)
        image = image.resize(
            (max(1, round(image.width * scale)),
             max(1, round(image.height * scale))),
            Image.Resampling.LANCZOS,
        )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class ReviewClient:
    """Thread-local Qwen/GLM/Bailian DeepSeek client for semantic review."""

    def __init__(
        self,
        model=None,
        request_timeout=120.0,
        max_retries=2,
        validation_retries=2,
        max_tokens=900,
        provider=None,
    ):
        try:
            from dotenv import load_dotenv
        except ImportError as error:
            raise ImportError("需要安装 python-dotenv") from error
        load_dotenv(
            Path(__file__).resolve().parent.parent / ".env",
            override=False,
            encoding="utf-8-sig",
        )
        configure_client(self, model, provider)
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self.validation_retries = validation_retries
        self.max_tokens = max_tokens
        self._local = threading.local()

    def _client(self):
        client = getattr(self._local, "client", None)
        if client is None:
            from openai import OpenAI

            client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.request_timeout,
                max_retries=self.max_retries,
            )
            self._local.client = client
        return client

    def _call(self, system, content):
        last_error = None
        for attempt in range(self.validation_retries + 1):
            try:
                response = self._client().chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": request_content(self.provider, content)},
                    ],
                    temperature=0,
                    max_tokens=self.max_tokens,
                    response_format={"type": "json_object"},
                    extra_body=thinking_options(self.provider),
                )
                value = response.choices[0].message.content
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{provider_label(self)} 返回空响应")
                decoded = json.loads(value)
                if not isinstance(decoded, dict):
                    raise ValueError(f"{provider_label(self)} 响应不是JSON对象")
                return decoded
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
                last_error = error
                if attempt < self.validation_retries:
                    time.sleep(min(4.0, 0.5 * 2 ** attempt + random.random()))
        raise ValueError(
            f"{provider_label(self)}审查响应经过{self.validation_retries + 1}次仍无效: "
            f"{last_error}"
        ) from last_error

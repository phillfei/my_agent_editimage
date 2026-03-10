from __future__ import annotations

import time
from typing import List, Optional

from openai import OpenAI

from image_edit_agent.config import CONFIG


# 简单的全局级别节流控制：两次 VLM 调用之间至少间隔 N 秒
MIN_VLM_INTERVAL = 0.5
_last_vlm_call_ts: float = 0.0


class VLMClient:
    """
    封装对 ModelScope 上 Qwen VLM 的调用。
    """

    def __init__(self, model: Optional[str] = None) -> None:
        if CONFIG.modelscope.api_key is None:
            raise RuntimeError("MODELSCOPE_API_KEY 未配置，请在 config.py 中设置 MODELSCOPE_API_KEY。")

        self._client = OpenAI(
            base_url=f"{CONFIG.modelscope.base_url}/v1",
            api_key=CONFIG.modelscope.api_key,
        )
        self._model = model or CONFIG.modelscope.vlm_model

    def describe_image(self, image_url: str, prompt: str = "请详细描述这幅图像") -> str:
        """
        使用 VLM 对图像进行描述或分析。
        """
        global _last_vlm_call_ts

        now = time.monotonic()
        delta = now - _last_vlm_call_ts
        if delta < MIN_VLM_INTERVAL:
            time.sleep(MIN_VLM_INTERVAL - delta)

        messages: List[dict] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ]
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            stream=False,
        )

        _last_vlm_call_ts = time.monotonic()

        return response.choices[0].message.content or ""


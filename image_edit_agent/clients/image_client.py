from __future__ import annotations

import json
import time
from io import BytesIO
from pathlib import Path
from typing import List, Optional

import requests
from PIL import Image

from image_edit_agent.config import CONFIG


class ImageClient:
    """
    封装对 ModelScope 图像生成模型的调用。

    会按会话在本地输出目录下创建子目录：
    outputs/{session_id}/gen_xxx.jpg
    """

    def __init__(self, model: Optional[str] = None, output_dir: Optional[str] = None) -> None:
        if CONFIG.modelscope.api_key is None:
            raise RuntimeError("MODELSCOPE_API_KEY 未配置，请在 config.py 中设置。")

        self._base_url = CONFIG.modelscope.base_url.rstrip("/")
        self._api_key = CONFIG.modelscope.api_key
        self._model = model or CONFIG.modelscope.image_model
        # 使用配置中的输出目录，如果没有指定则使用默认值
        self._output_dir = Path(output_dir or CONFIG.paths.output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def _common_headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def generate_images(self, prompt: str, num_images: int = 1, session_id: Optional[str] = None) -> List[str]:
        """
        使用异步任务接口生成图像，返回本地保存的图像路径列表。

        如果提供 session_id，则图片会保存到 outputs/{session_id}/ 目录；
        否则仍然落到默认的 outputs/ 根目录。
        """
        response = requests.post(
            f"{self._base_url}/v1/images/generations",
            headers={**self._common_headers, "X-ModelScope-Async-Mode": "true"},
            data=json.dumps(
                {
                    "model": self._model,
                    "prompt": prompt,
                },
                ensure_ascii=False,
            ).encode("utf-8"),
        )
        response.raise_for_status()
        task_id = response.json()["task_id"]

        # 按会话创建独立的输出子目录：outputs/{session_id}/
        base_dir = self._output_dir
        if session_id:
            base_dir = base_dir / session_id
            base_dir.mkdir(parents=True, exist_ok=True)

        # 轮询异步任务状态：
        # - SUCCEED: 下载图片并返回；
        # - FAILED: 直接抛错；
        # - 其它（如 PENDING / PROCESSING）: 根据状态动态调整等待时间，PROCESSING 阶段适当加长间隔。
        while True:
            result = requests.get(
                f"{self._base_url}/v1/tasks/{task_id}",
                headers={**self._common_headers, "X-ModelScope-Task-Type": "image_generation"},
            )
            result.raise_for_status()
            data = result.json()

            status = data.get("task_status")
            if status == "SUCCEED":
                image_urls = data.get("output_images", [])[:num_images]
                saved_paths: List[str] = []
                for idx, url in enumerate(image_urls):
                    img_bytes = requests.get(url).content
                    image = Image.open(BytesIO(img_bytes))
                    out_path = base_dir / f"gen_{task_id}_{idx}.jpg"
                    image.save(out_path)
                    saved_paths.append(str(out_path))
                return saved_paths
            if status == "FAILED":
                raise RuntimeError("Image generation failed.")

            # 根据任务状态动态调整下一次轮询间隔：
            # - PROCESSING: 说明后端正在算图，可以适当加长等待时间，减少无效请求；
            # - 其它（如 PENDING）: 保持较短间隔，尽快进入 PROCESSING/SUCCEED。
            if status == "PROCESSING":
                time.sleep(15)
            else:
                time.sleep(5)


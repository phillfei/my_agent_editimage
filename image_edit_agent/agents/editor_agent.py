from __future__ import annotations

from pathlib import Path
from typing import List, Optional
import base64
import json
import mimetypes
import os

import requests
import dashscope
from dashscope import MultiModalConversation

from image_edit_agent.clients.llm_client import LLMClient
from image_edit_agent.logging_config import get_logger
from image_edit_agent.schemas import EditPlan
from image_edit_agent.config import CONFIG


logger = get_logger(__name__)

# 使用北京地域的 DashScope URL（如果你想用其他地域，可以改成对应的 URL）
# 这里直接对齐官方示例：'https://dashscope.aliyuncs.com/api/v1'
dashscope.base_http_api_url = "https://dashscope.aliyuncs.com/api/v1"


EDITOR_SYSTEM_PROMPT = """
你是一个结构编辑编译器。
根据用户的编辑指令，输出结构化编辑步骤，每步最终将映射为一次或多次 inpaint 操作。
输出 JSON，字段包括：
- steps: [
    {
      "op_type": "add_object" | "remove_object" | "modify_object" | "modify_background",
      "description": "该步编辑的自然语言说明（英文）",
      "target_objects": ["apple", "table"]
    }, ...
  ]
只输出 JSON。
"""

NEGATIVE_PROMPT_SYSTEM = """
你是一个图像编辑负向提示词与观察结果生成器 (negative prompt & observation generator)。
用户会给出：
- 原始目标描述（可选）；
- 本轮希望对图像做的编辑指令。

请输出一个 JSON，字段包括：
- negative_prompt: string   # 适合给图像编辑模型使用的英文 negative prompt
- observation: {
    "detected_objects": [
      {
        "id": int,
        "label": string,
        "bbox": [x_min, y_min, x_max, y_max],
        "matched_phrase": string,
        "matched_index": int,
        "attributes": [string, ...]
      },
      ...
    ],
    "issues": [
      {
        "type": string,
        "target_index": int,
        "target_phrase": string,
        "evidence": string,
        "region_bbox": [x_min, y_min, x_max, y_max]
      },
      ...
    ]
  }

要求：
- 严格输出一个合法的 JSON，不要任何多余解释或自然语言。
- bbox 中的坐标统一为 0-1 之间的小数。
"""

import json
import os
from dashscope import MultiModalConversation
import base64
import mimetypes
import dashscope
def _encode_image_to_data_url(file_path: Path) -> str:
    """
    将本地图片编码为 data:{mime_type};base64,{base64_data} 形式，
    供 DashScope MultiModalConversation 使用。
    """
    mime_type, _ = mimetypes.guess_type(str(file_path))
    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError(f"不支持或无法识别的图像格式: {file_path}")

    try:
        with open(file_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded_string}"
    except IOError as e:
        raise IOError(f"读取文件时出错: {file_path}, 错误: {str(e)}")

def encode_file(file_path):
    mime_type, _ = mimetypes.guess_type(file_path)
    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError("不支持或无法识别的图像格式")

    try:
        with open(file_path, "rb") as image_file:
            encoded_string = base64.b64encode(
                image_file.read()).decode('utf-8')
        return f"data:{mime_type};base64,{encoded_string}"
    except IOError as e:
        raise IOError(f"读取文件时出错: {file_path}, 错误: {str(e)}")
class EditorAgent:
    """
    Editor Agent：
    - plan(...)：将用户主动提出的编辑需求转化为 EditPlan（结构化步骤）；
    - apply_edit(...)：在“已有生成图片的会话”里，读取这些图片 + 文本编辑指令，
      调用 DashScope 的图像编辑/生成能力，产生新的图片并保存在本地，再供前端展示。

    注意：
    - apply_edit 只适合在第一次生成图片之后调用（即当前会话已有 last_generated_images）。
    - 编辑后的图片会保存在原始图片所在的会话子目录中，例如 outputs/{session_id}/edit_xxx.jpg。
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
    ) -> None:
        self._llm = llm_client or LLMClient()
        # 这里我们仍然优先从 CONFIG 里拿 editor_service.api_key，
        # 如果为空则退回环境变量 DASHSCOPE_API_KEY。
        self._api_key = CONFIG.editor_service.api_key
        if not (self._api_key or os.getenv("DASHSCOPE_API_KEY")):
            raise RuntimeError(
                "EditorAgent: 未找到 DashScope API Key，请在 config.py 的 DEFAULT_EDITOR_API_KEY "
                "或环境变量 DASHSCOPE_API_KEY 中配置。"
            )

    def _build_negative_prompt(
        self,
        edit_instruction: str,
        user_goal: Optional[str] = None,
    ) -> tuple[str, str]:
        """
        调用 LLM 生成：
        - negative_prompt: 传给图像编辑模型的英文负向提示词；
        - observation_json: 一个 JSON 字符串，包含 detected_objects / issues 等结构化观察结果。
        """
        if not edit_instruction:
            return " ", "{}"

        user_content = edit_instruction
        if user_goal:
            user_content = f"原始目标：{user_goal}\n编辑指令：{edit_instruction}"

        messages: List[dict] = [
            {"role": "system", "content": NEGATIVE_PROMPT_SYSTEM},
            {"role": "user", "content": user_content},
        ]
        # raw = self._llm.chat(messages) or ""
        raw_text, reasoning = self._llm.chat_with_reasoning(messages)
        text = raw_text.strip()
        if "```json" in text:
            start = text.find("```json") + 7
            end = text.find("```", start)
            if end != -1:
                text = text[start:end].strip()
        elif "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            if end != -1:
                text = text[start:end].strip()

        # 优先按 JSON 解析，拿到 negative_prompt 和 observation
        try:
            data = json.loads(text)
            negative_prompt = (data.get("negative_prompt") or "").strip() or " "
            observation = data.get("observation") or {}
            observation_json = json.dumps(observation, ensure_ascii=False)
            return negative_prompt, observation_json
        except Exception:
            # 解析失败时，raw 当作负向提示词，observation 为空对象
            neg = raw_text or " "
            return neg, "{}"

    def plan(self, edit_instruction: str) -> EditPlan:
        """
        只做“编辑计划编译”，不真正改图。
        """
        messages: List[dict] = [
            {"role": "system", "content": EDITOR_SYSTEM_PROMPT},
            {"role": "user", "content": edit_instruction},
        ]
        text = self._llm.chat(messages, stream=False)
        return EditPlan.model_validate_json(text)

    def apply_edit(
        self,
        current_images: List[str],
        edit_instruction: str,
        user_goal: Optional[str] = None,
        num_images: int = 1,
    ) -> List[str]:
        """
        仅在“第一次会话之后”调用：
        - 读取当前会话已经生成的图片列表 current_images（本地路径）；
        - 将这些图片的上下文 + 用户编辑指令组合成新的描述；
        - 先用 LLM 生成 negative_prompt；
        - 调用 DashScope MultiModalConversation 生成新的图片 URL；
        - 下载图片到本地（会话子目录），返回新图片的本地路径列表。
        """
        if not current_images:
            raise ValueError("EditorAgent.apply_edit 需要至少一张已有图片（第一次会话之后才能调用）。")

        first_path = Path(current_images[0])
        logger.info("EditorAgent.apply_edit using first_path=%s", first_path)

        # 1) 将本地图片编码为 data-url 形式
        image_data_url = encode_file(first_path)

        # 2.1) 先用 LLM 生成 negative_prompt 和 observation，帮助约束 DashScope 的编辑方向
        negative_prompt, observation_json = self._build_negative_prompt(
            edit_instruction=edit_instruction,
            user_goal=user_goal,
        )
        logger.info(
            "EditorAgent _build_negative_prompt output. edit_instruction=%s, user_goal=%s, negative_prompt=%s, observation=%s",
            edit_instruction,
            user_goal,
            negative_prompt,
            observation_json,
        )

        # 2) 组合文本描述（原始目标 + 本轮编辑指令 + 结构化 observation）
        if user_goal:
            base_desc = f"在这张图的基础上，遵循原始目标：{user_goal}，并进行如下编辑：{edit_instruction}"
        else:
            base_desc = f"在这张图的基础上进行如下编辑：{edit_instruction}"

        text_desc = (
            base_desc
            + "\n\n"
            + "下面是对当前图像的结构化观察结果（JSON）：\n"
            + observation_json
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {"image": image_data_url},
                    {"text": text_desc},
                ],
            }
        ]

        logger.info(
            "EditorAgent calling DashScope MultiModalConversation with text: %s, negative_prompt: %s",
            text_desc,
            negative_prompt,
        )

        # 3) 调用 DashScope MultiModalConversation
        #    调用方式整体参考官方示例，只是使用 data-url 图片，并带上 LLM 生成的 negative_prompt。
        response = MultiModalConversation.call(
            api_key=self._api_key,
            model="qwen-image-2.0-pro",
            messages=messages,
            stream=False,
            n=1,
            watermark=False,
            negative_prompt=' ',
            prompt_extend=True,
            size="512*512",
        )

        # 4) 解析 DashScope 返回的图片 URL 列表
        # if response.status_code != 200:
        #     logger.error(
        #         "DashScope image edit failed. status=%s, code=%s, message=%s",
        #         response.status_code,
        #         getattr(response, "code", None),
        #         getattr(response, "message", None),
        #     )
        #     raise RuntimeError(
        #         f"DashScope 图像编辑失败: status={response.status_code}, "
        #         f"code={getattr(response,'code',None)}, message={getattr(response,'message',None)}"
        #     )

        # response.output.choices[0].message.content 是一个列表，每个元素包含 {"image": "<url>"}
        contents = response.output.choices[0].message.content
        output_urls = [c["image"] for c in contents if "image" in c]

        if not output_urls:
            raise RuntimeError("EditorAgent: DashScope 服务未返回任何图片 URL。")

        # 5) 下载编辑后的图片并保存到本地，会话级子目录中
        saved_paths: List[str] = []
        from io import BytesIO
        from PIL import Image as PILImage

        # 使用原始图片所在目录作为当前会话的输出目录，例如：outputs/{session_id}/
        out_dir = first_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        for idx, url in enumerate(output_urls):
            img_bytes = requests.get(url).content
            image = PILImage.open(BytesIO(img_bytes))
            out_path = out_dir / f"edit_{idx}.jpg"
            image.save(out_path)
            saved_paths.append(str(out_path))

        logger.info("EditorAgent new edited images: %s", saved_paths)
        return saved_paths
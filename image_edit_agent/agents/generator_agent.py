from __future__ import annotations

import json
from typing import List

from pydantic import ValidationError

from image_edit_agent.clients.llm_client import LLMClient
from image_edit_agent.schemas import GenerationPlan
from image_edit_agent.logging_config import get_logger
logger = get_logger(__name__)


GENERATOR_SYSTEM_PROMPT = """
你是一个图像生成计划编译器。
根据用户的自然语言描述，输出一个 JSON，字段包括：
- prompt: 适合喂给底层图像模型的英文提示词
- phrases: 关键短语列表（英文）
- bboxes: 对重要对象的归一化 bounding box，格式为 { "x_min": 0-1, "y_min": 0-1, "x_max": 0-1, "y_max": 0-1 }
- seed: 整数种子数组
- num_images: 需要生成的图片数量
- steps: 采样步数
严格按照上述字段输出 JSON，不要任何多余解释或自然语言。
"""


class GeneratorAgent:
    """
    Generator Agent：将自然语言目标转换为结构化 GenerationPlan。

    目标：
    1. 尽量让 LLM 输出严格 JSON；
    2. 即使 LLM 输出不是 JSON，也要构造一个符合 plan.txt 要求的 GenerationPlan，保证系统不中断。
    """

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self._llm = llm_client or LLMClient()

    def plan(self, user_goal: str):
        """
        将用户目标编译为 GenerationPlan。

        优先使用 LLM 生成的 JSON；如果解析失败，则使用兜底的简单计划：
        - prompt: 使用用户原始描述
        - phrases/bboxes/seed: 为空
        - num_images: 5（固定生成 5 张图）
        - steps: 40
        """
        messages: List[dict] = [
            {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_goal},
        ]
        # 使用带 reasoning 的流式调用
        raw_text, reasoning = self._llm.chat_with_reasoning(messages)

        logger.info("GeneratorAgent LLM raw output: %s", raw_text)
        logger.info("GeneratorAgent reasoning: %s", reasoning)

        # 1) 尝试从 ```json 或 ``` 代码块中提取 JSON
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

        # 2) 优先按照 JSON 解析
        try:
            data = json.loads(text)
            plan = GenerationPlan.model_validate(data)
            # 强制要求本轮生成 5 张图片
            plan.num_images = 5
            return plan, reasoning
        except (json.JSONDecodeError, ValidationError) as e:
            logger.error("GeneratorAgent JSON parse failed, fallback to simple plan: %s", e, exc_info=True)

        # 3) 兜底：构造一个最简单但结构正确的 GenerationPlan，确保后续流程可用
        fallback_plan = GenerationPlan(
            prompt=user_goal,   # 直接使用用户描述作为 prompt
            phrases=[],
            bboxes=[],
            seed=[],
            num_images=5,
            steps=40,
        )
        return fallback_plan, reasoning


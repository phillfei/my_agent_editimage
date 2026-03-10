from __future__ import annotations

from typing import List

from image_edit_agent.clients.llm_client import LLMClient
from image_edit_agent.schemas import EvaluationResult, InpaintPlan


INPAINT_SYSTEM_PROMPT = """
你是一个局部修复计划编译器。
根据评估结果（问题定位）和用户原始目标，生成 SDXL Inpaint 可执行的计划。

评估结果 JSON 中可能包含 observation 字段，其中包含：
- detected_objects: 当前图像中检测到的对象及其 bbox / 属性；
- issues: 针对对象或区域的问题列表（例如属性不匹配），包含 region_bbox 等信息。

请重点利用 observation.detected_objects 和 observation.issues 中的位置信息与问题描述，
为需要修复的区域生成合理的 mask_regions。

输出 JSON，字段包括：
- mask_regions: [
    {
      "bbox": { "x_min": 0-1, "y_min": 0-1, "x_max": 0-1, "y_max": 0-1 },
      "prompt": "重绘该区域时的英文描述（说明应该如何修正此处问题）",
      "strength": 0-1
    }, ...
  ]
- steps: 采样步数
- seed: 可选整数

只输出 JSON。
"""


class InpaintAgent:
    """
    Inpaint Agent：将 Evaluator 的问题定位转换为“局部重绘计划”（InpaintPlan）。
    本身不直接调用图像模型，只负责生成结构化计划，供上层调度方选择具体 inpaint 模型执行。
    """

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self._llm = llm_client or LLMClient()

    def plan(self, user_goal: str, evaluation: EvaluationResult) -> InpaintPlan:
        """
        输入：
            - user_goal: 用户原始目标描述
            - evaluation: EvaluatorAgent 的评估结果（包含 issues / objects / bboxes 等）
        输出：
            - InpaintPlan：包含 mask_regions / steps / seed 等，用于底层 inpaint 模型执行。
        """
        messages: List[dict] = [
            {"role": "system", "content": INPAINT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"用户目标：{user_goal}\n评估结果 JSON：{evaluation.model_dump_json(ensure_ascii=False)}",
            },
        ]
        text = self._llm.chat(messages, stream=False)
        return InpaintPlan.model_validate_json(text)


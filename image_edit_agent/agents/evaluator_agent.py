from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import List

from pydantic import ValidationError

from image_edit_agent.clients.vlm_client import VLMClient
from image_edit_agent.schemas import EvaluationResult, BestCandidate, SuggestedAction, PhraseEvaluation
from image_edit_agent.logging_config import get_logger


EVALUATOR_SYSTEM_PROMPT = """
你是一个图像评估器。
请根据用户目标、Generator 生成的 phrases 以及图像内容进行分析，并以 JSON 形式输出，字段包括：
- best_candidate: { "candidate_index": int, "image_path": "..." }
- objects: [{ "label": "apple", "bbox": { "x_min": 0-1, "y_min": 0-1, "x_max": 0-1, "y_max": 0-1 } }, ...]
- issues: [{ "target": "apple", "description": "...", "severity": "low|medium|high" }, ...]
- image_overall_description: string
- suggested_action: "inpaint" | "edit" | "retry" | "accept"

另外，请对 Generator 输出的 phrases 进行质量与合规性评估，补充字段：
- phrases_evaluation: [
    {
      "phrase": "原始 phrase 文本",
      "is_relevant": true/false,          # 是否符合用户目标、与图像内容一致
      "quality_score": 0-1 之间的小数,     # 质量评分，越高越好
      "comment": "简要说明该 phrase 的问题或优点"
    },
    ...
  ]
严格按照上述字段输出 JSON，不要任何多余解释或自然语言。
"""

logger = get_logger(__name__)


class EvaluatorAgent:
    """
    Evaluator Agent：调用 VLM，对生成结果进行语义与质量评估。

    方案：
    - 使用 base64 data URL 将本地图像内容直接传给远程 VLM，而不是依赖外部图床 URL；
    - 尝试解析 VLM 返回的 JSON，如果失败则回退到一个简单但结构合法的 EvaluationResult。
    """

    def __init__(self, vlm_client: VLMClient | None = None) -> None:
        self._vlm = vlm_client or VLMClient()

    def _encode_image_to_data_url(self, image_path: str) -> str:
        """
        将本地图片编码为 base64 data URL，传给 VLM 使用。
        """
        suffix = Path(image_path).suffix.lower()
        mime = "image/jpeg" if suffix in [".jpg", ".jpeg"] else "image/png"
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime};base64,{b64}"

    def evaluate(self, user_goal: str, image_paths: List[str], phrases: List[str]) -> EvaluationResult:
        if not image_paths:
            # 没有图像时的兜底
            return EvaluationResult(
                best_candidate=BestCandidate(candidate_index=0, image_path=""),
                objects=[],
                issues=[],
                image_overall_description="",
                suggested_action=SuggestedAction.accept,
            )

        first_image = image_paths[0]
        image_data_url = self._encode_image_to_data_url(first_image)

        prompt = (
            EVALUATOR_SYSTEM_PROMPT
            + f"\n用户目标：{user_goal}\n"
            + f"Generator 输出的 phrases：{json.dumps(phrases, ensure_ascii=False)}\n"
            + f"候选图像本地路径列表：{json.dumps(image_paths, ensure_ascii=False)}"
        )

        raw_text = self._vlm.describe_image(
            image_url=image_data_url,
            prompt=prompt,
        )

        logger.info("EvaluatorAgent VLM raw output: %s", raw_text)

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

        # 2) 按 JSON 解析为 EvaluationResult
        try:
            data = json.loads(text)
            result = EvaluationResult.model_validate(data)
            return result
        except (json.JSONDecodeError, ValidationError) as e:
            logger.error("EvaluatorAgent JSON parse failed, fallback to simple evaluation: %s", e, exc_info=True)

        # 3) 兜底：构造一个最简单但结构正确的 EvaluationResult，并对 phrases 给出基本评价
        phrases_eval = [
            PhraseEvaluation(
                phrase=p,
                is_relevant=True,
                quality_score=0.5,
                comment="fallback: 未能从 VLM 获取详细评估，仅标记为中等质量。",
            )
            for p in phrases
        ]

        fallback_result = EvaluationResult(
            best_candidate=BestCandidate(candidate_index=0, image_path=first_image),
            objects=[],
            issues=[],
            image_overall_description="",
            suggested_action=SuggestedAction.accept,
            phrases_evaluation=phrases_eval,
        )
        return fallback_result



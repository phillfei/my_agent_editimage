from __future__ import annotations

import time
from typing import Iterable, List, Optional, Tuple

from openai import OpenAI

from image_edit_agent.config import CONFIG


# 简单的全局级别节流控制：两次 LLM 调用之间至少间隔 N 秒
MIN_LLM_INTERVAL = 0.5
_last_llm_call_ts: float = 0.0


class LLMClient:
    """
    封装对 ModelScope 上 Qwen LLM 的调用。
    """

    def __init__(self, model: Optional[str] = None) -> None:
        if CONFIG.modelscope.api_key is None:
            raise RuntimeError("MODELSCOPE_API_KEY 未配置，请在 config.py 中设置 MODELSCOPE_API_KEY。")

        self._client = OpenAI(
            base_url=f"{CONFIG.modelscope.base_url}/v1",
            api_key=CONFIG.modelscope.api_key,
        )
        self._model = model or CONFIG.modelscope.llm_model

    def chat(self, messages: List[dict], stream: bool = False, extra_body: Optional[dict] = None) -> str:
        """
        简单的非流式/流式 chat 完成接口封装。
        返回完整文本（如果是流式，会自动拼接）。
        """
        global _last_llm_call_ts

        # 调用前做一个最小时间间隔节流，避免短时间内打太多请求
        now = time.monotonic()
        delta = now - _last_llm_call_ts
        if delta < MIN_LLM_INTERVAL:
            time.sleep(MIN_LLM_INTERVAL - delta)

        # 复制一份，避免修改外部传入的字典
        extra = dict(extra_body) if extra_body else {}

        # 对于非流式调用，ModelScope 要求 enable_thinking 必须为 False
        if not stream:
            extra.setdefault("enable_thinking", False)

        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            stream=stream,
            extra_body=extra,
        )

        _last_llm_call_ts = time.monotonic()

        if not stream:
            return response.choices[0].message.content or ""

        chunks: Iterable = response
        parts: List[str] = []
        for chunk in chunks:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                parts.append(delta.content)
        return "".join(parts)

    def chat_with_reasoning(
        self,
        messages: List[dict],
        extra_body: Optional[dict] = None,
    ) -> Tuple[str, str]:
        """
        启用 enable_thinking 的流式调用，返回 (final_answer, reasoning_content)。
        """
        global _last_llm_call_ts

        now = time.monotonic()
        delta = now - _last_llm_call_ts
        if delta < MIN_LLM_INTERVAL:
            time.sleep(MIN_LLM_INTERVAL - delta)

        extra = dict(extra_body) if extra_body else {}
        # 思考模式必须开启，并使用流式
        extra["enable_thinking"] = True

        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            stream=True,
            extra_body=extra,
        )

        _last_llm_call_ts = time.monotonic()

        thinking_parts: List[str] = []
        answer_parts: List[str] = []
        for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if getattr(delta, "reasoning_content", None):
                thinking_parts.append(delta.reasoning_content)
            if delta.content:
                answer_parts.append(delta.content)

        final_answer = "".join(answer_parts)
        reasoning = "".join(thinking_parts)
        return final_answer, reasoning

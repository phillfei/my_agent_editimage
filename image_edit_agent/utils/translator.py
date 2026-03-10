from __future__ import annotations

from deep_translator import GoogleTranslator


class KeywordTranslator:
    """
    使用 Python 侧翻译库进行中英关键词互译，而不是通过 LLM。
    """

    def __init__(self, source: str = "en", target: str = "zh-CN") -> None:
        self._source = source
        self._target = target
        self._translator = GoogleTranslator(source=source, target=target)

    def to_zh(self, text: str) -> str:
        """
        将英文文本翻译为简体中文。
        """
        if not text:
            return text
        return self._translator.translate(text)

    def to_en(self, text: str) -> str:
        """
        将简体中文翻译为英文。
        """
        if not text:
            return text
        translator = GoogleTranslator(source="zh-CN", target="en")
        return translator.translate(text)


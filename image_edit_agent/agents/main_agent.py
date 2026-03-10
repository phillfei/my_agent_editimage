from __future__ import annotations

from pathlib import Path
import json
from typing import Dict, List, Optional
import os

import dashscope
from dashscope import MultiModalConversation

from image_edit_agent.agents.editor_agent import EditorAgent
from image_edit_agent.agents.evaluator_agent import EvaluatorAgent
from image_edit_agent.agents.generator_agent import GeneratorAgent
from image_edit_agent.agents.inpaint_agent import InpaintAgent
from image_edit_agent.agents.refiner_agent import RefinerAgent
from image_edit_agent.clients.image_client import ImageClient
from image_edit_agent.schemas import (
    EvaluationResult,
    GenerationTaskState,
    TaskContext,
    InpaintPlan,
    SuggestedAction,
)
from image_edit_agent.config import CONFIG
import json
import os
from dashscope import MultiModalConversation
import base64
import mimetypes
import dashscope
# ---用于 Base64 编码 ---
# 格式为 data:{mime_type};base64,{base64_data}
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
class MainAgent:
    """
    Main Agent：唯一对话入口与流程控制中心。

    能力：
    - 为每个 session_id 维护独立的 TaskContext，并持久化到本地缓存：
      outputs/{session_id}/context.json；
    - 在同一会话中：
      * 第一次调用：Generator + Evaluator，生成初始图片；
      * 第二次及之后：Editor + Evaluator，基于历史图片进行编辑。
    """

    def __init__(
        self,
        generator: GeneratorAgent | None = None,
        evaluator: EvaluatorAgent | None = None,
        inpaint: InpaintAgent | None = None,
        editor: EditorAgent | None = None,
        refiner: RefinerAgent | None = None,
        image_client: ImageClient | None = None,
    ) -> None:
        self.generator = generator or GeneratorAgent()
        self.evaluator = evaluator or EvaluatorAgent()
        self.inpaint = inpaint or InpaintAgent()
        self.editor = editor or EditorAgent()
        self.refiner = refiner or RefinerAgent()
        self.image_client = image_client or ImageClient()

        # 内存级上下文存储；根据 session_id 管理
        self._contexts: Dict[str, TaskContext] = {}
        # 上下文持久化根目录：与输出图片共用同一个 outputs 目录
        self._cache_root = Path(CONFIG.paths.output_dir)

        # DashScope 图像编辑相关配置（用于 inpaint 阶段的模型选择与调用）
        dashscope.base_http_api_url = CONFIG.editor_service.base_url or "https://dashscope.aliyuncs.com/api/v1"
        self._dashscope_api_key: Optional[str] = CONFIG.editor_service.api_key or os.getenv("DASHSCOPE_API_KEY")

    # ======== 会话上下文管理 & 本地缓存 ========

    def _context_file(self, session_id: str) -> Path:
        return self._cache_root / session_id / "context.json"

    def has_context(self, session_id: str) -> bool:
        """
        判断某个 session 是否已有历史（内存或磁盘）。
        """
        if session_id in self._contexts:
            return True
        return self._context_file(session_id).exists()

    def get_or_create_context(self, session_id: str, user_goal: str | None = None) -> TaskContext:
        """
        获取或创建会话上下文：
        - 如果内存中已有，直接返回；
        - 如果磁盘上已有 context.json，则加载；
        - 否则根据传入的 user_goal 创建一个新的 TaskContext。
        """
        if session_id in self._contexts:
            return self._contexts[session_id]

        ctx_path = self._context_file(session_id)
        if ctx_path.exists():
            data = json.loads(ctx_path.read_text(encoding="utf-8"))
            ctx = TaskContext.model_validate(data)
            self._contexts[session_id] = ctx
            return ctx

        if user_goal is None:
            raise ValueError("创建新的会话上下文时必须提供 user_goal。")

        ctx = TaskContext(user_goal=user_goal)
        self._contexts[session_id] = ctx
        return ctx

    def save_context(self, session_id: str) -> None:
        """
        将当前会话上下文保存到本地缓存（会话独立子目录）。
        """
        ctx = self._contexts.get(session_id)
        if ctx is None:
            return
        ctx_path = self._context_file(session_id)
        ctx_path.parent.mkdir(parents=True, exist_ok=True)
        ctx_path.write_text(ctx.model_dump_json(ensure_ascii=False, indent=2), encoding="utf-8")

    # ======== DashScope Inpaint 调用（基于 InpaintPlan 的模型选择） ========

    def _run_dashscope_inpaint(
        self,
        image_inputs: List[str],
        user_goal: str,
        inpaint_plan: InpaintPlan,
        num_images: int = 2,
    ) -> List[str]:
        """
        使用 DashScope MultiModalConversation 对输入图片进行编辑/局部修复。

        说明：
        - 这里主要展示“如何在 MainAgent 中基于 InpaintPlan 选择具体模型并调用 DashScope”；
        - 当前示例没有逐像素使用 mask，而是简单地将 inpaint_plan 里的信息合并进文本描述，
          你后续可以根据需要扩展为多图、多区域编辑。
        """
        if not self._dashscope_api_key:
            raise RuntimeError("DashScope API Key 未配置，请在 config.py 的 DEFAULT_EDITOR_API_KEY 中设置。")

        if not image_inputs:
            raise ValueError("DashScope inpaint 需要至少一张输入图片。")

        # 组合一个简单的描述，把 InpaintPlan 信息串进去
        regions_desc = "; ".join(
            [
                f"区域({r.bbox.x_min:.2f},{r.bbox.y_min:.2f},{r.bbox.x_max:.2f},{r.bbox.y_max:.2f})：{r.prompt}"
                for r in inpaint_plan.mask_regions
            ]
        ) or "根据用户目标做轻微优化"

        text_desc = (
            f"用户原始目标：{user_goal}。"
            f"请在这些图片上根据以下局部修复计划调整图像：{regions_desc}。"
        )

        # 构造 messages：多张输入图 + 文本描述
        content_items: List[dict] = []
        url = encode_file(image_inputs[0])
        # for url in image_inputs:
        content_items.append({"image": url})
        content_items.append({"text": text_desc})

        messages = [
            {
                "role": "user",
                "content": content_items,
            }
        ]

        # 这里将基于 InpaintPlan 组合出来的 regions_desc 直接作为 negative_prompt，
        # 用于指导模型在局部修复时“避免/替换掉”已有问题区域的内容。
        response = MultiModalConversation.call(
            api_key=self._dashscope_api_key,
            model="qwen-image-2.0-pro",
            messages=messages,
            stream=False,
            n=num_images,
            watermark=False,
            negative_prompt=regions_desc,
            prompt_extend=True,
            size="512*512",
        )

        # if response.status_code != 200:
        #     raise RuntimeError(
        #         f"DashScope 图像修复失败: status={response.status_code}, "
        #         f"code={getattr(response, 'code', None)}, message={getattr(response, 'message', None)}"
        #     )

        contents = response.output.choices[0].message.content
        output_urls = [c["image"] for c in contents if "image" in c]

        if not output_urls:
            raise RuntimeError("DashScope 图像修复未返回任何图片 URL。")

        return output_urls

    # ======== 首轮生成流程：Generator + Evaluator ========

    def run_once(self, session_id: str, user_goal: str) -> tuple[TaskContext, EvaluationResult]:
        """
        运行一轮“生成→评估”，适合作为最小可用 demo。
        仅在会话第一次调用时触发。
        """
        ctx = self.get_or_create_context(session_id, user_goal)
        ctx.current_state = GenerationTaskState.generating

        # 1) 生成计划（带 reasoning）
        plan, reasoning = self.generator.plan(user_goal)
        ctx.last_generation_plan = plan
        ctx.last_generator_reasoning = reasoning

        # 2) 调用底层图像模型生成
        images = self.image_client.generate_images(
            plan.prompt,
            num_images=plan.num_images,
            session_id=session_id,
        )
        ctx.last_generated_images = images

        # 3) 评估（同时对 phrases 进行质量与合规性审核）
        ctx.current_state = GenerationTaskState.evaluating
        evaluation = self.evaluator.evaluate(user_goal, images, plan.phrases)
        ctx.last_evaluation = evaluation

        # 3.1) 如果评估建议进行 inpaint，则基于 EvaluationResult 触发一轮自动局部修复
        if evaluation.suggested_action == SuggestedAction.inpaint:
            # 基于 VLM 的评估 JSON 生成 InpaintPlan
            inpaint_plan = self.inpaint.plan(user_goal, evaluation)

            # 使用 DashScope 对当前生成图片做局部修复，得到远程图片 URL 列表
            inpaint_urls = self._run_dashscope_inpaint(
                image_inputs=ctx.last_generated_images,
                user_goal=user_goal,
                inpaint_plan=inpaint_plan,
                num_images=len(ctx.last_generated_images) or 1,
            )

            # 下载修复后的图片并保存到当前会话目录，更新上下文中的图片路径
            from io import BytesIO
            from PIL import Image as PILImage
            import requests

            session_dir = self._cache_root / session_id
            session_dir.mkdir(parents=True, exist_ok=True)

            new_paths: List[str] = []
            for idx, url in enumerate(inpaint_urls):
                resp = requests.get(url)
                resp.raise_for_status()
                image = PILImage.open(BytesIO(resp.content))
                out_path = session_dir / f"inpaint_{idx}.jpg"
                image.save(out_path)
                new_paths.append(str(out_path))

            ctx.last_generated_images = new_paths

        # 简化：暂不继续自动 refine，只把当前结论和（可能已经 inpaint 后的）图片交给上层决定
        ctx.current_state = GenerationTaskState.completed

        # 持久化当前会话上下文
        self.save_context(session_id)
        return ctx, evaluation

    # ======== 后续轮次：基于历史图片的编辑流程（Editor + Evaluator） ========

    def edit_once(self, session_id: str, edit_instruction: str) -> tuple[TaskContext, EvaluationResult]:
        """
        在同一个会话中，第二次及以后调用：
        - 不再走 Generator，而是基于上一次生成的图片调用 EditorAgent 进行编辑；
        - 编辑完成后重新调用 EvaluatorAgent 做评估，并更新 TaskContext。
        """
        ctx = self.get_or_create_context(session_id, user_goal=edit_instruction)

        if not ctx.last_generated_images:
            raise ValueError("当前会话还没有历史图片，无法执行编辑流程，请先进行一次生成。")

        ctx.current_state = GenerationTaskState.editing

        # 使用会话最初的 user_goal 作为整体目标，当前的 edit_instruction 作为具体编辑指令
        base_goal = ctx.user_goal
        edited_images = self.editor.apply_edit(
            current_images=ctx.last_generated_images,
            edit_instruction=edit_instruction,
            user_goal=base_goal,
            num_images=len(ctx.last_generated_images) or 1,
        )
        ctx.last_generated_images = edited_images

        # 再次评估编辑后的结果
        ctx.current_state = GenerationTaskState.evaluating
        phrases = ctx.last_generation_plan.phrases if ctx.last_generation_plan else []
        evaluation = self.evaluator.evaluate(base_goal, edited_images, phrases)
        ctx.last_evaluation = evaluation

        ctx.current_state = GenerationTaskState.completed

        # 持久化会话上下文
        self.save_context(session_id)
        return ctx, evaluation


from __future__ import annotations

import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from image_edit_agent.agents.main_agent import MainAgent
from image_edit_agent.schemas import EvaluationResult
from image_edit_agent.logging_config import get_logger
from image_edit_agent.config import CONFIG


app = FastAPI(title="image_edit_agent")
logger = get_logger(__name__)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态文件服务，让前端可以通过 HTTP 访问本地保存的图片
output_dir = Path(CONFIG.paths.output_dir)
output_dir.mkdir(parents=True, exist_ok=True)
app.mount("/api/images", StaticFiles(directory=str(output_dir)), name="images")

main_agent = MainAgent()


class NewSessionResponse(BaseModel):
    session_id: str


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    user_goal: str


class ChatStep(BaseModel):
    type: str  # "thinking" | "event" | "final"
    content: str
    images: List[str] = []
    evaluation: Optional[EvaluationResult] = None
    # 可选：用于携带模型的 reasoning 内容或错误原因等上下文
    reason_context: Optional[str] = None


@app.post("/api/session/new", response_model=NewSessionResponse)
def new_session() -> NewSessionResponse:
    """
    创建一个新的会话，不共享之前的 memory。
    """
    sid = str(uuid.uuid4())
    return NewSessionResponse(session_id=sid)


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    """
    流式返回“思考过程”和最终结果。

    会话策略：
    - 如果该 session_id 还没有历史（第一次调用），则走 Generator + Evaluator 流程；
    - 如果该 session_id 已有历史（第二次及以后），则走 Editor + Evaluator 编辑流程。
    前端可以通过 EventSource 或 fetch+ReadableStream 显示。
    """
    session_id = req.session_id or str(uuid.uuid4())
    is_new_session = not main_agent.has_context(session_id)

    def event_generator():
        try:
            if is_new_session:
                # ===== 首轮：生成流程 =====
                # 1) 思考：理解目标
                yield _sse_event(
                    ChatStep(type="thinking", content=f"理解用户目标：{req.user_goal} ...")
                )

                # 2) 思考：规划生成方案
                yield _sse_event(ChatStep(type="thinking", content="调用 Generator Agent 生成图像生成计划 ..."))

                # 3) 真正执行一轮闭环
                ctx, evaluation = main_agent.run_once(session_id, req.user_goal)

                # 3.1) 如果有 Generator 的 reasoning，就单独推一条出来
                if ctx.last_generator_reasoning:
                    yield _sse_event(
                        ChatStep(
                            type="thinking",
                            content="Generator 推理过程：",
                            reason_context=ctx.last_generator_reasoning,
                        )
                    )
            else:
                # ===== 后续轮次：编辑流程 =====
                yield _sse_event(
                    ChatStep(
                        type="thinking",
                        content=f"检测到会话已有历史图片，本轮将使用 Editor Agent 基于历史结果进行编辑：{req.user_goal}",
                    )
                )

                ctx, evaluation = main_agent.edit_once(session_id, req.user_goal)

            # 公共部分：评估结果 + 最终结果
            summary = f"评估建议动作：{evaluation.suggested_action.value}"
            yield _sse_event(
                ChatStep(
                    type="event",
                    content=summary,
                    images=ctx.last_generated_images,
                    evaluation=evaluation,
                )
            )

            # 最终结果（前端可在此时集中展示图片）
            yield _sse_event(
                ChatStep(
                    type="final",
                    content="本轮处理完成。",
                    images=ctx.last_generated_images,
                    evaluation=evaluation,
                )
            )
        except Exception as e:
            logger.error("Error in event_generator: %s", e, exc_info=True)
            # 将错误也推给前端，方便在界面看到提示
            yield _sse_event(
                ChatStep(
                    type="final",
                    content="后端出现错误，详细信息请查看 logs/app.log",
                    images=[],
                    evaluation=None,
                    reason_context=str(e),
                )
            )

    return StreamingResponse(event_generator(), media_type="text/event-stream")


def _local_path_to_url(local_path: str) -> str:
    """
    将本地文件路径转换为前端可访问的 HTTP URL。

    例如：
    - outputs/gen_xxx_0.jpg -> /api/images/gen_xxx_0.jpg
    - outputs/{session_id}/gen_xxx_0.jpg -> /api/images/{session_id}/gen_xxx_0.jpg
    """
    if not local_path:
        return ""

    path_obj = Path(local_path)

    try:
        # 计算相对于输出根目录的相对路径，以保留会话子目录结构
        rel = path_obj.relative_to(output_dir)
    except ValueError:
        # 不在输出目录下时，退化为只使用文件名
        rel = path_obj.name

    return f"/api/images/{rel}".replace("\\", "/")


def _convert_image_paths(paths: List[str]) -> List[str]:
    """
    批量将本地路径转换为 HTTP URL。
    """
    return [_local_path_to_url(p) for p in paths if p]


def _sse_event(step: ChatStep) -> str:
    """
    将 ChatStep 序列化为 SSE 格式。
    """
    # 在序列化前，将图片路径转换为 HTTP URL
    if step.images:
        step.images = _convert_image_paths(step.images)
    data = step.model_dump_json(ensure_ascii=False)
    return f"data: {data}\n\n"


@app.get("/api/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    # 作为包模块运行时，也可以直接使用此入口
    uvicorn.run("image_edit_agent.api:app", host="0.0.0.0", port=8000, reload=True)


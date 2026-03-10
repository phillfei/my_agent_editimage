from __future__ import annotations

from enum import Enum
from typing import List, Optional, Tuple

from pydantic import BaseModel, Field


class BBox(BaseModel):
    """归一化 bbox，坐标范围 [0, 1]."""

    x_min: float = Field(..., ge=0.0, le=1.0)
    y_min: float = Field(..., ge=0.0, le=1.0)
    x_max: float = Field(..., ge=0.0, le=1.0)
    y_max: float = Field(..., ge=0.0, le=1.0)


class GenerationPlan(BaseModel):
    """Generator Agent 输出的结构化生成计划。"""

    prompt: str
    phrases: List[str] = Field(default_factory=list)
    bboxes: List[BBox] = Field(default_factory=list)
    seed: List[int] = Field(default_factory=list)
    num_images: int = 1
    steps: int = 40


class IssueSeverity(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class ObjectInfo(BaseModel):
    label: str
    bbox: Optional[BBox] = None


class ImageIssue(BaseModel):
    target: str
    description: str
    severity: IssueSeverity = IssueSeverity.medium


class SuggestedAction(str, Enum):
    inpaint = "inpaint"
    edit = "edit"
    retry = "retry"
    accept = "accept"


class BestCandidate(BaseModel):
    candidate_index: int
    image_path: str


class PhraseEvaluation(BaseModel):
    """对 Generator 输出的每个 phrase 的质量与合规性评估。"""

    phrase: str
    is_relevant: bool = True  # 是否符合用户目标/图像内容
    quality_score: float = Field(1.0, ge=0.0, le=1.0)  # 0-1 质量评分
    comment: str = ""


class EvaluationResult(BaseModel):
    best_candidate: BestCandidate
    objects: List[ObjectInfo] = Field(default_factory=list)
    issues: List[ImageIssue] = Field(default_factory=list)
    image_overall_description: str = ""
    suggested_action: SuggestedAction = SuggestedAction.accept
    # 对 phrases 的质量与合规性评估
    phrases_evaluation: List[PhraseEvaluation] = Field(default_factory=list)


class MaskRegion(BaseModel):
    bbox: BBox
    prompt: str
    strength: float = Field(0.75, ge=0.0, le=1.0)


class InpaintPlan(BaseModel):
    mask_regions: List[MaskRegion]
    steps: int = 30
    seed: Optional[int] = None


class EditOperationType(str, Enum):
    add_object = "add_object"
    remove_object = "remove_object"
    modify_object = "modify_object"
    modify_background = "modify_background"


class EditStep(BaseModel):
    op_type: EditOperationType
    description: str
    target_objects: List[str] = Field(default_factory=list)
    # 每一步最终会被转换为一次或多次 InpaintPlan


class EditPlan(BaseModel):
    steps: List[EditStep]


class RefineRequest(BaseModel):
    prompt: str
    negative_prompt: Optional[str] = None
    strength: float = Field(0.5, ge=0.0, le=1.0)


class GenerationTaskState(str, Enum):
    pending = "pending"
    generating = "generating"
    evaluating = "evaluating"
    editing = "editing"
    refining = "refining"
    completed = "completed"


class TaskContext(BaseModel):
    """Main Agent 用于维护当前任务上下文的结构。"""

    user_goal: str
    current_state: GenerationTaskState = GenerationTaskState.pending
    last_generation_plan: Optional[GenerationPlan] = None
    last_generated_images: List[str] = Field(default_factory=list)
    last_evaluation: Optional[EvaluationResult] = None
    # 最近一次 Generator 的思考过程（reasoning_content），用于前端展示
    last_generator_reasoning: Optional[str] = None


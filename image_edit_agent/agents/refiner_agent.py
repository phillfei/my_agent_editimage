from __future__ import annotations

from image_edit_agent.schemas import RefineRequest


class RefinerAgent:
    """
    Refiner：质量增强模块。
    目前只定义接口；具体可接 SDXL Refiner 或其他超分/增强模型。
    """

    def refine(self, image_path: str, request: RefineRequest) -> str:
        """
        对图像进行质量增强，返回新图像路径。
        这里先作为占位，直接返回原路径。
        """
        # TODO: 集成真实 Refiner 模型
        return image_path


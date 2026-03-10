from __future__ import annotations

"""
全局配置文件 config.py

不再读取任何环境变量，**所有配置只以你在本文件中填写的值为准**。
你只需要改下面这几个 DEFAULT_* 常量即可。
"""

from dataclasses import dataclass, field


# ======== 1. 你要自己填写的配置（只看这里就够了） ========
#
# 注意：
# - 这里不再提供任何默认的 API Key / URL / 模型名，必须在启动 GUI / 程序时由用户手动填写。
# - 下面这些 DEFAULT_* 只是“占位”，会被运行时动态覆盖；如果你不使用 PyQt6 GUI，
#   也可以手动在这里填写你自己的值。

# ModelScope 相关（由用户在 GUI 登录界面中填写）
DEFAULT_MODELSCOPE_API_KEY: str | None = None  # 例如 "ms-xxxxxx"
DEFAULT_MODELSCOPE_BASE_URL: str = ""

# 默认使用的模型名称（由用户填写完整模型名）
DEFAULT_LLM_MODEL = ""
DEFAULT_VLM_MODEL = ""
DEFAULT_IMAGE_MODEL = ""

# Editor 图像编辑服务（可以与上面的 ModelScope 不同，也由用户填写）
# 如果你有单独的图像编辑 API（支持 image+text -> image），在启动时通过 GUI 设置。
DEFAULT_EDITOR_BASE_URL: str = ""
DEFAULT_EDITOR_API_KEY: str | None = None

# 后端服务相关
DEFAULT_API_HOST = "0.0.0.0"
DEFAULT_API_PORT = 8000

# 结果图片输出目录
DEFAULT_OUTPUT_DIR = "outputs"


# ======== 2. 结构定义（一般不用改） ========


@dataclass
class ModelScopeConfig:
    base_url: str = DEFAULT_MODELSCOPE_BASE_URL
    api_key: str | None = DEFAULT_MODELSCOPE_API_KEY

    llm_model: str = DEFAULT_LLM_MODEL
    vlm_model: str = DEFAULT_VLM_MODEL
    image_model: str = DEFAULT_IMAGE_MODEL


@dataclass
class EditorServiceConfig:
    """
    专门给 EditorAgent 使用的图像编辑服务配置（image + text -> image）。
    可以与 ModelScope 使用不同的 URL / Key。
    """

    base_url: str = DEFAULT_EDITOR_BASE_URL
    api_key: str | None = DEFAULT_EDITOR_API_KEY


@dataclass
class ServerConfig:
    host: str = DEFAULT_API_HOST
    port: int = DEFAULT_API_PORT


@dataclass
class AppPaths:
    output_dir: str = DEFAULT_OUTPUT_DIR


@dataclass
class AppConfig:
    modelscope: ModelScopeConfig = field(default_factory=ModelScopeConfig)
    editor_service: EditorServiceConfig = field(default_factory=EditorServiceConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    paths: AppPaths = field(default_factory=AppPaths)


def get_app_config() -> AppConfig:
    """
    获取全局应用配置。

    使用方式：
        from image_edit_agent.config import CONFIG
        print(CONFIG.modelscope.api_key)
    """

    return AppConfig()


CONFIG = get_app_config()


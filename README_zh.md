## image_edit_agent 多智能体图像生成系统（中文）

本项目基于 `plan.txt` 中的设计，构建一个 **多智能体协作、评估驱动闭环** 的图像生成系统，整体流程为：

生成 → 评估 → 决策 → 修正 → 再评估 → 收敛

### 角色与模块

- **Main Agent（对话与调度中枢）**：唯一对话入口，负责维护任务目标、调度各类子 Agent，并控制闭环终止条件。
- **Generator Agent（生成计划编译器，LLM）**：将自然语言目标编译为结构化生成计划（prompt、phrases、归一化 bbox、seed、num_images、steps）。
- **Evaluator Agent（视觉语言评估器，VLM）**：对候选图像进行语义与视觉质量评估，输出问题分析、对象列表与 bbox、建议动作（inpaint / edit / retry / accept）。
- **Inpaint Agent（局部修复编译器，LLM）**：基于评估结果与用户确认，生成符合 SDXL Inpaint 接口需求的局部重绘计划。
- **Editor Agent（结构编辑编译器，LLM）**：将用户主动编辑需求转化为结构化编辑步骤（添加/删除/修改对象或背景），再映射为一系列 Inpaint 操作。
- **Refiner（质量增强模块）**：对整体图像进行清晰度、纹理与视觉质量增强。

### 技术栈

- **语言**：Python 3.10+
- **模型服务**：ModelScope（Qwen 系列 LLM / VLM、图像生成模型）
- **依赖管理**：`requirements.txt`
- **配置管理**：`config.py`  
  - 不再从环境变量读取任何配置；
  - 所有关键配置（API Key / URL / 模型名称等）**没有默认值**，需要在 PyQt6 GUI 登录界面中手动填写；
  - 如不使用 GUI，也可以直接在 `config.py` 里的 `DEFAULT_*` 常量中填写你自己的值。
- **数据结构**：基于 `pydantic` 定义生成计划、评估结果、编辑计划等 Schema。
- **关键词翻译**：使用 Python 侧翻译库（如 `deep-translator`），而不是 LLM 翻译，用于将英文关键词转换为简体中文供前端展示。
- **本地图形界面**：使用 PyQt6，本地 GUI 完全替代原来的浏览器 Web 前端（`web/index.html` + `web/main.js`）。

### 快速开始（推荐流程）

1. 创建并激活虚拟环境（可选）：

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows PowerShell
```

2. 安装依赖：

```bash
pip install -r requirements.txt
```

3. 启动 FastAPI 后端（保持运行）：

```bash
python -m image_edit_agent
```

4. 启动本地 PyQt6 控制台界面：

```bash
python -m image_edit_agent.gui
```

5. 在弹出的“image_edit_agent 配置”窗口中，手动填写以下字段（**全部无默认值，必需项至少包括 API Key / Base URL / 图像模型**）：

- **ModelScope API Key**：例如 `ms-xxxxxx`
- **ModelScope Base URL**：例如 `https://api-inference.modelscope.cn`
- **LLM 模型名称**：例如 `Qwen/Qwen3-8B`
- **VLM 模型名称**：例如 `Qwen/Qwen3.5-27B`
- **图像模型名称**：例如 `Qwen/Qwen-Image`（必填）
- **Editor Base URL**：如有单独图像编辑服务，可填写其地址
- **Editor API Key**：如有单独图像编辑服务的密钥，在此填写

点击“确定”后，这些值会被写入全局 `CONFIG` 对象，后端所有模型调用都会统一使用这些配置。

### 目录结构（概览）

```text
image_edit_agent/
  plan.txt
  README.md
  README_zh.md
  requirements.txt
  image_edit_agent/
    __init__.py
    __main__.py
    api.py
    config.py
    gui.py           # 新增：PyQt6 本地 GUI 界面
    schemas.py
    utils/
      __init__.py
      translator.py
    clients/
      __init__.py
      llm_client.py
      vlm_client.py
      image_client.py
    agents/
      __init__.py
      main_agent.py
      generator_agent.py
      evaluator_agent.py
      inpaint_agent.py
      editor_agent.py
      refiner_agent.py
  web/
    index.html       # 旧的 Web 前端（已被 PyQt6 GUI 取代，一般可不再使用）
    main.js
```

当前代码库已经实现了多智能体协作的骨架，可以通过 PyQt6 GUI + FastAPI 后端跑通一个从自然语言到图像生成、评估与迭代的闭环流程，后续可以在各 Agent 内逐步替换为真实业务逻辑与更复杂的模型参数。


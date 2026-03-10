from __future__ import annotations

"""
image_edit_agent 一键启动入口。

用法（在项目根目录执行）：

    .venv\Scripts\python.exe -m image_edit_agent

会自动启动 FastAPI 后端，等价于：

    uvicorn image_edit_agent.api:app --reload
"""

import uvicorn


def main() -> None:
    uvicorn.run("image_edit_agent.api:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    main()


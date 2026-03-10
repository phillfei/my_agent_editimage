from __future__ import annotations

"""
基于 PyQt6 的本地图形界面：

1. 登录窗口：让用户填写 config.py 中原先 15-27 行对应的所有配置：
   - ModelScope API Key / Base URL / 三个模型名称
   - Editor 服务 Base URL / API Key
   登录成功后，这些值会直接写入全局 CONFIG 对象，后续各个 Client / Agent 使用。
2. 主控制台窗口：功能上尽量复刻原 web 界面（web/index.html + web/main.js）：
   - 会话列表
   - 文本输入框
   - 流式展示“thinking / event / final”步骤和图片

运行方式示例：
    python -m image_edit_agent.gui_app
"""

import json
import sys
from dataclasses import asdict
from typing import Optional

import requests
from PyQt6 import QtCore, QtGui, QtWidgets

from image_edit_agent.config import CONFIG, AppConfig, ModelScopeConfig, EditorServiceConfig


class LoginDialog(QtWidgets.QDialog):
    """
    登录 / 配置窗口：
    - 不提供任何默认值，全部由用户自己填写。
    - 点击“确定”后，将值写入全局 CONFIG。
    """

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("image_edit_agent 配置")
        self.setModal(True)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QtWidgets.QFormLayout(self)

        # ModelScope 配置
        self.le_ms_api_key = QtWidgets.QLineEdit()
        self.le_ms_api_key.setEchoMode(QtWidgets.QLineEdit.EchoMode.Password)

        self.le_ms_base_url = QtWidgets.QLineEdit()

        self.le_llm_model = QtWidgets.QLineEdit()
        self.le_vlm_model = QtWidgets.QLineEdit()
        self.le_image_model = QtWidgets.QLineEdit()

        # Editor 服务配置
        self.le_editor_base_url = QtWidgets.QLineEdit()
        self.le_editor_api_key = QtWidgets.QLineEdit()
        self.le_editor_api_key.setEchoMode(QtWidgets.QLineEdit.EchoMode.Password)

        layout.addRow("ModelScope API Key：", self.le_ms_api_key)
        layout.addRow("ModelScope Base URL：", self.le_ms_base_url)
        layout.addRow("LLM 模型名称：", self.le_llm_model)
        layout.addRow("VLM 模型名称：", self.le_vlm_model)
        layout.addRow("图像模型名称：", self.le_image_model)
        layout.addRow("Editor Base URL：", self.le_editor_base_url)
        layout.addRow("Editor API Key：", self.le_editor_api_key)

        btn_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        btn_box.accepted.connect(self._on_accept)
        btn_box.rejected.connect(self.reject)
        layout.addRow(btn_box)

    def _on_accept(self) -> None:
        # 简单必填校验：ModelScope API Key / Base URL / 图像模型必须填写
        if not self.le_ms_api_key.text().strip():
            QtWidgets.QMessageBox.warning(self, "提示", "请填写 ModelScope API Key")
            return
        if not self.le_ms_base_url.text().strip():
            QtWidgets.QMessageBox.warning(self, "提示", "请填写 ModelScope Base URL")
            return
        if not self.le_image_model.text().strip():
            QtWidgets.QMessageBox.warning(self, "提示", "请填写图像模型名称")
            return

        # 将值写入全局 CONFIG
        CONFIG.modelscope.api_key = self.le_ms_api_key.text().strip()
        CONFIG.modelscope.base_url = self.le_ms_base_url.text().strip()
        CONFIG.modelscope.llm_model = self.le_llm_model.text().strip() or CONFIG.modelscope.llm_model
        CONFIG.modelscope.vlm_model = self.le_vlm_model.text().strip() or CONFIG.modelscope.vlm_model
        CONFIG.modelscope.image_model = self.le_image_model.text().strip()

        CONFIG.editor_service.base_url = self.le_editor_base_url.text().strip() or CONFIG.editor_service.base_url
        CONFIG.editor_service.api_key = self.le_editor_api_key.text().strip() or CONFIG.editor_service.api_key

        self.accept()


class Session:
    def __init__(self, session_id: str, title: str = "新会话") -> None:
        self.id = session_id
        self.title = title
        self.history: list[dict] = []  # 与 web/main.js 对齐：{kind: "user"|"step", payload: any}


class StreamWorker(QtCore.QThread):
    """
    后端 /api/chat/stream 的调用线程，避免阻塞 UI。
    """

    step_received = QtCore.pyqtSignal(str, dict)  # session_id, step
    error_occurred = QtCore.pyqtSignal(str)  # 错误信息

    def __init__(self, api_base: str, session_id: str, user_goal: str, parent=None) -> None:
        super().__init__(parent)
        self.api_base = api_base.rstrip("/")
        self.session_id = session_id
        self.user_goal = user_goal

    def run(self) -> None:
        try:
            body = {"session_id": self.session_id, "user_goal": self.user_goal}
            resp = requests.post(
                f"{self.api_base}/api/chat/stream",
                json=body,
                stream=True,
                timeout=600,
            )
            resp.raise_for_status()

            buffer = ""
            for chunk in resp.iter_content(chunk_size=None):
                if not chunk:
                    continue
                try:
                    text = chunk.decode("utf-8")
                except Exception:
                    continue
                buffer += text
                parts = buffer.split("\n\n")
                buffer = parts.pop() or ""
                for item in parts:
                    if not item.startswith("data:"):
                        continue
                    json_str = item.replace("data:", "", 1).strip()
                    if not json_str:
                        continue
                    try:
                        step = json.loads(json_str)
                        self.step_received.emit(self.session_id, step)
                    except Exception:
                        continue
        except Exception as e:
            self.error_occurred.emit(str(e))


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, api_base: str = "http://127.0.0.1:8000", parent=None) -> None:
        super().__init__(parent)
        self.api_base = api_base.rstrip("/")
        self.setWindowTitle("image_edit_agent 控制台 (PyQt6)")
        self.resize(1100, 720)

        self.sessions: dict[str, Session] = {}
        self.current_session_id: Optional[str] = None
        self._workers: list[StreamWorker] = []

        self._build_ui()

    # ---------- UI ----------
    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)

        root_layout = QtWidgets.QVBoxLayout(central)

        # 顶部栏
        top_bar = QtWidgets.QHBoxLayout()
        title_label = QtWidgets.QLabel("image_edit_agent 控制台")
        title_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        badge_label = QtWidgets.QLabel("多智能体 · 闭环生成")
        badge_label.setStyleSheet(
            "border-radius: 10px; padding: 2px 8px; background:#1f2937; color:#9ca3af; font-size:11px;"
        )
        top_left = QtWidgets.QHBoxLayout()
        top_left.addWidget(title_label)
        top_left.addWidget(badge_label)
        top_left.addStretch(1)

        btn_new_session = QtWidgets.QPushButton("新建会话")
        btn_new_session.clicked.connect(self.on_new_session_clicked)

        top_bar.addLayout(top_left)
        top_bar.addWidget(btn_new_session)
        root_layout.addLayout(top_bar)

        # 主布局：左侧会话列表 + 右侧内容
        splitter = QtWidgets.QSplitter()
        splitter.setOrientation(QtCore.Qt.Orientation.Horizontal)

        # 左侧：会话列表
        left_widget = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_widget)
        lbl_sessions = QtWidgets.QLabel("会话列表")
        lbl_sessions.setStyleSheet("font-size:12px; color:#9ca3af;")
        self.list_sessions = QtWidgets.QListWidget()
        self.list_sessions.currentItemChanged.connect(self.on_session_changed)
        left_layout.addWidget(lbl_sessions)
        left_layout.addWidget(self.list_sessions)

        # 右侧：对话流 + 输入框
        right_widget = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_widget)

        self.te_stream = QtWidgets.QTextEdit()
        self.te_stream.setReadOnly(True)
        right_layout.addWidget(self.te_stream, stretch=1)

        input_layout = QtWidgets.QHBoxLayout()
        self.te_input = QtWidgets.QPlainTextEdit()
        self.te_input.setPlaceholderText("输入你的图像需求，例如：左边一个红苹果，右边一个绿色梨，放在木桌上。")
        self.te_input.setFixedHeight(80)
        btn_send = QtWidgets.QPushButton("发送")
        btn_send.clicked.connect(self.on_send_clicked)
        input_layout.addWidget(self.te_input, stretch=1)
        input_layout.addWidget(btn_send)
        right_layout.addLayout(input_layout)

        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        root_layout.addWidget(splitter, stretch=1)

    # ---------- 事件处理 ----------
    def on_new_session_clicked(self) -> None:
        try:
            resp = requests.post(f"{self.api_base}/api/session/new", timeout=10)
            resp.raise_for_status()
            data = resp.json()
            sid = data["session_id"]
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "错误", f"创建会话失败：{e}")
            return

        session = Session(session_id=sid, title="新会话")
        self.sessions[sid] = session

        item = QtWidgets.QListWidgetItem(f"{session.title} ({sid[:8]})")
        item.setData(QtCore.Qt.ItemDataRole.UserRole, sid)
        self.list_sessions.addItem(item)
        self.list_sessions.setCurrentItem(item)

    def on_session_changed(
        self,
        current: Optional[QtWidgets.QListWidgetItem],
        previous: Optional[QtWidgets.QListWidgetItem],
    ) -> None:
        if not current:
            self.current_session_id = None
            self.te_stream.clear()
            return
        sid = current.data(QtCore.Qt.ItemDataRole.UserRole)
        self.current_session_id = sid
        self.render_history()

    def on_send_clicked(self) -> None:
        text = self.te_input.toPlainText().strip()
        if not text:
            return
        self.te_input.clear()

        # 如果还没有会话，自动创建一个
        if not self.current_session_id:
            self.on_new_session_clicked()
            if not self.current_session_id:
                return

        ses = self.sessions.get(self.current_session_id)
        if ses:
            ses.history.append({"kind": "user", "payload": text})

        self.append_line(f"你：{text}", color="#a855f7")

        worker = StreamWorker(self.api_base, self.current_session_id, text)
        worker.step_received.connect(self.on_step_received)
        worker.error_occurred.connect(self.on_stream_error)
        worker.finished.connect(lambda: self._workers.remove(worker) if worker in self._workers else None)
        self._workers.append(worker)
        worker.start()

    # ---------- 流式回调 ----------
    @QtCore.pyqtSlot(str, dict)
    def on_step_received(self, session_id: str, step: dict) -> None:
        ses = self.sessions.get(session_id)
        if not ses:
            return
        ses.history.append({"kind": "step", "payload": step})
        if session_id == self.current_session_id:
            self.render_history()

    @QtCore.pyqtSlot(str)
    def on_stream_error(self, msg: str) -> None:
        QtWidgets.QMessageBox.warning(self, "流式错误", msg)

    # ---------- 渲染 ----------
    def append_line(self, text: str, color: str = "#e5e7eb") -> None:
        cursor = self.te_stream.textCursor()
        cursor.movePosition(QtGui.QTextCursor.MoveOperation.End)
        fmt = QtGui.QTextCharFormat()
        fmt.setForeground(QtGui.QColor(color))
        cursor.insertText(text + "\n", fmt)
        self.te_stream.setTextCursor(cursor)
        self.te_stream.ensureCursorVisible()

    def render_history(self) -> None:
        self.te_stream.clear()
        if not self.current_session_id:
            return
        ses = self.sessions.get(self.current_session_id)
        if not ses:
            return

        for item in ses.history:
            kind = item.get("kind")
            if kind == "user":
                self.append_line(f"你：{item.get('payload')}", color="#a855f7")
            elif kind == "step":
                step = item.get("payload") or {}
                stype = step.get("type")
                content = step.get("content", "")
                reason_ctx = step.get("reason_context") or ""
                images = step.get("images") or []

                if stype == "thinking":
                    self.append_line(f"🧠 {content}", color="#9ca3af")
                    if reason_ctx:
                        for line in str(reason_ctx).splitlines():
                            self.append_line("  " + line, color="#9ca3af")
                elif stype == "event":
                    self.append_line(f"📌 {content}", color="#e5e7eb")
                    if images:
                        self.append_line(f"  [图片共 {len(images)} 张，可在 outputs 目录查看]", color="#e5e7eb")
                elif stype == "final":
                    self.append_line(f"✅ {content}", color="#e5e7eb")
                    if images:
                        self.append_line(f"  [最终图片共 {len(images)} 张，可在 outputs 目录查看]", color="#e5e7eb")
                    if reason_ctx:
                        self.append_line(f"⚠️ reason: {reason_ctx}", color="#f97316")


def run_gui(api_base: str = "http://127.0.0.1:8000") -> None:
    """
    启动 PyQt6 GUI：
    1. 弹出登录/配置窗口，让用户填写所有关键信息；
    2. 打开主控制台窗口，复刻原 web 前端逻辑。
    """
    app = QtWidgets.QApplication(sys.argv)

    # 登录 / 配置对话框（必须成功才能继续）
    dlg = LoginDialog()
    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return

    win = MainWindow(api_base=api_base)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    run_gui()


const API_BASE = "http://127.0.0.1:8000";

let currentSessionId = null;
// sessionId -> { id, title, history: [{kind: "user"|"step", payload: any}] }
const sessions = new Map();

const elSessionList = document.getElementById("session-list");
const elStream = document.getElementById("stream");
const elPrompt = document.getElementById("prompt");
const elSend = document.getElementById("send");
const elNewSession = document.getElementById("new-session");

function appendLine(html) {
  const div = document.createElement("div");
  div.innerHTML = html;
  elStream.appendChild(div);
  elStream.scrollTop = elStream.scrollHeight;
}

function renderHistory(sessionId) {
  elStream.innerHTML = "";
  const ses = sessions.get(sessionId);
  if (!ses || !ses.history) return;
  for (const item of ses.history) {
    if (item.kind === "user") {
      appendLine(`<div style="margin-bottom:4px;color:#a855f7">你：${item.payload}</div>`);
    } else if (item.kind === "step") {
      const step = item.payload;
      if (step.type === "thinking") {
        appendLine(`<div class="thinking">🧠 ${step.content}</div>`);
        if (step.reason_context) {
          appendLine(
            `<div class="thinking" style="margin-left:12px;color:#9ca3af;white-space:pre-wrap;">${step.reason_context}</div>`
          );
        }
      } else if (step.type === "event") {
        appendLine(`<div class="event">📌 ${step.content}</div>`);
        // event 类型也可能包含图片
        if (step.images && step.images.length) {
          let html = `<div class="images">`;
          for (const img of step.images) {
            const imgUrl = img.startsWith("http") ? img : `${API_BASE}${img}`;
            html += `<img src="${imgUrl}" alt="result" />`;
          }
          html += `</div>`;
          appendLine(html);
        }
      } else if (step.type === "final") {
        let html = `<div class="final">✅ ${step.content}`;
        if (step.images && step.images.length) {
          html += `<div class="images">`;
          for (const img of step.images) {
            // 如果图片路径是相对路径，补全为完整 URL
            const imgUrl = img.startsWith("http") ? img : `${API_BASE}${img}`;
            html += `<img src="${imgUrl}" alt="result" />`;
          }
          html += `</div>`;
        }
        html += `</div>`;
        appendLine(html);
        if (step.reason_context) {
          appendLine(
            `<div class="event" style="margin-left:12px;color:#f97316;white-space:pre-wrap;">⚠️ reason: ${step.reason_context}</div>`
          );
        }
      }
    }
  }
}

function setActiveSession(id) {
  currentSessionId = id;
  for (const child of elSessionList.children) {
    child.classList.toggle("active", child.dataset.id === id);
  }
  renderHistory(id);
}

function renderSessions() {
  elSessionList.innerHTML = "";
  for (const [id, ses] of sessions.entries()) {
    const div = document.createElement("div");
    div.className = "session-item" + (id === currentSessionId ? " active" : "");
    div.dataset.id = id;
    div.innerHTML = `
      <div>${ses.title || "未命名会话"}</div>
      <small>${id.slice(0, 8)}</small>
    `;
    div.onclick = () => {
      setActiveSession(id);
    };
    elSessionList.appendChild(div);
  }
}

async function newSession() {
  const resp = await fetch(`${API_BASE}/api/session/new`, {
    method: "POST",
  });
  const data = await resp.json();
  const id = data.session_id;
  sessions.set(id, { id, title: "新会话", history: [] });
  setActiveSession(id);
  renderSessions();
}

async function send() {
  const text = elPrompt.value.trim();
  if (!text) return;

  elPrompt.value = "";

  // 如果没有选择会话，则自动新建一个，这样用户可以显式点击“新建会话”来区分 memory
  if (!currentSessionId) {
    await newSession();
  }

  const ses = sessions.get(currentSessionId);
  if (ses) {
    ses.history.push({ kind: "user", payload: text });
  }
  appendLine(`<div style="margin-bottom:4px;color:#a855f7">你：${text}</div>`);

  const body = {
    session_id: currentSessionId,
    user_goal: text,
  };

  const res = await fetch(`${API_BASE}/api/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  function handleStep(step) {
    const ses = sessions.get(currentSessionId);
    if (ses) {
      ses.history.push({ kind: "step", payload: step });
    }
    // 只渲染当前会话的历史（当前会话才会收到流）
    if (currentSessionId) {
      renderHistory(currentSessionId);
    }
  }

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() || "";
    for (const chunk of parts) {
      if (!chunk.startsWith("data:")) continue;
      const jsonStr = chunk.replace(/^data:\s*/, "");
      try {
        const step = JSON.parse(jsonStr);
        handleStep(step);
      } catch (e) {
        console.error("parse step error", e, jsonStr);
      }
    }
  }
}

elSend.onclick = send;
elPrompt.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    send();
  }
});

elNewSession.onclick = async () => {
  await newSession();
};

// 初始：不自动创建会话，让用户选择是“新建会话”还是先发一条再自动建


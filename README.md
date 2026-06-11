# Agent项目（FastAPI + SSE + MCP）

这是一个以“智能体问答 + Agentic RAG”为核心的后端项目，当前代码中已经包含：

- FastAPI HTTP 接口
- SSE 流式输出接口
- MCP Server（可通过工具调用能力）
- 知识库入库与检索（Chroma + BM25 + Rerank）

---

## 1. 项目现在实现了什么？

### 1.1 FastAPI
已实现。`backend/main.py` 会创建并挂载路由：

- `GET /healthz` 健康检查
- `POST /v1/chat` 普通问答
- `POST /v1/chat/stream` SSE 流式问答
- `POST /v1/rag/summarize` RAG 总结
- `POST /v1/knowledge/ingest` 知识入库
- `GET /metrics` 监控指标（需 API Key）

### 1.2 SSE（Server-Sent Events）
已实现。`/v1/chat/stream` 返回 `text/event-stream`，服务端以 `data: ...\n\n` 形式持续推送分片，结束时推送 `event: done`。

### 1.3 MCP
已实现。`mcp_server/server.py` 中使用 `FastMCP` 注册了多个工具，并导出了 HTTP/SSE 可部署的 ASGI 应用：

- `rag_summarize`
- `get_user_location`
- `get_weather`
- `get_current_time_all`
- `calculate_relative_date`
- `get_user_id`
- `fetch_external_data`
- `knowledge_ingest`

并提供 `GET /healthz` 自定义健康检查。

---

## 2. 环境准备

## 2.1 Python 版本建议

建议 Python `3.10` 或 `3.11`。

## 2.2 安装依赖

```bash
pip install -r requirements.txt
```

> 首次安装 `sentence-transformers/transformers` 可能较慢，属正常。

## 2.3 配置环境变量

在项目根目录新建 `.env`（至少建议包含以下内容）：

```env
# FastAPI 鉴权（可选，不填表示关闭）
API_KEY=

# 基础服务
FASTAPI_HOST=0.0.0.0
FASTAPI_PORT=8000
LOG_LEVEL=INFO

# 模型与外部 API（按需）
DASHSCOPE_API_KEY=你的key
AMAP_KEY=你的key
TAVILY_API_KEY=你的key
```

说明：

- `DASHSCOPE_API_KEY`：模型/embedding 调用所需（核心）
- `AMAP_KEY`：定位与天气工具所需
- `TAVILY_API_KEY`：联网搜索节点所需
- `API_KEY`：如果设置了，调用业务接口需要请求头 `X-API-Key`

---

## 3. 启动方式

### 3.1 启动 FastAPI 后端

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

启动后可访问：

- 文档页：`http://127.0.0.1:8000/docs`
- 健康检查：`http://127.0.0.1:8000/healthz`

### 3.2 启动 MCP Server

建议单独开一个终端：

```bash
uvicorn mcp_server.server:app --host 0.0.0.0 --port 8001 --reload
```

健康检查：`http://127.0.0.1:8001/healthz`

---

## 4. 快速体验 FastAPI / SSE / MCP

## 4.1 普通问答（FastAPI）

```bash
curl -X POST "http://127.0.0.1:8000/v1/chat" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: 你的API_KEY(如有配置)" \
  -d '{"question":"你好，给我一段扫地机保养建议","deep_thought":false,"user_location":"深圳(440300)"}'
```

## 4.2 流式问答（SSE）

```bash
curl -N -X POST "http://127.0.0.1:8000/v1/chat/stream" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: 你的API_KEY(如有配置)" \
  -d '{"question":"结合天气和地区给我使用建议","deep_thought":true,"user_location":"深圳(440300)"}'
```

你会看到服务端持续输出：

- `data: ...`
- 最后 `event: done` + `data: [DONE]`

## 4.3 MCP 功能体验建议

MCP 通常通过支持 MCP 的客户端进行调用。即使暂未接 MCP 客户端，你也可先通过以下方式确认服务运行：

1. 启动 `mcp_server.server:app`
2. 打开 `http://127.0.0.1:8001/healthz` 查看环境变量状态
3. 再在 MCP 客户端中接入该 server，尝试调用：
   - `get_current_time_all`
   - `get_user_location`
   - `get_weather`
   - `knowledge_ingest`
   - `rag_summarize`

---

## 5. 推荐学习路径（面向你要学的 FastAPI/SSE/MCP）

建议按“从接口到协议再到工程化”的顺序：

1. **先学 FastAPI 基础**
   - 路由、请求模型、依赖注入、异常处理、中间件
   - 在本项目中对应 `backend/main.py`、`backend/api/*.py`

2. **再学 SSE 实战**
   - 理解 `StreamingResponse` 与 `text/event-stream`
   - 观察 `/v1/chat/stream` 的生成器如何逐块 `yield`
   - 自己改造：加心跳、断线重连标识、event 类型区分

3. **再学 MCP 工具化**
   - 理解“把能力封装成可被模型调用的工具”
   - 看 `mcp_server/server.py` 的 `@mcp.tool`
   - 看 `mcp_server/tools.py` 如何桥接到现有业务工具链

4. **最后看系统价值**
   - FastAPI：标准化 API 层，便于前端/第三方集成
   - SSE：提升实时交互体验（边生成边显示）
   - MCP：让客户端统一接入“可调用工具生态”

---

## 6. 这些功能的意义（为什么值得学）

- **FastAPI**：高性能、类型友好、文档自动化，适合快速搭建 AI 后端。
- **SSE**：对话式产品体验关键能力，能显著降低用户等待焦虑。
- **MCP**：把“模型能力”升级为“模型 + 工具 +外部系统”的可编排能力，是 AI 应用走向生产的重要接口标准之一。

---

## 7. 常见问题排查

1. `401 Unauthorized`
   - 你配置了 `API_KEY`，但请求头没带 `X-API-Key`。

2. 定位/天气返回未知
   - 检查 `AMAP_KEY` 是否有效。

3. 联网搜索不可用
   - 检查 `TAVILY_API_KEY`。

4. 模型调用失败
   - 检查 `DASHSCOPE_API_KEY`。

5. 首次启动慢
   - 重排模型或依赖首次下载导致。

---

## 8. 测试

```bash
pytest -q
```

---

如果你愿意，我下一步可以再给你补一份：

- `.env.example`（可直接复制填写）
- `start_backend.bat` / `start_mcp.bat`（Windows 一键启动）
- 一份“FastAPI/SSE/MCP 学习任务清单（7天版）”

import os


def _get_env(name: str, default: str | None = None) -> str | None:
    v = os.getenv(name)
    if v is None or v == "":
        return default
    return v


class Settings:
    """
    轻量配置：避免引入额外 settings 依赖，全部从环境变量读取。
    """

    def __init__(self) -> None:
        self.api_key: str | None = _get_env("API_KEY")
        self.log_level: str = _get_env("LOG_LEVEL", "INFO") or "INFO"

        self.host: str = _get_env("FASTAPI_HOST", "0.0.0.0") or "0.0.0.0"
        self.port: int = int(_get_env("FASTAPI_PORT", "8000") or "8000")

        # 运行模式：learn(学习/本地稳定优先) | prod(效果优先)
        self.run_mode: str = (_get_env("RUN_MODE", "learn") or "learn").lower()

        # 统一外部请求超时（秒）
        self.external_request_timeout_sec: float = float(
            _get_env("EXTERNAL_REQUEST_TIMEOUT_SEC", "8") or "8"
        )

        # 启动时是否执行组件预热自检（默认开启）
        self.startup_self_check: bool = (_get_env("STARTUP_SELF_CHECK", "1") == "1")

        # MCP 连接模式：local=直接导入本地 MCP 工具；http=通过独立 MCP Server 调用
        self.mcp_mode: str = (_get_env("MCP_MODE", "local") or "local").lower()
        self.mcp_server_base_url: str = _get_env(
            "MCP_SERVER_BASE_URL", "http://127.0.0.1:8001"
        ) or "http://127.0.0.1:8001"


settings = Settings()


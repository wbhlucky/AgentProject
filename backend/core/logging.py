import logging
import sys
import uuid
from contextvars import ContextVar


request_id_ctx: ContextVar[str | None] = ContextVar("request_id", default=None)
#  创建一个线程/协程安全且跨调用链共享的“全局变量”
#  简单来说，它的作用是在当前请求的处理流程中，随时随地都能获取或修改同一个 request_id（请求 ID），而不会跟并发的其他请求搞混。
#  使用 ContextVar 存每个请求的 request_id

def get_request_id() -> str | None:
    return request_id_ctx.get()


def set_request_id(rid: str | None):
    return request_id_ctx.set(rid)


def reset_request_id(token) -> None:
    request_id_ctx.reset(token)


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id() or "-"
        return True


def configure_logging(level: str = "INFO") -> None:
    # Windows 控制台下尽量统一 UTF-8 输出，减少中文乱码
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s request_id=%(request_id)s %(name)s - %(message)s",
    )

    request_id_filter = RequestIdFilter()
    root = logging.getLogger()

    # Keep this for logs emitted directly by root.
    root.addFilter(request_id_filter)

    # Attach to handlers so logs from child loggers (e.g. httpx/uvicorn)
    # also receive request_id before formatting.
    for handler in root.handlers:
        handler.addFilter(request_id_filter)


def new_request_id() -> str:
    return uuid.uuid4().hex


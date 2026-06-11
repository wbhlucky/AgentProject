from fastapi import HTTPException


class AppError(HTTPException):
    def __init__(self, *, status_code: int, code: str, message: str):
        super().__init__(
            status_code=status_code,
            detail={"code": code, "message": message},
        )


def bad_request(code: str, message: str) -> AppError:
    return AppError(status_code=400, code=code, message=message)


def unauthorized(code: str, message: str) -> AppError:
    return AppError(status_code=401, code=code, message=message)


def internal_error(code: str, message: str) -> AppError:
    return AppError(status_code=500, code=code, message=message)


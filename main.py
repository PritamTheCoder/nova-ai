"""Run NOVA: uv run python main.py"""

import uvicorn

from nova_avatar.application import configure_logging, create_app
from nova_avatar.config import load_settings


def main() -> None:
    settings = load_settings()
    configure_logging()
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_config=None)


if __name__ == "__main__":
    main()

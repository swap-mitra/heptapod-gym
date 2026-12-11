"""OpenEnv entry point (openenv.yaml, Dockerfile). The app lives in heptapod_gym.server, so the
installed package can serve it too (`uv run server`)."""

from heptapod_gym.server import app
from heptapod_gym.server import main as _serve

__all__ = ["app", "main"]


def main(host: str = "0.0.0.0", port: int = 8000) -> None:
    _serve(host, port)


if __name__ == "__main__":
    main()

import uvicorn

from .webapp import app


def main() -> None:
    uvicorn.run(app, host="127.0.0.1", port=8060)


if __name__ == "__main__":
    main()



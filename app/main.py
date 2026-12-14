from fastapi import FastAPI

app = FastAPI(title="AskAvatar")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router, lifecycle
from app.core.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Sweep once at boot to clear anything a previous process left behind,
    # then run the periodic sweeper for as long as the app is alive.
    swept = lifecycle.sweep_expired()
    if swept:
        print(f"[lifecycle] startup sweep removed {swept} stale file(s)")
    lifecycle.start()
    try:
        yield
    finally:
        await lifecycle.stop()


app = FastAPI(
    lifespan=lifespan,
    title=settings.app_name,
    description="Turn your clips into glitch-art visuals. See what cameras see about you.",
    version="1.0.0",
    docs_url="/docs" if settings.debug else None,
    redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")


# For local development: python -m app.main
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)


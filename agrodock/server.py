# -*- coding: utf-8 -*-
"""Standalone FastAPI server entrypoint for AgroDock docking, mutation scan, and mechanism audit."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agrodock import BRAND, __version__
from agrodock.profiles import resolve_profiles
from agrodock.runtime import ensure_runtime_paths, verify_freeze_integrity

ensure_runtime_paths()


def create_app() -> FastAPI:
    app = FastAPI(
        title="AgroDock API",
        description="AgroDock cross-model physical arbitration docking, resistance mutation scan, and agricultural mechanism audit API",
        version=__version__,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/")
    async def root():
        return {
            "brand": BRAND,
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
            "endpoints": {
                "profiles": "/api/agro/profiles",
                "demo_cases": "/api/agro/demo-cases",
                "docking": "/api/run-docking",
                "mutation_scan": "/api/agro/mutation-scan",
                "mechanism_audit": "/api/agro/mech-audit",
            },
        }

    @app.get("/health")
    async def health():
        prof = resolve_profiles("auto")
        freeze = verify_freeze_integrity()
        return {
            "status": "ok",
            "brand": BRAND,
            "version": __version__,
            "effective_profile": prof["effective_profile"],
            "effective_name": prof["effective_name"],
            "freeze_sha_matched": bool(freeze.get("ok")),
        }

    from routers.agro_workbench import router as agro_router
    app.include_router(agro_router, prefix="/api", tags=["AgroDock"])

    from routers.docking import router as docking_router
    app.include_router(docking_router, prefix="/api", tags=["AgroDock-Docking"])

    # 服务重启后恢复磁盘已保存的历史对接与突变验证任务，防止刷新后覆盖清空
    try:
        from app.core.tasks import load_tasks_db
        load_tasks_db()
    except Exception:
        pass

    return app


app = create_app()

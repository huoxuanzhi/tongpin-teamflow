from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, Form, Request
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .config import Settings
from .llm import DeepSeekClient
from .teamflow import TeamFlowStore
from .timefmt import to_beijing


PACKAGE_ROOT = Path(__file__).resolve().parent
DEMO_USER = {
    "display_name": "演示队长",
    "role": "admin",
    "class_name": "",
}


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved = settings or Settings.from_env()
    completion = None
    if resolved.use_llm_judge and resolved.deepseek_api_key:
        completion = DeepSeekClient(
            api_key=resolved.deepseek_api_key,
            base_url=resolved.deepseek_base_url,
            model=resolved.deepseek_model,
        )
    store = TeamFlowStore(
        resolved.data_dir / "teamflow.sqlite3",
        embedding_model=resolved.embedding_model,
        candidate_limit=resolved.candidate_limit,
        use_llm_judge=resolved.use_llm_judge,
        completion_client=completion,
    )
    app = FastAPI(
        title="Tongpin TeamFlow",
        docs_url="/api/docs",
        redoc_url=None,
    )
    app.state.store = store
    app.state.settings = resolved
    templates = Jinja2Templates(directory=str(PACKAGE_ROOT / "templates"))
    templates.env.filters["bjtime"] = to_beijing
    app.mount(
        "/static",
        StaticFiles(directory=PACKAGE_ROOT / "static"),
        name="static",
    )

    def render(
        request: Request,
        template: str,
        *,
        summary: dict | None = None,
        **context: object,
    ) -> HTMLResponse:
        return templates.TemplateResponse(
            request=request,
            name=template,
            context={
                "request": request,
                "user": DEMO_USER,
                "summary": summary or store.project_summary(),
                **context,
            },
        )

    def redirect(path: str, message: str = "", error: str = "") -> RedirectResponse:
        params = []
        if message:
            params.append("message=" + quote(message))
        if error:
            params.append("error=" + quote(error))
        target = path
        if params:
            target += ("&" if "?" in target else "?") + "&".join(params)
        return RedirectResponse(target, status_code=303)

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/team", status_code=303)

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "embedding_provider": store.embedding_provider.name,
                "llm_judge": store.llm_judge_enabled,
            }
        )

    @app.get("/team", response_class=HTMLResponse)
    def dashboard(request: Request) -> HTMLResponse:
        return render(
            request,
            "team_dashboard.html",
            page_title="小队作战台",
        )

    @app.get("/team/tasks/{task_id}", response_class=HTMLResponse)
    def task_detail(request: Request, task_id: str) -> HTMLResponse:
        task = store.get_task(task_id)
        if task is None:
            return Response("Task not found", status_code=404)
        return render(
            request,
            "team_task.html",
            task=task,
            page_title=task["title"],
        )

    @app.get("/team/settings", response_class=HTMLResponse)
    def settings(request: Request) -> HTMLResponse:
        return render(
            request,
            "team_settings.html",
            project=store.get_project(),
            members=store.list_members(),
            tasks=store.list_tasks(),
            page_title="项目设置",
        )

    @app.post("/team/settings/project")
    def settings_project(
        title: str = Form(...),
        objective: str = Form(...),
        success_criteria: str = Form(""),
        due_at: str = Form(...),
    ) -> RedirectResponse:
        project = store.get_project()
        if project is None:
            return redirect("/team/settings", error="项目不存在。")
        try:
            store.update_project_settings(
                project_id=str(project["id"]),
                title=title,
                objective=objective,
                success_criteria=success_criteria,
                due_at=due_at,
            )
        except ValueError as exc:
            return redirect("/team/settings", error=str(exc))
        return redirect("/team/settings", "项目目标已更新。")

    @app.post("/team/settings/tasks")
    async def settings_tasks(request: Request) -> RedirectResponse:
        project = store.get_project()
        if project is None:
            return redirect("/team/settings", error="项目不存在。")
        form = await request.form()
        task_ids = [str(item) for item in form.getlist("task_ids")]
        payload = []
        try:
            for task_id in task_ids:
                payload.append(
                    {
                        "id": task_id,
                        "title": str(form.get(f"title_{task_id}") or ""),
                        "definition_of_done": str(
                            form.get(f"definition_{task_id}") or ""
                        ),
                        "next_action": str(
                            form.get(f"next_{task_id}") or ""
                        ),
                        "owner_id": str(
                            form.get(f"owner_{task_id}") or ""
                        ),
                        "weight": float(
                            form.get(f"weight_{task_id}") or 0
                        ),
                        "planned_progress": (
                            float(form.get(f"planned_{task_id}") or 0)
                            / 100
                        ),
                        "due_at": str(form.get(f"due_{task_id}") or ""),
                        "keywords": str(
                            form.get(f"keywords_{task_id}") or ""
                        ),
                    }
                )
            store.update_task_settings(
                project_id=str(project["id"]),
                tasks=payload,
            )
        except (TypeError, ValueError) as exc:
            return redirect("/team/settings", error=str(exc))
        return redirect("/team/settings", "任务参数已保存并归一化。")

    @app.post("/team/settings/members")
    def settings_member(
        name: str = Form(...),
        role_label: str = Form(...),
    ) -> RedirectResponse:
        try:
            member = store.add_member(name=name, role_label=role_label)
        except ValueError as exc:
            return redirect("/team/settings", error=str(exc))
        return redirect(
            "/team/settings",
            f"已添加成员 {member['name']}。",
        )

    @app.post("/team/settings/tasks/new")
    def settings_task_new(
        title: str = Form(...),
        definition_of_done: str = Form(...),
        next_action: str = Form(""),
        owner_id: str = Form(...),
        weight_percent: float = Form(10),
        planned_percent: float = Form(0),
        due_at: str = Form(""),
        keywords: str = Form(""),
    ) -> RedirectResponse:
        project = store.get_project()
        if project is None:
            return redirect("/team/settings", error="项目不存在。")
        try:
            task = store.add_task(
                project_id=str(project["id"]),
                title=title,
                definition_of_done=definition_of_done,
                next_action=next_action,
                owner_id=owner_id,
                weight_percent=weight_percent,
                planned_percent=planned_percent,
                due_at=due_at,
                keywords=keywords,
            )
        except ValueError as exc:
            return redirect("/team/settings", error=str(exc))
        return redirect(
            "/team/settings",
            f"已添加任务 {task['title']}，权重已重新归一化。",
        )

    @app.get("/team/inbox", response_class=HTMLResponse)
    def inbox(request: Request, thread_id: str = "") -> HTMLResponse:
        threads = store.list_threads()
        selected = next(
            (thread for thread in threads if thread["id"] == thread_id),
            threads[0] if threads else None,
        )
        messages = (
            store.list_messages(str(selected["id"])) if selected else []
        )
        return render(
            request,
            "team_inbox.html",
            threads=threads,
            selected_thread=selected,
            messages=messages,
            page_title="沟通抽取",
        )

    @app.post("/team/messages")
    def ingest(
        thread_id: str = Form(...),
        sender_id: str = Form(...),
        raw_text: str = Form(...),
    ) -> RedirectResponse:
        try:
            result = store.ingest_message(
                thread_id=thread_id,
                sender_id=sender_id,
                raw_text=raw_text,
            )
        except ValueError as exc:
            return redirect(
                f"/team/inbox?thread_id={quote(thread_id)}",
                error=str(exc),
            )
        return redirect(
            "/team/review",
            f"已抽取候选：{result['claim']}",
        )

    @app.get("/team/review", response_class=HTMLResponse)
    def review(request: Request) -> HTMLResponse:
        return render(
            request,
            "team_review.html",
            pending=store.list_pending(),
            page_title="待确认抽取",
        )

    @app.post("/team/review/{extraction_id}")
    def review_submit(
        extraction_id: str,
        decision: str = Form(...),
    ) -> RedirectResponse:
        try:
            result = store.review_extraction(
                extraction_id,
                decision=decision,
                reviewer="演示队长",
            )
        except ValueError as exc:
            return redirect("/team/review", error=str(exc))
        if result is None:
            return redirect("/team/review", error="候选事实不存在。")
        return redirect("/team/review", "候选事实状态已更新。")

    @app.get("/team/sync", response_class=HTMLResponse)
    def sync(request: Request) -> HTMLResponse:
        return render(
            request,
            "team_sync.html",
            gaps=store.list_info_gaps(),
            page_title="信息同步",
        )

    @app.post("/team/sync/{extraction_id}")
    def mark_delivered(extraction_id: str) -> RedirectResponse:
        if not store.mark_synced(extraction_id):
            return redirect("/team/sync", error="没有可送达的证据。")
        return redirect("/team/sync", "同步卡已标记为送达，等待确认。")

    @app.post("/team/sync/{extraction_id}/acknowledge")
    def acknowledge(extraction_id: str) -> RedirectResponse:
        if not store.acknowledge_sync(extraction_id):
            return redirect("/team/sync", error="没有可确认的回执。")
        return redirect("/team/sync", "关键角色已确认知情。")

    @app.get("/team/evaluation", response_class=HTMLResponse)
    def evaluation(request: Request) -> HTMLResponse:
        return render(
            request,
            "team_evaluation.html",
            evaluation=store.evaluation(limit=3),
            page_title="裁判评测",
        )

    @app.get("/team/export.json")
    def export() -> Response:
        payload = store.export_payload()
        return Response(
            content=json.dumps(payload, ensure_ascii=False, indent=2),
            media_type="application/json",
            headers={
                "Content-Disposition": (
                    'attachment; filename="tongpin-evidence.json"'
                )
            },
        )

    @app.post("/logout", include_in_schema=False)
    def logout() -> RedirectResponse:
        return RedirectResponse("/team", status_code=303)

    return app


app = create_app()


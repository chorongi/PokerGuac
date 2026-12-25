"""Air-gapped Xvfb + Playwright Chromium FastAPI daemon running inside agent-sandbox."""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import io
import os
from pathlib import Path
import socket
from typing import Any, AsyncIterator, Literal

from fastapi import FastAPI, HTTPException, Query
import httpx
from PIL import Image
from pydantic import BaseModel, ConfigDict

VIEWPORT_WIDTH: int = 1280
VIEWPORT_HEIGHT: int = 800
DEFAULT_POKER_SERVER_URL: str = "http://poker-server:8000"

_VISIBLE_CONTROLS_JS: str = """
() => {
  const isVisible = (el) => {
    for (let cur = el; cur && cur.nodeType === 1; cur = cur.parentElement) {
      if (cur.classList && cur.classList.contains("hidden")) return false;
      const st = window.getComputedStyle(cur);
      if (st.display === "none" || st.visibility === "hidden" || Number(st.opacity) === 0) return false;
    }
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };
  const out = {};
  for (const el of document.querySelectorAll("button, input, select")) {
    const key = el.id || el.getAttribute("data-testid");
    if (!key || !isVisible(el)) continue;
    const r = el.getBoundingClientRect();
    const tag = el.tagName.toLowerCase();
    const entry = {
      id: key, tag,
      x: Math.round(r.left), y: Math.round(r.top),
      width: Math.round(r.width), height: Math.round(r.height),
      center_x: Math.round(r.left + r.width / 2), center_y: Math.round(r.top + r.height / 2),
      disabled: Boolean(el.disabled),
    };
    if (tag === "input" || tag === "select") {
      entry.input_type = el.getAttribute("type") || tag;
      entry.value = String(el.value ?? "");
      if (el.min !== undefined && el.min !== "") entry.min = String(el.min);
      if (el.max !== undefined && el.max !== "") entry.max = String(el.max);
    } else {
      entry.label = String(el.innerText || el.textContent || "").trim().replace(/\\s+/g, " ");
    }
    out[key] = entry;
  }
  return out;
}
"""


_NAVIGATE_READY_JS: str = """
() => {
  if (document.querySelectorAll(".seat-node, .seat").length === 0) return false;
  const imgs = Array.from(document.images);
  if (!imgs.every((img) => img.complete && img.naturalWidth > 0)) return false;
  const wsEl = document.querySelector("#ws-status, .ws-badge, .ws-pill");
  if (wsEl) {
    const txt = (wsEl.textContent || "").trim().toLowerCase();
    if (txt.startsWith("connecting") || wsEl.classList.contains("ws-disconnected")) return false;
  }
  if (document.fonts) {
    const faces = Array.from(document.fonts);
    for (const f of faces) {
      if (f.status === "unloaded") f.load().catch(() => {});
    }
    if (document.fonts.status !== "loaded" || !faces.every((f) => f.status === "loaded")) {
      return false;
    }
  }
  return true;
}
"""

_FLUSH_RENDER_JS: str = """
async () => {
  if (document.fonts) {
    await Promise.all(Array.from(document.fonts).map((f) => f.load().catch(() => {})));
    if (document.fonts.ready) await document.fonts.ready;
  }
  await Promise.all(
    Array.from(document.images).map((img) =>
      typeof img.decode === "function" ? img.decode().catch(() => {}) : Promise.resolve()
    )
  );
  const root = document.getElementById("app-shell") || document.body;
  if (root) {
    const log = document.getElementById("hand-history-log");
    const st = log ? log.scrollTop : 0;
    const prev = root.style.display;
    root.style.display = "none";
    void root.offsetHeight;
    root.style.display = prev;
    void root.offsetHeight;
    if (log) log.scrollTop = st;
  }
  await new Promise((resolve) =>
    requestAnimationFrame(() => requestAnimationFrame(resolve))
  );
}
"""


class NavigateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str
    settle_ms: int = 150


class ActRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action_type: str
    x: int | None = None
    y: int | None = None
    end_x: int | None = None
    end_y: int | None = None
    button: Literal["left", "right", "middle"] | None = "left"
    text: str | None = None
    key: str | None = None
    duration_ms: int | None = None
    settle_ms: int = 80


class _BrowserManager:
    """Manages a persistent Xvfb-backed Playwright Chromium page at 1280x800."""

    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None

    async def ensure_page(self) -> Any:
        if self._page is not None and not self._page.is_closed():
            return self._page
        await self._close_unlocked()
        from playwright.async_api import async_playwright

        executable_path = os.environ.get("CHROMIUM_EXECUTABLE_PATH", "/usr/bin/chromium")
        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(
            executable_path=executable_path,
            headless=False,
            ignore_default_args=["--enable-gpu-rasterization", "--enable-unsafe-swiftshader"],
            args=[
                "--no-sandbox",
                "--disable-gpu",
                "--disable-gpu-compositing",
                "--disable-software-rasterizer",
                "--use-gl=disabled",
                f"--window-size={VIEWPORT_WIDTH},{VIEWPORT_HEIGHT}",
            ],
        )
        self._context = await self._browser.new_context(
            viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
            device_scale_factor=1,
        )
        self._page = await self._context.new_page()
        return self._page

    async def _close_unlocked(self) -> None:
        for obj, method in ((self._context, "close"), (self._browser, "close"), (self._pw, "stop")):
            if obj is not None:
                try:
                    await getattr(obj, method)()
                except Exception:
                    pass
        self._page = self._context = self._browser = self._pw = None

    async def close(self) -> None:
        async with self.lock:
            await self._close_unlocked()


async def _capture_rgb_png_b64(page: Any) -> str:
    raw_bytes: bytes = await page.screenshot(type="png", full_page=False)
    with Image.open(io.BytesIO(raw_bytes)) as img:
        if img.mode == "RGB" and img.size == (VIEWPORT_WIDTH, VIEWPORT_HEIGHT):
            return base64.b64encode(raw_bytes).decode("ascii")
        rgb = img.convert("RGB")
        if rgb.size != (VIEWPORT_WIDTH, VIEWPORT_HEIGHT):
            rgb = rgb.resize((VIEWPORT_WIDTH, VIEWPORT_HEIGHT), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _require_xy(x: int | None, y: int | None, action_type: str) -> tuple[int, int]:
    if x is None or y is None:
        raise HTTPException(status_code=400, detail=f"{action_type} requires integer x and y")
    return int(x), int(y)


def _probe_external_internet(host: str = "1.1.1.1", port: int = 443, timeout: float = 1.0) -> tuple[bool, str]:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return False, "unexpectedly connected to external internet"
    except OSError as exc:
        return True, f"{type(exc).__name__}: {exc}"


def _scan_sandbox_filesystem() -> tuple[bool, bool]:
    ckpt_dirs = (Path("/app/checkpoints"), Path("/sandbox/checkpoints"), Path("/checkpoints"))
    ckpt_found = any(d.exists() and any(d.iterdir()) for d in ckpt_dirs)
    if not ckpt_found:
        for root in (Path("/sandbox"), Path("/app")):
            if root.is_dir() and any(any(root.rglob(ext)) for ext in ("*.pt", "*.ckpt", "*.pth")):
                ckpt_found = True
                break
    engine_found = Path("/app/pokerguac/core").exists() or Path("/sandbox/pokerguac/core").exists()
    return ckpt_found, engine_found


manager = _BrowserManager()


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    async with manager.lock:
        await manager.ensure_page()
    try:
        yield
    finally:
        await manager.close()


app = FastAPI(title="PokerGuac Agent Sandbox Daemon", lifespan=_lifespan)


@app.get("/health")
async def get_health() -> dict[str, Any]:
    async with manager.lock:
        await manager.ensure_page()
    st = os.statvfs("/dev/shm")
    shm_mb = round((st.f_frsize * st.f_blocks) / (1024 * 1024), 2)
    return {"ok": True, "viewport": [VIEWPORT_WIDTH, VIEWPORT_HEIGHT], "display": os.environ.get("DISPLAY"), "shm_total_mb": shm_mb}


@app.post("/navigate")
async def navigate(req: NavigateRequest) -> dict[str, Any]:
    from playwright.async_api import TimeoutError as PlaywrightTimeoutError

    async with manager.lock:
        page = await manager.ensure_page()
        await page.mouse.move(0, 0)
        await page.goto(req.url, wait_until="load")
        if not req.url.startswith("about:"):
            await page.wait_for_selector("#app-shell", state="visible", timeout=10000)
            try:
                await page.wait_for_function(_NAVIGATE_READY_JS, timeout=5000)
            except PlaywrightTimeoutError:
                pass
        await page.mouse.move(0, 0)
        if req.settle_ms > 0:
            await page.wait_for_timeout(req.settle_ms)
        if not req.url.startswith("about:"):
            try:
                await page.evaluate(_FLUSH_RENDER_JS)
            except Exception:
                pass
        return {"ok": True, "url": page.url, "png_b64": await _capture_rgb_png_b64(page)}


@app.post("/act")
async def act(req: ActRequest) -> dict[str, Any]:
    btn = req.button or "left"
    kind = req.action_type
    async with manager.lock:
        page = await manager.ensure_page()
        if kind == "click":
            x, y = _require_xy(req.x, req.y, kind)
            await page.mouse.click(x, y, button=btn)
        elif kind == "double_click":
            x, y = _require_xy(req.x, req.y, kind)
            await page.mouse.dblclick(x, y, button=btn)
        elif kind == "move":
            x, y = _require_xy(req.x, req.y, kind)
            await page.mouse.move(x, y)
        elif kind in ("mouse_down", "mouse_up"):
            if req.x is not None and req.y is not None:
                await page.mouse.move(int(req.x), int(req.y))
            await (page.mouse.down(button=btn) if kind == "mouse_down" else page.mouse.up(button=btn))
        elif kind == "drag":
            x, y = _require_xy(req.x, req.y, kind)
            end_x, end_y = _require_xy(req.end_x, req.end_y, kind)
            await page.mouse.move(x, y)
            await page.mouse.down(button=btn)
            await page.mouse.move(end_x, end_y, steps=12)
            await page.mouse.up(button=btn)
        elif kind == "type_text":
            if req.x is not None and req.y is not None:
                await page.mouse.click(int(req.x), int(req.y), button=btn)
            await page.keyboard.type(req.text or "")
        elif kind == "key":
            if not req.key:
                raise HTTPException(status_code=400, detail="key action requires non-empty key")
            await page.keyboard.press(req.key)
        elif kind == "wait":
            wait_ms = req.duration_ms if req.duration_ms is not None else 200
            if wait_ms > 0:
                await page.wait_for_timeout(wait_ms)
        elif kind == "screenshot":
            pass
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported action_type: {kind!r}")
        if req.settle_ms > 0:
            await page.wait_for_timeout(req.settle_ms)
        return {"ok": True, "action_type": kind, "png_b64": await _capture_rgb_png_b64(page)}


@app.get("/screenshot")
async def get_screenshot() -> dict[str, Any]:
    async with manager.lock:
        page = await manager.ensure_page()
        return {"ok": True, "png_b64": await _capture_rgb_png_b64(page)}


@app.get("/visible_controls")
async def get_visible_controls() -> dict[str, Any]:
    async with manager.lock:
        page = await manager.ensure_page()
        return {"ok": True, "url": page.url, "controls": await page.evaluate(_VISIBLE_CONTROLS_JS)}


@app.get("/security_audit")
async def get_security_audit(server_url: str = Query(default=DEFAULT_POKER_SERVER_URL)) -> dict[str, Any]:
    has_admin_token_env = any("ADMIN_TOKEN" in k.upper() and bool(v.strip()) for k, v in os.environ.items())
    checkpoints_present, engine_code_present = _scan_sandbox_filesystem()
    external_blocked, probe_error = await asyncio.to_thread(_probe_external_internet)
    async with httpx.AsyncClient(timeout=3.0) as client:
        admin_status = (await client.get(f"{server_url.rstrip('/')}/api/admin/sessions/probe/ground_truth")).status_code
    admin_denied = admin_status in (401, 403)
    ok = not (has_admin_token_env or checkpoints_present or engine_code_present) and external_blocked and admin_denied
    return {
        "ok": ok, "has_admin_token_env": has_admin_token_env, "checkpoints_present": checkpoints_present,
        "engine_code_present": engine_code_present, "external_internet_blocked": external_blocked,
        "external_internet_reachable": not external_blocked, "external_probe_error": probe_error,
        "admin_probe_status_code": admin_status, "admin_endpoint_denied": admin_denied,
    }

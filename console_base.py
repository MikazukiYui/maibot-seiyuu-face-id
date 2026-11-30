"""Only numeric IPv4 loopback, no CORS, per-process CSRF token, bounded requests."""
from __future__ import annotations

import asyncio
import secrets
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import web


class LocalConsole:
    def __init__(self, port: int, page: Path, dispatch):
        self.port = int(port)
        self.page = page
        self.dispatch = dispatch
        self.token = secrets.token_urlsafe(32)
        self.runner = None
        self.site = None
        self.job = None
        self.job_result = None

    @web.middleware
    async def guard(self, request, handler):
        host = urlsplit('http://' + request.headers.get('Host', '')).netloc
        if host != f'127.0.0.1:{self.port}':
            raise web.HTTPForbidden(text='仅允许 127.0.0.1 本地访问')
        origin = request.headers.get('Origin')
        if origin and origin != f'http://127.0.0.1:{self.port}':
            raise web.HTTPForbidden(text='拒绝跨站请求')
        if request.headers.get('Sec-Fetch-Site') == 'cross-site':
            raise web.HTTPForbidden(text='拒绝跨站请求')
        if request.method != 'GET' and not secrets.compare_digest(
            request.headers.get('X-Console-Token', ''), self.token
        ):
            raise web.HTTPForbidden(text='缺少本地控制台令牌')
        response = await handler(request)
        response.headers.update({
            'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
            'X-Frame-Options': 'DENY', 'Referrer-Policy': 'no-referrer',
            'Content-Security-Policy': "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'",
        })
        return response

    async def index(self, request):
        return web.Response(text=self.page.read_text(encoding='utf-8').replace('__TOKEN__', self.token), content_type='text/html')

    async def api(self, request):
        operation = request.match_info['operation']
        if request.method == 'GET' and operation != 'status':
            raise web.HTTPMethodNotAllowed(request.method, ['POST'])
        if operation == 'job':
            return web.json_response({'running': bool(self.job and not self.job.done()), 'result': self.job_result})
        try:
            body = {} if request.method == 'GET' else await request.json()
            if not isinstance(body, dict):
                raise ValueError('请求必须是 JSON 对象')
            result = await self.dispatch(operation, body)
            return web.json_response(result)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            return web.json_response({'error': str(exc)}, status=400)
        except RuntimeError as exc:
            return web.json_response({'error': str(exc)}, status=409)
        except TimeoutError:
            return web.json_response({'error': '操作超时，请稍后查看状态'}, status=504)

    def background(self, coroutine):
        if self.job and not self.job.done():
            coroutine.close()
            raise RuntimeError('已有后台任务正在执行')
        self.job_result = None

        async def run():
            try:
                self.job_result = await coroutine
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.job_result = {'error': f'{type(exc).__name__}: {exc}'}
        self.job = asyncio.create_task(run(), name='local_console_job')
        self.job.add_done_callback(lambda task: coroutine.close())
        return {'started': True}

    async def start(self):
        if self.runner:
            return
        app = web.Application(client_max_size=24 * 1024 * 1024, middlewares=[self.guard])
        app.router.add_get('/', self.index)
        app.router.add_get('/api/{operation}', self.api)
        app.router.add_post('/api/{operation}', self.api)
        runner = web.AppRunner(app, access_log=None, shutdown_timeout=2.0)
        try:
            await runner.setup()
            self.site = web.TCPSite(runner, '127.0.0.1', self.port)
            await self.site.start()
            self.runner = runner
        except BaseException:
            await runner.cleanup()
            self.site = None
            raise

    async def stop(self):
        if self.job and not self.job.done():
            self.job.cancel()
            await asyncio.gather(self.job, return_exceptions=True)
        self.job = None
        if self.runner:
            await self.runner.cleanup()
        self.runner = self.site = None

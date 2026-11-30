from bootstrap import bootstrap
bootstrap()
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[2]))
import asyncio
import socket
from io import BytesIO
import unittest
from pathlib import Path

import aiohttp

from seiyuu_plugin.console_base import LocalConsole


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class ConsoleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        async def dispatch(operation, body):
            self.calls.append((operation, body))
            if operation == 'fail':
                raise ValueError('测试错误')
            return {'operation': operation}
        self.port = free_port()
        self.console = LocalConsole(self.port, Path(__file__).parents[1] / 'console.html', dispatch)
        await self.console.start()
        self.session = aiohttp.ClientSession()
        self.url = f'http://127.0.0.1:{self.port}'

    async def asyncTearDown(self):
        await self.console.stop()
        await self.session.close()

    async def test_page_and_no_cors(self):
        async with self.session.get(self.url) as response:
            self.assertEqual(response.status, 200)
            self.assertIn(self.console.token, await response.text())
            self.assertNotIn('Access-Control-Allow-Origin', response.headers)
            self.assertEqual(response.headers['X-Frame-Options'], 'DENY')

    async def test_reject_dns_rebinding(self):
        async with self.session.get(self.url, headers={'Host': 'evil.example'}) as r:
            self.assertEqual(r.status, 403)

    async def test_reject_cross_origin(self):
        async with self.session.get(self.url, headers={'Origin': 'https://evil.example'}) as r:
            self.assertEqual(r.status, 403)

    async def test_reject_cross_site(self):
        async with self.session.get(self.url, headers={'Sec-Fetch-Site': 'cross-site'}) as r:
            self.assertEqual(r.status, 403)

    async def test_mutation_needs_token(self):
        async with self.session.post(self.url+'/api/test', json={}) as r:
            self.assertEqual(r.status, 403)
        self.assertEqual(self.calls, [])

    async def test_authenticated_post(self):
        async with self.session.post(self.url+'/api/test', json={'x': 1}, headers={'X-Console-Token': self.console.token}) as r:
            self.assertEqual(r.status, 200)
        self.assertEqual(self.calls, [('test', {'x': 1})])

    async def test_get_cannot_mutate(self):
        async with self.session.get(self.url+'/api/delete_reference') as r:
            self.assertEqual(r.status, 405)
        self.assertEqual(self.calls, [])

    async def test_invalid_json_type(self):
        async with self.session.post(self.url+'/api/test', json=[], headers={'X-Console-Token': self.console.token}) as r:
            self.assertEqual(r.status, 400)

    async def test_validation_is_400(self):
        async with self.session.post(self.url+'/api/fail', json={}, headers={'X-Console-Token': self.console.token}) as r:
            self.assertEqual(r.status, 400)

    async def test_body_limit(self):
        async with self.session.post(self.url+'/api/test', data=BytesIO(b'x'*(24*1024*1024+1)), headers={'X-Console-Token': self.console.token}) as r:
            self.assertEqual(r.status, 413)

    async def test_release_port_and_cancel_job(self):
        self.console.background(asyncio.sleep(60))
        task = self.console.job
        await self.console.stop()
        self.assertTrue(task.cancelled())
        # Rebinding proves the listening socket was released, not merely hidden.
        other = LocalConsole(self.port, self.console.page, self.console.dispatch)
        await other.start()
        await other.stop()

    async def test_background_collision(self):
        self.console.background(asyncio.sleep(60))
        with self.assertRaises(RuntimeError):
            self.console.background(asyncio.sleep(0))

    async def test_bind_conflict_does_not_leave_runner(self):
        other = LocalConsole(self.port, self.console.page, self.console.dispatch)
        with self.assertRaises(OSError):
            await other.start()
        self.assertIsNone(other.runner)
        await other.stop()

    async def test_same_origin_accepted(self):
        async with self.session.post(self.url+'/api/test',json={},headers={'X-Console-Token':self.console.token,'Origin':self.url}) as r:
            self.assertEqual(r.status,200)

    async def test_release_tree_excludes_local_upgrade_files(self):
        root = Path(__file__).parents[1]
        self.assertTrue((root / 'config.example.toml').is_file())
        self.assertIn('config.toml', (root / '.gitignore').read_text(encoding='utf-8'))
        self.assertFalse((root / 'upgrade_manifest.json').exists())
        self.assertFalse((root / 'rollback_upgrade.ps1').exists())

from bootstrap import bootstrap
bootstrap()
import json
import logging
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from seiyuu_plugin import path_utils as paths
from seiyuu_plugin.plugin import LocalSeiyuuFaceId


class PortableDataTests(unittest.TestCase):
    def test_public_template_has_188_and_no_private_annotations(self):
        people=json.loads((paths.BASE/'seiyuu_roster.json').read_text(encoding='utf-8'))
        self.assertEqual(len(people),188)
        self.assertEqual(len({p['name_zh'] for p in people}),188)
        self.assertTrue(all(p['cn_slang']==[] and p['cn_meme']=='' for p in people))

    def test_initialize_never_overwrites_user_roster(self):
        with tempfile.TemporaryDirectory() as temp:
            target=Path(temp)
            paths.initialize(target)
            self.assertTrue((target/'seiyuu_roster.json').is_file())
            (target/'seiyuu_roster.json').write_text('[]',encoding='utf-8')
            paths.initialize(target)
            self.assertEqual((target/'seiyuu_roster.json').read_text(encoding='utf-8'),'[]')

    def test_data_override_and_config_example_fallback(self):
        with tempfile.TemporaryDirectory() as temp,patch.dict(os.environ,{paths.DATA_ENV:temp,paths.CONFIG_ENV:str(Path(temp)/'missing.toml')}):
            self.assertEqual(paths.data_dir(),Path(temp).resolve())
            self.assertEqual(paths.config_path().name,'config.example.toml')


class HostPathTests(unittest.IsolatedAsyncioTestCase):
    async def test_host_data_path_is_bound_without_model_or_server(self):
        p=LocalSeiyuuFaceId()
        p.set_plugin_config({'plugin':{'config_version':'1.0.0','enabled':False},'console':{'enabled':False}})
        with tempfile.TemporaryDirectory() as temp,patch.dict(os.environ,{}):
            p._set_context(SimpleNamespace(paths=SimpleNamespace(data_dir=Path(temp)),logger=logging.getLogger('portable')))
            await p.on_load()
            self.assertEqual(paths.data_dir(),Path(temp).resolve())
            self.assertTrue((Path(temp)/'seiyuu_roster.json').exists())
            await p.on_unload()


class InstallerTests(unittest.TestCase):
    def run_installer(self, fail_gpu=False):
        import setup_runtime as setup
        import subprocess
        import sys
        calls=[]
        def command(*args):
            values=[str(a) for a in args]
            calls.append(values)
            if fail_gpu and any('onnxruntime-gpu>=' in a for a in values):
                raise subprocess.CalledProcessError(1,values)
        with tempfile.TemporaryDirectory() as temp,patch.dict(os.environ,{}):
            runtime=Path(temp)/'runtime'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
            runtime.parent.mkdir(parents=True)
            runtime.write_text('',encoding='utf-8')
            args=['setup_runtime.py','--data-dir',temp,'--provider','cuda' if fail_gpu else 'cpu']
            with patch.object(sys,'argv',args),patch.object(setup,'run',side_effect=command),patch('builtins.print'):
                setup.main()
        return calls

    def test_installer_replaces_gui_opencv_without_network(self):
        calls=self.run_installer()
        replacement=next(i for i,a in enumerate(calls) if 'uninstall' in a and 'opencv-python' in a)
        self.assertIn('opencv-python-headless>=4.10,<5',calls[replacement+1])
        self.assertTrue(any('onnxruntime>=1.20,<2' in a for a in calls))

    def test_gpu_install_error_falls_back_to_cpu(self):
        calls=self.run_installer(fail_gpu=True)
        gpu=next(i for i,a in enumerate(calls) if 'onnxruntime-gpu>=1.20,<2' in a)
        self.assertIn('uninstall',calls[gpu+1])
        self.assertIn('onnxruntime>=1.20,<2',calls[gpu+2])

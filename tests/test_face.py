from bootstrap import bootstrap
bootstrap()
import asyncio
import base64
from io import BytesIO
import json
import logging
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, AsyncMock

sys.path.insert(0, str(Path(__file__).parents[2]))
sys.path.insert(0, str(Path(__file__).parents[1]))
import numpy as np
from PIL import Image
import face_engine as fe
import admin
from seiyuu_plugin.plugin import LocalSeiyuuFaceId, _hint, _selection
from seiyuu_plugin.config import Settings


def photo(width=1200):
    stream = BytesIO()
    Image.new('RGB', (width, 900), '#998877').save(stream, 'JPEG')
    return stream.getvalue()


def face(x, score=.9):
    return fe.FaceDetection(np.array([x,100,x+80,200]), np.array([[x+20,125],[x+60,125],[x+40,150],[x+25,175],[x+55,175]]), score)


def index():
    vec = np.eye(3,512,dtype=np.float32)
    return fe.FaceIndex(vec, [{'name': n} for n in ['甲','乙','丙']], {'people': {n:{'name_zh':n,'cn_slang':['中文称呼','abc'], 'unit':['测试团']} for n in ['甲','乙','丙']}})


class MatchTests(unittest.TestCase):
    def test_message_images_share_one_timeout_budget(self):
        import face_tools as ft
        from unittest.mock import Mock
        idx=SimpleNamespace(recognize=Mock(return_value={'status':'ok','faces':[]}))
        request={'images':['YQ==','Yg=='],'threshold':.5,'margin':.075,'max_faces':8,'options':{'max_wait_ms':30}}
        with patch.object(ft.time,'perf_counter',side_effect=[0,.01,.05]):
            results=ft.recognize_batch(request,SimpleNamespace(settings={}),idx)
        self.assertEqual([r['status'] for r in results],['ok','budget_exhausted'])
        self.assertEqual(idx.recognize.call_count,1)
        self.assertAlmostEqual(idx.recognize.call_args.kwargs['options']['max_wait_ms'],20)

    def test_top3_grouped_by_identity(self):
        i=index();r=i.match(i.vectors[0],.5,.075)
        self.assertTrue(r['accepted']);self.assertEqual(len(r['top3']),3)
        self.assertEqual(r['top3'][0]['name'],'甲')

    def test_gray_and_margin(self):
        i=index();v=np.zeros(512,dtype=np.float32);v[:3]=[.47,.39,.1]
        self.assertTrue(i.match(v,.5,.075)['suspected'])
        v[1]=.44
        self.assertFalse(i.match(v,.5,.075)['suspected'])

    def test_no_gray_above_confirmed_threshold(self):
        v=np.zeros(512,dtype=np.float32);v[:2]=[.6,.58]
        r=index().match(v,.5,.075)
        self.assertFalse(r['accepted']);self.assertFalse(r['suspected'])

    def test_gray_can_disable(self):
        v=np.zeros(512,dtype=np.float32);v[0]=.47
        self.assertFalse(index().match(v,.5,.075,gray_enabled=False)['suspected'])

    def test_duplicate_references_not_second_candidate(self):
        i=index();i=fe.FaceIndex(np.vstack([i.vectors[0], i.vectors[0], i.vectors[1]]),[{'name':'甲'},{'name':'甲'},{'name':'乙'}],i.meta)
        self.assertTrue(i.match(i.vectors[0],.5,.075)['accepted'])

    def test_left_to_right_uses_box_center(self):
        i=index();a,b=face(700),face(100)
        a.landmarks[:,0]=0; b.landmarks[:,0]=1000
        engine=SimpleNamespace(size=416,settings={},detect=lambda pic:[a,b],plausible=lambda f:True,
                               embedding=lambda pic,f:i.vectors[0] if f is a else i.vectors[1])
        r=i.recognize(photo(),engine,.5,.075,8)
        self.assertEqual([x['name'] for x in r['faces']],['乙','甲'])
        self.assertEqual([x['position'] for x in r['faces']],[1,2])

    def test_adaptive_retry_large_empty(self):
        i=index();calls=[]
        def detect(pic,size=None):
            calls.append(size);return [face(100)] if size==640 else []
        engine=SimpleNamespace(size=416,settings={},retry_cost_ms=25,detect=detect,plausible=lambda f:True,embedding=lambda p,f:i.vectors[0])
        r=i.recognize(photo(),engine,.5,.075,8)
        self.assertTrue(r['retried_640']);self.assertEqual(calls,[None,640])

    def test_retry_respects_budget(self):
        i=index();calls=[]
        engine=SimpleNamespace(size=416,settings={'max_wait_ms':30},retry_cost_ms=50,detect=lambda pic,size=None:calls.append(size) or [],plausible=lambda f:True)
        r=i.recognize(photo(),engine,.5,.075,8)
        self.assertFalse(r['retried_640']);self.assertEqual(calls,[None])

    def test_no_retry_normal_clear_face(self):
        i=index();calls=[]
        engine=SimpleNamespace(size=416,settings={},detect=lambda pic,size=None:calls.append(size) or [face(100)],plausible=lambda f:True,embedding=lambda p,f:i.vectors[0])
        self.assertFalse(i.recognize(photo(),engine,.5,.075,8)['retried_640']);self.assertEqual(calls,[None])

    def test_animation_skip(self):
        self.assertIsNone(fe.decode_photo(b'GIF89a'))

    def test_hint_uncertain_and_unknown_position(self):
        r={'detected_faces':3,'faces':[{'position':2,'name':'甲','similarity':.47,'suspected':True,'person':{'cn_slang':['abc','中文外号','另一个外号'],'unit':['测试团']}}]}
        h=_hint(r)
        self.assertIn('左→右',h);self.assertIn('第1位 未识别',h);self.assertIn('第2位 疑似甲',h)
        self.assertIn('中文外号、另一个外号',h);self.assertNotIn('abc',h)

    def test_unknown_only_no_hint(self):
        self.assertEqual(_hint({'faces':[{'accepted':False}]}),'')

    def test_group_whitelist(self):
        m={'platform':'qq','message_info':{'group_info':{'group_id':'123'}},'raw_message':[{'type':'image','binary_data_base64':'aGVsbG8='}]}
        self.assertEqual(_selection(m,['456'],3,100)[1],[])
        self.assertEqual(len(_selection(m,['123'],3,100)[1]),1)


class AdminTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.roster=self.root/'roster.json';self.faces=self.root/'faces';self.faces.mkdir()
        self.rows=[{'name_zh':'甲','name_jp':'甲','aliases':['原始'],'unit':['测试'],'x_handle':'@original','profile_url':'https://example.org','cn_slang':[],'cn_meme':''}]
        self.roster.write_text(json.dumps(self.rows),encoding='utf-8')
        self.patches=[patch.object(admin,'ROSTER',self.roster),patch.object(admin,'FACE_DIR',self.faces),patch.object(admin,'load_roster',lambda:{r['name_zh']:r for r in json.loads(self.roster.read_text(encoding='utf-8'))})]
        for p in self.patches:p.start();self.addCleanup(p.stop)
        self.reader=SimpleNamespace(current=lambda:None)

    def test_traversal_rejected(self):
        for filename in ['../a.jpg','..\\a.jpg',chr(67)+':'+chr(92)+'a.jpg','a.txt']:
            with self.assertRaises(ValueError):admin.reference_path('甲',filename)
        with self.assertRaises(ValueError):admin.directory('不存在')

    def test_safe_edit_backup_and_preserves_other_fields(self):
        import hashlib
        digest=hashlib.sha256(self.roster.read_bytes()).hexdigest()
        admin.dispatch({'action':'edit_person','name':'甲','cn_slang':['外号'],'cn_meme':'梗注','roster_sha256':digest},None,self.reader,None)
        result=json.loads(self.roster.read_text(encoding='utf-8'));self.assertEqual(result[0]['aliases'],['原始']);self.assertEqual(result[0]['cn_slang'],['外号'])
        self.assertEqual(len(list(self.root.glob('*.bak'))),1)

    def test_stale_edit_rejected(self):
        with self.assertRaises(ValueError):admin.dispatch({'action':'edit_person','name':'甲','roster_sha256':'old'},None,self.reader,None)

    def test_delete_backup(self):
        f=admin.reference_path('甲','test.jpg');f.write_bytes(b'original')
        admin.dispatch({'action':'delete_reference','name':'甲','file':'test.jpg'},None,self.reader,None)
        self.assertFalse(f.exists());self.assertEqual(next(f.parent.glob('*.bak')).read_bytes(),b'original')

    def test_first_reference_requires_high_quality(self):
        engine=SimpleNamespace(detect=lambda p:[],reference_face=lambda p,f:SimpleNamespace(vector=np.eye(1,512)[0],singleton_quality=False))
        with self.assertRaises(ValueError):
            admin.dispatch({'action':'upload_reference','name':'甲','image':base64.b64encode(photo()).decode()},engine,self.reader,None)

    def test_first_reference_saved_as_normalized_jpeg(self):
        engine=SimpleNamespace(detect=lambda p:[],reference_face=lambda p,f:SimpleNamespace(vector=np.eye(1,512)[0],singleton_quality=True))
        result=admin.dispatch({'action':'upload_reference','name':'甲','image':base64.b64encode(photo()).decode()},engine,self.reader,None)
        path=self.faces/'甲'/result['file']
        self.assertTrue(path.read_bytes().startswith(b'\xff\xd8'))
        self.assertTrue(result['needs_rebuild'])

    def test_reference_near_duplicate_rejected(self):
        idx=index();idx.entries[0]['file']='甲/existing.jpg';idx.entries[1]['file']='乙/existing.jpg';idx.entries[2]['file']='丙/existing.jpg'
        engine=SimpleNamespace(detect=lambda p:[],reference_face=lambda p,f:SimpleNamespace(vector=idx.vectors[0],singleton_quality=True))
        with self.assertRaisesRegex(ValueError,'近重复'):
            admin.dispatch({'action':'upload_reference','name':'甲','image':base64.b64encode(photo()).decode()},engine,SimpleNamespace(current=lambda:idx),None)

    def test_reference_not_in_identity_cluster_rejected(self):
        idx=index()
        for n,e in enumerate(idx.entries):e['file']=str(n)+'.jpg'
        engine=SimpleNamespace(detect=lambda p:[],reference_face=lambda p,f:SimpleNamespace(vector=idx.vectors[1],singleton_quality=True))
        with self.assertRaisesRegex(ValueError,'自一致'):
            admin.dispatch({'action':'upload_reference','name':'甲','image':base64.b64encode(photo()).decode()},engine,SimpleNamespace(current=lambda:idx),None)

    def test_meme_limit_validated(self):
        import hashlib
        digest=hashlib.sha256(self.roster.read_bytes()).hexdigest()
        with self.assertRaises(ValueError):
            admin.dispatch({'action':'edit_person','name':'甲','cn_slang':[],'cn_meme':'长'*26,'roster_sha256':digest},None,self.reader,None)


class ConfigTests(unittest.TestCase):
    def test_all_fields_chinese_labels_and_descriptions(self):
        schema=Settings.model_json_schema()
        for obj in [schema,*schema.get('$defs',{}).values()]:
            for field in obj.get('properties',{}).values():
                self.assertTrue(field.get('description'))
                self.assertTrue(any('\u4e00'<=c<='\u9fff' for c in field.get('label','')))

    def test_bounds(self):
        for data in [{'console':{'port':80}},{'inference':{'det_size':417}},{'inference':{'gray_threshold':2}}]:
            with self.assertRaises(ValueError):Settings.model_validate(data)

    def test_sdk_schema(self):
        self.assertTrue(LocalSeiyuuFaceId.build_config_schema(plugin_id='test')['sections'])


class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_unload_stops_worker_and_console(self):
        p=LocalSeiyuuFaceId();p.set_plugin_config({});p._stop=AsyncMock();p._console=SimpleNamespace(stop=AsyncMock())
        console=p._console;await p.on_unload();p._stop.assert_awaited_once();console.stop.assert_awaited_once()

    async def test_busy_admin_does_not_interleave_worker_protocol(self):
        p=LocalSeiyuuFaceId();p.set_plugin_config({});p._proc=SimpleNamespace(returncode=None);p._work=asyncio.create_task(asyncio.sleep(60))
        with self.assertRaises(RuntimeError):await p._request({'action':'status'})
        p._work.cancel();await asyncio.gather(p._work,return_exceptions=True)

    async def test_worker_cleanup_cancels_tasks(self):
        p=LocalSeiyuuFaceId();p._work=asyncio.create_task(asyncio.sleep(60));task=p._work
        await p._stop();self.assertTrue(task.cancelled());self.assertIsNone(p._work)

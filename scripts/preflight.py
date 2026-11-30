"""Release-only static checks. Optional private deny lists stay outside the repository."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
TEXT = {'.py','.toml','.json','.md','.ps1','.html','.yaml','.yml','.txt'}


def files(root):
    try:
        result = subprocess.run(['git','-C',str(root),'ls-files','-z'], capture_output=True, check=True)
        names = [n for n in result.stdout.decode('utf-8').split('\0') if n]
        if names:
            return [root / name for name in names]
    except (OSError, subprocess.CalledProcessError):
        pass
    return [p for p in root.rglob('*') if p.is_file() and '.git' not in p.relative_to(root).parts]


def check(root=ROOT, private_terms=()):
    errors=[]
    required=['_manifest.json','plugin.py','LICENSE','README.md','config.example.toml','.gitignore']
    for name in required:
        if not (root/name).is_file():errors.append('missing:'+name)
    m=json.loads((root/'_manifest.json').read_text(encoding='utf-8'))
    for field in ['id','version','name','description','author','license','urls','host_application','sdk','capabilities','i18n']:
        if field not in m:errors.append('manifest:'+field)
    if m.get('manifest_version')!=2:errors.append('manifest_version')
    if m.get('version')!='1.0.0':errors.append('version')
    repository=m.get('urls',{}).get('repository','').rstrip('/').split('/')[-1]
    expected='github.MikazukiYui.'+repository
    if m.get('id')!=expected:errors.append('id')
    if m.get('author')!={'name':'Shinonome lab-Yui','url':'https://github.com/MikazukiYui'}:errors.append('author')
    if m.get('license')!='MIT' or 'MIT License' not in (root/'LICENSE').read_text(encoding='utf-8'):errors.append('license')
    for key in ['repository','homepage','documentation','issues']:
        url=m.get('urls',{}).get(key,'')
        if not url.startswith('https://github.com/MikazukiYui/'+repository):errors.append('url:'+key)
    for scope in ['host_application','sdk']:
        bounds=m.get(scope,{})
        for key,value in bounds.items():
            if not re.fullmatch(r'\d+\.\d+\.\d+',value):errors.append('version:'+scope+':'+key)
            elif scope=='host_application' and any(int(v) in {99,999} for v in value.split('.')[:2]):errors.append('host_range')
        if 'min_version' in bounds and 'max_version' in bounds:
            if tuple(map(int,bounds['min_version'].split('.')))>tuple(map(int,bounds['max_version'].split('.'))):errors.append('range_order')
    example=tomllib.loads((root/'config.example.toml').read_text(encoding='utf-8-sig'))
    if example.get('plugin',{}).get('groups',[])!=[]:errors.append('group_allowlist_not_empty')
    count=0
    for path in files(root):
        relative=path.relative_to(root)
        parts=relative.parts
        if (path.name=='config.toml' or path.name.endswith('.bak') or path.suffix in {'.db','.npz','.onnx','.log','.pyc'}
                or path.name in {'rollback_upgrade.ps1','upgrade_manifest.json'}
                or any(p in {'data','__pycache__','.venv','runtime','.pytest_cache'} for p in parts)):
            errors.append('excluded:'+str(relative))
        if path.suffix.lower() not in TEXT:continue
        count+=1
        text=path.read_text(encoding='utf-8-sig')
        normalized=text.replace('\\\\','\\')
        if ('local'+'host') in normalized.lower():errors.append('loopback_name:'+str(relative))
        if re.search(r'(?<![A-Za-z0-9])[A-Za-z]:[\\/]', normalized):errors.append('absolute_windows_path:'+str(relative))
        if re.search(r'/(?:home|Users)/[A-Za-z0-9_.-]+/', normalized):errors.append('private_home:'+str(relative))
        for term in private_terms:
            if str(term).casefold() in normalized.casefold():errors.append('private_value:'+str(relative))
        if re.search(r'(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9]{24,})',text):errors.append('credential:'+str(relative))
    for item in ['config.toml','data/','*.bak','__pycache__/']:
        if item not in (root/'.gitignore').read_text(encoding='utf-8'):errors.append('gitignore:'+item)
    if (root/'seiyuu_roster.json').is_file():
        roster=json.loads((root/'seiyuu_roster.json').read_text(encoding='utf-8'))
        if len(roster)!=188 or len({r['name_zh'] for r in roster})!=188:errors.append('roster_count')
    return {'ok':not errors,'files_scanned':count,'errors':sorted(set(errors))}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--deny-file',type=Path,help='可选：仅本地使用的敏感字符串 JSON 数组，不应提交该文件')
    args=parser.parse_args()
    terms=json.loads(args.deny_file.read_text(encoding='utf-8')) if args.deny_file else []
    result=check(private_terms=terms)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['ok'] else 1


if __name__=='__main__':
    sys.exit(main())

import importlib.util
from pathlib import Path
import sys

def bootstrap():
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root))
    if 'seiyuu_plugin' not in sys.modules:
        spec=importlib.util.spec_from_file_location('seiyuu_plugin',root/'__init__.py',submodule_search_locations=[str(root)])
        module=importlib.util.module_from_spec(spec)
        sys.modules['seiyuu_plugin']=module
        spec.loader.exec_module(module)

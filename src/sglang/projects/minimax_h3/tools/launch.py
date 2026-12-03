"""Run a module from the vendored H3 inference tree without submodules."""
import argparse
import importlib.machinery
import os
from pathlib import Path
import runpy
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
SGLANG = ROOT.parents[1]
RAVEN = ROOT/'frameworks/raven'
OMNI = ROOT/'frameworks/sglang-omni'


def _prepend_env_paths(name, entries):
    existing = [entry for entry in os.environ.get(name, '').split(os.pathsep) if entry]
    merged = []
    for entry in (*entries, *existing):
        if entry and entry not in merged:
            merged.append(entry)
    os.environ[name] = os.pathsep.join(merged)


def bootstrap():
    if not (RAVEN/'common/engine.py').is_file():
        raise RuntimeError('vendored RAVEN source is missing')
    if not (OMNI/'sglang_omni/__init__.py').is_file():
        raise RuntimeError('vendored SGLang-Omni source is missing')
    vendored = [str(path) for path in (SGLANG, SGLANG/'python', OMNI, RAVEN, ROOT)]
    for path in reversed(vendored):
        if path not in sys.path:
            sys.path.insert(0, path)
    # Propagate vendored trees and interpreter bin/ (e.g. ninja for JIT kernels) to spawned workers.
    _prepend_env_paths('PYTHONPATH', vendored)
    bin_dirs = [str(p) for p in (Path(sys.executable).parent, Path(sys.prefix)/'bin') if p.is_dir()]
    if bin_dirs:
        _prepend_env_paths('PATH', bin_dirs)
    for name, path in (('projects',RAVEN/'projects'),('projects.minimax_h3',ROOT)):
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        package.__package__ = name
        package.__spec__ = importlib.machinery.ModuleSpec(name,loader=None,is_package=True)
        sys.modules[name] = package
    sys.modules['projects'].minimax_h3 = sys.modules['projects.minimax_h3']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('module', help='Python module, e.g. projects.minimax_h3.tools.infer_ref_fixed_history')
    parser.add_argument('args', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    bootstrap()
    sys.argv = [args.module,*args.args]
    runpy.run_module(args.module,run_name='__main__',alter_sys=True)


if __name__ == '__main__':
    main()

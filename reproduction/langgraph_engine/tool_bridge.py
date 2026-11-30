"""Bounded MCP tool-use loop; all execution remains in the offline worker."""
import importlib.util
import os

spec = importlib.util.spec_from_file_location('offline_base', '/opt/pipeline/bridge.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
original = base.dispatch
calls = 0
limit = int(os.environ['FORGE_MAX_TOOL_CALLS'])


def dispatch(request):
    global calls
    if request['method'] == 'tools/call':
        if calls >= limit:
            raise ValueError('Frozen tool-call budget exhausted; preserve work and report failure')
        calls += 1
    return original(request)


base.dispatch = dispatch
if __name__ == '__main__':
    base.main()

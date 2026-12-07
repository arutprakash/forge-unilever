"""Container-only fresh Codex launcher, isolated from the legacy launcher."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    for name in ('home', 'session', 'codex'):
        Path('/tmp', name).mkdir(exist_ok=True)
    shutil.copyfile('/login/cache/auth.json', '/tmp/codex/auth.json')
    os.chmod('/tmp/codex/auth.json', 0o600)
    text = Path('/opt/pipeline/config.toml').read_text()
    if os.environ.get('FORGE_TEXT_ONLY') == '1':
        text = text.split('[mcp_servers.offline]')[0]
    else:
        text = text.replace('/opt/pipeline/bridge.py', '/engine/tool_bridge.py')
        # Codex filters the environment inherited by MCP subprocesses. Pass the
        # frozen tool budget explicitly rather than relying on that inheritance.
        limit = int(os.environ['FORGE_MAX_TOOL_CALLS'])
        text = text.replace('args = ["/engine/tool_bridge.py"]',
                            'args = ["/engine/tool_bridge.py"]\n'
                            + f'env = {{ FORGE_MAX_TOOL_CALLS = "{limit}" }}')
    Path('/tmp/codex/config.toml').write_text(text)
    command = ['codex', 'exec', '--ephemeral', '--skip-git-repo-check', '--ignore-rules',
               '--strict-config', '--color', 'never', '--json', '-C', '/tmp/session']
    if len(sys.argv) > 1:
        command += ['--model', sys.argv[1]]
    try:
        return subprocess.call(command + ['-'], stdin=sys.stdin.buffer)
    finally:
        shutil.copyfile('/tmp/codex/auth.json', '/login/cache/auth.json')
        os.chmod('/login/cache/auth.json', 0o600)


if __name__ == '__main__':
    raise SystemExit(main())

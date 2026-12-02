"""Persistent Python audit boundary; deliberately not an OS sandbox."""
import os
import sys
from pathlib import Path


def install(workspace, extra_roots=(), data_files=()):
    workspace = Path(workspace).absolute()
    roots = [workspace] + [Path(x).absolute() for x in extra_roots]
    runtime = [Path(sys.base_prefix), Path(sys.prefix), Path('/usr/lib'), Path('/lib')]
    allowed_data = {str(Path(x).resolve()) for x in data_files}
    events = {'open_allowed': 0, 'blocked': 0, 'blocked_events': [], 'installed_before_scientific_imports':
              not any(x in sys.modules for x in ('numpy', 'cv2', 'h5py'))}
    special = {'/dev/null', '/dev/urandom', '/etc/ld.so.cache', '/proc/meminfo', '/proc/cpuinfo'}
    denied_imports = ('sapien', 'torch', 'tensorflow', 'gym', 'robotwin', 'envs')

    def under(path, root):
        return path == root or root in path.parents

    def hook(event, args):
        if event == 'import' and str(args[0]).split('.')[0] in denied_imports:
            events['blocked'] += 1
            events['blocked_events'].append([event,str(args[0])])
            raise PermissionError('Forbidden runtime import: ' + str(args[0]))
        if event in ('subprocess.Popen', 'os.system', 'socket.connect', 'socket.bind'):
            events['blocked'] += 1
            events['blocked_events'].append([event,str(args[0])])
            raise PermissionError('Forbidden runtime operation: ' + event)
        if event == 'open':
            path = args[0]
            if isinstance(path, int):
                return
            try:
                p = Path(os.fsdecode(path)).absolute()
                resolved = p.resolve()
            except (TypeError, ValueError):
                return
            # Workspace symlinks may point only to explicitly enumerated authorized files.
            accepted = (str(resolved) in special or str(resolved) in allowed_data or
                        any(under(resolved, r) for r in roots + runtime))
            if not accepted:
                events['blocked'] += 1
                events['blocked_events'].append([event,str(p)])
                raise PermissionError('Read boundary rejected: ' + str(p))
            events['open_allowed'] += 1
    sys.addaudithook(hook)
    return events

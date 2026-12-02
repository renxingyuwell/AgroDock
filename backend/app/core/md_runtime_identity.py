"""Actual loaded OpenMM version and binaries, independent of dist-info metadata."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path


@lru_cache(maxsize=1)
def runtime_identity():
    import openmm
    import openmm._openmm
    from openmm import Platform
    paths={Path(openmm._openmm.__file__).resolve()}
    maps=Path('/proc/self/maps')
    if maps.is_file():
        for line in maps.read_text().splitlines():
            path=line.split(maxsplit=5)[-1]
            if path.startswith('/') and 'openmm' in path.lower() and '.so' in path and Path(path).is_file():
                paths.add(Path(path).resolve())
    libraries=[{'path':str(p),'name':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(paths)]
    identity={'module_version':openmm.version.full_version,'native_version':Platform.getOpenMMVersion(),
              'libraries':sorted([{'name':p['name'],'sha256':p['sha256']} for p in libraries],key=lambda p:(p['name'],p['sha256']))}
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return {'identity':identity,'sha256':digest,'library_paths':libraries,
            'scope':'Loaded OpenMM binary identity; GPU driver and hardware are separately required for trajectory comparison'}

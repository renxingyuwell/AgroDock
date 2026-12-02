"""Process startup source identity and subsequent on-disk drift inspection."""
from datetime import datetime,timezone
import hashlib
import os
from pathlib import Path


def source_hashes(backend):
    root=Path(backend);paths=[root/'main.py']
    for folder in ('app','routers','md_engine'):
        paths.extend(p for p in (root/folder).rglob('*.py') if '__pycache__' not in p.parts)
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths) if p.is_file()}


class RuntimeAudit:
    def __init__(self,backend):
        self.backend=Path(backend);self.startup=source_hashes(backend)
        self.captured=datetime.now(timezone.utc).isoformat()

    def inspect(self):
        current=source_hashes(self.backend)
        changed=sorted(p for p in set(self.startup)|set(current) if self.startup.get(p)!=current.get(p))
        return {'schema_version':'1.0','process_id':os.getpid(),'captured_utc':self.captured,
                'identity_scope':'source snapshot at router import; not proof every lazy module was loaded',
                'source_count':len(self.startup),'matches_disk':not changed,'changed_paths':changed,
                'startup_source_sha256':self.startup}

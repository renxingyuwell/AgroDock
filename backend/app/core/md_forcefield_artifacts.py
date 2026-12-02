"""Hash the actual OpenMM XML inputs, including recursive force-field includes."""
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET


def forcefield_artifacts(names):
    from openmm.app.forcefield import _getDataDirectories
    directories=[Path(p) for p in _getDataDirectories()];found={}
    def read(name,parent=None):
        candidates=[Path(name)]
        if parent:candidates.append(parent/str(name))
        candidates.extend(p/str(name) for p in directories)
        path=next((p.resolve() for p in candidates if p.is_file()),None)
        if path is None:raise ValueError('MD_forcefield_XML_resource_missing: '+str(name))
        if path in found:return
        content=path.read_bytes();root=ET.fromstring(content)
        found[path]={'path':str(path),'sha256':hashlib.sha256(content).hexdigest()}
        for item in root.findall('Include'):read(item.attrib['file'],path.parent)
    for name in names:read(name)
    return [found[p] for p in sorted(found)]

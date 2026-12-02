import type { Point3D } from './types';

export function sdfCentroid(sdf?: string | null): Point3D | null {
  if (!sdf) return null;
  let n = 0;
  let sx = 0;
  let sy = 0;
  let sz = 0;
  for (const line of sdf.split('\n')) {
    const parts = line.trim().split(/\s+/);
    if (parts.length < 4 || !/^[A-Za-z]/.test(parts[3])) continue;
    const [x, y, z] = [Number(parts[0]), Number(parts[1]), Number(parts[2])];
    if (![x, y, z].every(Number.isFinite)) continue;
    sx += x;
    sy += y;
    sz += z;
    n += 1;
  }
  return n ? { x: sx / n, y: sy / n, z: sz / n } : null;
}

export function dist3D(a: Point3D, b: Point3D): number {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

/**
 * 将类似 "A:PHE381" / "PHE381" / "A:CO501" 解析为规范残基坐标定位条件
 */
export function parseResidueToken(token?: string | null): { chain?: string; resn?: string; resi?: number } | null {
  const s = String(token ?? '').trim();
  if (!s) return null;
  const m = s.match(/^(?:([A-Za-z0-9]):)?([A-Za-z]{1,4})(-?\d+)[A-Za-z]?$/);
  if (m) {
    return {
      chain: m[1] || undefined,
      resn: m[2].toUpperCase(),
      resi: parseInt(m[3], 10),
    };
  }
  const m2 = s.match(/^(?:([A-Za-z0-9]):)?[A-Za-z]*(-?\d+)/);
  if (m2) {
    return {
      chain: m2[1] || undefined,
      resi: parseInt(m2[2], 10),
    };
  }
  return null;
}

/**
 * 格式化出版级残基标签，例如 PHE + 381 -> Phe381；CO + 501 -> Co501；多链场景可加链前缀
 */
export function formatPaperResidueLabel(resn?: string, resi?: number | string, chain?: string, showChain = false): string {
  const raw = String(resn ?? '').trim().toUpperCase();
  const prettyName = raw ? raw.charAt(0).toUpperCase() + raw.slice(1).toLowerCase() : 'Res';
  const num = resi != null ? String(resi).trim() : '';
  const ch = String(chain ?? '').trim();
  if (showChain && ch) return `${ch}:${prettyName}${num}`;
  return `${prettyName}${num}`;
}

/**
 * 将 PDBQT 字符串（仅首构象）无损转为 HETATM PDB 字符串供 3Dmol 渲染回退
 */
export function convertPdbqtToPdb(pdbqt: string): string {
  const lines = pdbqt.split('\n');
  const pdbLines: string[] = [];
  let atomSerial = 1;
  let inFirstModel = false;
  let foundFirstModel = false;
  let hasModelMarkers = false;

  for (const line of lines) {
    const trimmed = line.trim();
    if (trimmed.startsWith('MODEL') || trimmed.startsWith('ENDMDL')) {
      hasModelMarkers = true;
      break;
    }
  }
  if (!hasModelMarkers) {
    inFirstModel = true;
    foundFirstModel = true;
  }

  for (const line of lines) {
    const trimmed = line.trim();
    if (trimmed.startsWith('MODEL')) {
      hasModelMarkers = true;
      if (!foundFirstModel) {
        inFirstModel = true;
        foundFirstModel = true;
        continue;
      }
      break;
    }
    if (trimmed.startsWith('ENDMDL')) {
      if (inFirstModel) break;
      continue;
    }
    if (hasModelMarkers && !inFirstModel && foundFirstModel) continue;

    if (
      !trimmed ||
      line.startsWith('REMARK') ||
      line.startsWith('ROOT') ||
      line.startsWith('ENDROOT') ||
      line.startsWith('BRANCH') ||
      line.startsWith('ENDBRANCH') ||
      line.startsWith('TORSDOF')
    ) {
      continue;
    }

    if (line.startsWith('ATOM') || line.startsWith('HETATM')) {
      const serial = (line.substring(6, 11).trim() || String(atomSerial)).slice(0, 5);
      const atomName = (line.substring(12, 16).trim() || 'C').slice(0, 4);
      const resName = (line.substring(17, 20).trim() || 'LIG').slice(0, 3);
      const resSeq = (line.substring(22, 26).trim() || '1').slice(0, 4);
      const xVal = parseFloat(line.substring(30, 38).trim());
      const yVal = parseFloat(line.substring(38, 46).trim());
      const zVal = parseFloat(line.substring(46, 54).trim());
      if (![xVal, yVal, zVal].every(Number.isFinite)) continue;

      let element = line.substring(77, 79).trim();
      if (!element) {
        element = atomName.replace(/^\d+/, '').trim() || atomName.slice(0, 1) || 'C';
      }
      if (element.length > 2) element = element.slice(0, 2);
      // Autodock 芳香碳/氢名称清洗
      if (element.toUpperCase() === 'A') element = 'C';
      if (element.toUpperCase() === 'HD') element = 'H';
      if (element.toUpperCase() === 'OA') element = 'O';
      if (element.toUpperCase() === 'NA') element = 'N';
      if (element.toUpperCase() === 'SA') element = 'S';

      let charge = '0.00';
      const parts = trimmed.split(/\s+/);
      if (parts.length >= 2) {
        const q = parseFloat(parts[parts.length - 2]);
        if (Number.isFinite(q) && Math.abs(q) <= 10.0) charge = q.toFixed(2);
      }

      const pdbLine =
        'HETATM' +
        serial.padStart(5) +
        ' ' +
        atomName.padStart(4) +
        ' ' +
        resName.padEnd(3) +
        ' A' +
        resSeq.padStart(4) +
        '    ' +
        xVal.toFixed(3).padStart(8) +
        yVal.toFixed(3).padStart(8) +
        zVal.toFixed(3).padStart(8) +
        '  1.00' +
        charge.padStart(6) +
        '          ' +
        element.toUpperCase().padStart(2);

      pdbLines.push(pdbLine.slice(0, 80).padEnd(80));
      atomSerial += 1;
    }
  }

  return pdbLines.join('\n');
}

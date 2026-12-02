import {
  METAL_ELEMENTS,
  type ExtractedInteractions,
  type HighlightResidue,
  type InteractionCategory,
  type ParsedInteractionEdge,
  type Point3D,
} from './types';
import { dist3D, formatPaperResidueLabel, parseResidueToken } from './pdbqtUtils';

const ITYPE_TO_CATEGORY: Record<string, InteractionCategory> = {
  metal: 'metal_complex',
  metal_complex: 'metal_complex',
  coordination: 'metal_complex',
  h_bond: 'hydrogen_bond',
  hbond: 'hydrogen_bond',
  hydrogen_bond: 'hydrogen_bond',
  hydrogen_bonds: 'hydrogen_bond',
  salt_bridge: 'salt_bridge',
  salt_bridges: 'salt_bridge',
  pi_cation: 'salt_bridge',
  pi_stack: 'pi_stacking',
  pi_pi: 'pi_stacking',
  pi_stacking: 'pi_stacking',
  halogen: 'halogen_bond',
  halogen_bond: 'halogen_bond',
  halogen_bonds: 'halogen_bond',
  hydrophobic: 'hydrophobic',
  hydrophobic_contacts: 'hydrophobic',
};

const AROMATIC_RESIDUES = new Set(['PHE', 'TYR', 'TRP', 'HIS', 'HID', 'HIE', 'HIP']);
const AROMATIC_SIDECHAIN_ATOMS = new Set([
  'CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ',
  'NE1', 'CE3', 'CZ2', 'CZ3', 'CH2',
  'ND1', 'NE2',
]);

function summaryOfPose(pose: any): Record<string, any> {
  if (!pose?.interaction_summary) return {};
  if (typeof pose.interaction_summary === 'string') {
    try {
      return JSON.parse(pose.interaction_summary);
    } catch {
      return {};
    }
  }
  return pose.interaction_summary;
}

function toPoint(arr: any): Point3D | null {
  if (!Array.isArray(arr) || arr.length < 3) return null;
  const x = Number(arr[0]);
  const y = Number(arr[1]);
  const z = Number(arr[2]);
  if (![x, y, z].every(Number.isFinite)) return null;
  return { x, y, z };
}

function atomPoint(atom: any): Point3D | null {
  if (!atom) return null;
  const x = Number(atom.x);
  const y = Number(atom.y);
  const z = Number(atom.z);
  if (![x, y, z].every(Number.isFinite)) return null;
  return { x, y, z };
}

function isHeavyAtom(atom: any): boolean {
  const elem = String(atom?.elem || atom?.element || '').toUpperCase();
  return elem !== 'H' && elem !== 'D' && elem !== '';
}

function centroidOfAtoms(atoms: any[]): Point3D | null {
  let n = 0;
  let sx = 0;
  let sy = 0;
  let sz = 0;
  for (const a of atoms) {
    const pt = atomPoint(a);
    if (!pt) continue;
    sx += pt.x;
    sy += pt.y;
    sz += pt.z;
    n += 1;
  }
  return n > 0 ? { x: sx / n, y: sy / n, z: sz / n } : null;
}

function findResidueAtoms(receptorModel: any, chain?: string, resi?: number, resn?: string): any[] {
  if (!receptorModel?.selectedAtoms) return [];
  const trySelect = (sel: Record<string, any>) => {
    try {
      return receptorModel.selectedAtoms(sel) || [];
    } catch {
      return [];
    }
  };
  if (chain && resi != null && Number.isFinite(resi)) {
    const a = trySelect({ chain, resi });
    if (a.length > 0) return a;
  }
  if (resi != null && Number.isFinite(resi)) {
    const a = trySelect({ resi });
    if (a.length > 0) return a;
  }
  if (resn && resi != null && Number.isFinite(resi)) {
    const a = trySelect({ resn, resi });
    if (a.length > 0) return a;
  }
  return [];
}

function nearestAtomToPoint(atoms: any[], target: Point3D, preferHeavy = true): any | null {
  let best: any = null;
  let bestD = Infinity;
  for (const a of atoms) {
    if (preferHeavy && !isHeavyAtom(a)) continue;
    const pt = atomPoint(a);
    if (!pt) continue;
    const d = dist3D(pt, target);
    if (d < bestD) {
      bestD = d;
      best = a;
    }
  }
  if (!best && preferHeavy) return nearestAtomToPoint(atoms, target, false);
  return best;
}

function closestAtomPair(atomsA: any[], atomsB: any[], heavyOnly = true): { a: any; b: any; dist: number } | null {
  let best: { a: any; b: any; dist: number } | null = null;
  for (const a of atomsA) {
    if (heavyOnly && !isHeavyAtom(a)) continue;
    const pa = atomPoint(a);
    if (!pa) continue;
    for (const b of atomsB) {
      if (heavyOnly && !isHeavyAtom(b)) continue;
      const pb = atomPoint(b);
      if (!pb) continue;
      const d = dist3D(pa, pb);
      if (!best || d < best.dist) {
        best = { a, b, dist: d };
      }
    }
  }
  return best;
}

function findLigandAtomByIdx(ligAtoms: any[], rawIdx: unknown): any | null {
  if (rawIdx == null || !ligAtoms.length) return null;
  const idx = Number(rawIdx);
  if (!Number.isFinite(idx)) return null;
  if (idx >= 0 && idx < ligAtoms.length) {
    return ligAtoms[idx];
  }
  const bySerial = ligAtoms.find((a: any) => Number(a.serial) === idx || Number(a.index) === idx);
  return bySerial || null;
}

/**
 * 提取真 PLIP + 催化金属螯合 + π-π 堆积原子级 3D 互作边与高亮残基
 */
export function extractStructuredInteractions(params: {
  pose?: any;
  agroTrustGate?: Record<string, any> | null;
  interactionsOverride?: any[];
  receptorModel: any;
  ligandModel: any;
}): ExtractedInteractions {
  const { pose, agroTrustGate, interactionsOverride, receptorModel, ligandModel } = params;
  const receptorAtoms: any[] = receptorModel?.selectedAtoms?.({}) || [];
  const ligandAtoms: any[] = ligandModel?.selectedAtoms?.({}) || [];

  if (!receptorAtoms.length || !ligandAtoms.length) {
    return { edges: [], residues: [], metalResidues: [] };
  }

  // 检查是否存在多蛋白链以决定残基标签是否加链名
  const chains = new Set(
    receptorAtoms
      .filter((a: any) => !a.hetflag)
      .map((a: any) => String(a.chain || 'A').trim())
      .filter(Boolean)
  );
  const showChain = chains.size > 1;

  const summary = summaryOfPose(pose);
  const gate = agroTrustGate || summary.agro_trust_gate || {};
  const edges: ParsedInteractionEdge[] = [];

  const isDuplicateEdge = (cat: InteractionCategory, s: Point3D, e: Point3D): boolean =>
    edges.some(
      (ex) =>
        ex.category === cat &&
        ((dist3D(ex.start, s) < 0.3 && dist3D(ex.end, e) < 0.3) ||
          (dist3D(ex.start, e) < 0.3 && dist3D(ex.end, s) < 0.3))
    );

  const pushEdge = (edge: ParsedInteractionEdge) => {
    if (!Number.isFinite(edge.distance) || edge.distance > 7.5) return;
    if (isDuplicateEdge(edge.category, edge.start, edge.end)) return;
    edges.push(edge);
  };

  // ── 源 1：PLIP / summary.interactions 原子级 3D 坐标 ─────────────────
  const rawInteractions: any[] = Array.isArray(interactionsOverride)
    ? interactionsOverride
    : Array.isArray(summary.interactions)
      ? summary.interactions
      : Array.isArray(summary.plip_interactions)
        ? summary.plip_interactions
        : [];

  for (let i = 0; i < rawInteractions.length; i++) {
    const row = rawInteractions[i];
    if (!row || typeof row !== 'object') continue;
    const rawType = String(row.itype || row.type || '').trim().toLowerCase();
    const cat = ITYPE_TO_CATEGORY[rawType];
    if (!cat) continue;

    const tok = parseResidueToken(
      row.residue_id ||
        `${row.chain ? `${row.chain}:` : ''}${row.residue || ''}${row.resnr != null && !/\d/.test(String(row.residue || '')) ? row.resnr : ''}`
    );
    const chain = String(row.chain || tok?.chain || 'A').trim();
    const resi = row.resnr != null && Number.isFinite(Number(row.resnr)) ? Number(row.resnr) : tok?.resi;
    const rawRes = String(row.resname || row.residue || tok?.resn || '').replace(/-?\d+.*/, '').trim().toUpperCase();
    if (resi == null) continue;

    const resAtoms = findResidueAtoms(receptorModel, chain, resi, rawRes);
    const actualResn = (rawRes || String(resAtoms[0]?.resn || '')).toUpperCase();
    const residueId = `${chain}:${actualResn}${resi}`;
    const label = formatPaperResidueLabel(actualResn, resi, chain, showChain);

    let ligPt = toPoint(row.lig_3d_coords);
    let protPt = toPoint(row.prot_3d_coords);

    // 金属配位通常仅给出 lig_3d_coords，补查受体金属坐标
    if (!protPt && resAtoms.length > 0 && ligPt) {
      const nearest = nearestAtomToPoint(resAtoms, ligPt, true);
      protPt = atomPoint(nearest);
    }
    if (!ligPt && protPt) {
      const nearestLig = nearestAtomToPoint(ligandAtoms, protPt, true);
      ligPt = atomPoint(nearestLig);
    }
    if ((!protPt || !ligPt) && resAtoms.length > 0) {
      const pair = closestAtomPair(resAtoms, ligandAtoms, true);
      if (pair) {
        protPt = atomPoint(pair.a);
        ligPt = atomPoint(pair.b);
      }
    }
    if (!protPt || !ligPt) continue;

    const dist =
      row.distance != null && Number.isFinite(Number(row.distance))
        ? Number(row.distance)
        : Number(dist3D(protPt, ligPt).toFixed(2));

    pushEdge({
      id: `plip_${i}_${residueId}_${cat}`,
      category: cat,
      residueId,
      residueLabel: label,
      chain,
      resi,
      resn: actualResn,
      start: protPt,
      end: ligPt,
      distance: dist,
      subtype: row.subtype || undefined,
      source: 'plip',
    });
  }

  // ── 源 2：Agro-Trust Gate 催化金属多齿螯合完整补充 ──────────────────
  const metalContacts: any[] = gate?.metal_coordination?.contacts || [];
  for (let i = 0; i < metalContacts.length; i++) {
    const mc = metalContacts[i];
    if (!mc || typeof mc !== 'object') continue;
    const tok = parseResidueToken(mc.metal_rid || '');
    const chain = tok?.chain || 'A';
    const resi = tok?.resi;
    const resn = (mc.metal_elem || tok?.resn || 'MET').toUpperCase();
    if (resi == null) continue;

    let resAtoms = findResidueAtoms(receptorModel, chain, resi, resn);
    if (!resAtoms.length) {
      resAtoms = receptorAtoms.filter((a: any) =>
        METAL_ELEMENTS.includes(String(a.elem || a.element || '').toUpperCase())
      );
    }
    const metalAtom = resAtoms[0];
    const protPt = atomPoint(metalAtom);
    if (!protPt) continue;

    let ligAtom = findLigandAtomByIdx(ligandAtoms, mc.ligand_atom_idx);
    // 验证匹配到的配体原子距离是否贴合 mc.distance_A，否则按元素与距离精配
    const targetDist = Number(mc.distance_A);
    let ligPt = atomPoint(ligAtom);
    if (!ligPt || (Number.isFinite(targetDist) && Math.abs(dist3D(protPt, ligPt) - targetDist) > 0.45)) {
      const wantedElem = String(mc.ligand_elem || '').toUpperCase();
      let bestA: any = null;
      let bestErr = Infinity;
      for (const la of ligandAtoms) {
        if (!isHeavyAtom(la)) continue;
        const elem = String(la.elem || la.element || '').toUpperCase();
        if (wantedElem && elem !== wantedElem && !['N', 'O', 'S'].includes(elem)) continue;
        const lp = atomPoint(la);
        if (!lp) continue;
        const d = dist3D(protPt, lp);
        const err = Number.isFinite(targetDist) ? Math.abs(d - targetDist) : d;
        if (d <= 3.1 && err < bestErr) {
          bestErr = err;
          bestA = la;
        }
      }
      if (bestA) {
        ligAtom = bestA;
        ligPt = atomPoint(bestA);
      }
    }
    if (!ligPt) continue;

    const actResn = String(metalAtom.resn || resn).toUpperCase();
    const actResi = Number(metalAtom.resi ?? resi);
    const actChain = String(metalAtom.chain || chain || 'A').trim();
    const residueId = `${actChain}:${actResn}${actResi}`;
    pushEdge({
      id: `metal_${i}_${residueId}`,
      category: 'metal_complex',
      residueId,
      residueLabel: formatPaperResidueLabel(actResn, actResi, actChain, showChain),
      chain: actChain,
      resi: actResi,
      resn: actResn,
      start: protPt,
      end: ligPt,
      distance: Number(dist3D(protPt, ligPt).toFixed(2)),
      subtype: gate?.metal_coordination?.bidentate_chelation ? 'bidentate_chelation' : 'coordination',
      source: 'agro_metal',
    });
  }

  // ── 源 3：芳香 π-π 堆积（夹心识别）与卤键 ────────────────────────────
  const piList: any[] = gate?.special_interactions?.pi_stackings || [];
  for (let i = 0; i < piList.length; i++) {
    const pi = piList[i];
    if (!pi || typeof pi !== 'object') continue;
    const tok = parseResidueToken(pi.receptor_rid || '');
    if (!tok || tok.resi == null) continue;
    const chain = tok.chain || 'A';
    const resAtoms = findResidueAtoms(receptorModel, chain, tok.resi, tok.resn);
    if (!resAtoms.length) continue;
    const actResn = String(resAtoms[0].resn || tok.resn || 'PHE').toUpperCase();
    const ringAtoms = resAtoms.filter((a: any) =>
      AROMATIC_SIDECHAIN_ATOMS.has(String(a.atom || '').trim().toUpperCase())
    );
    const recRingCenter = centroidOfAtoms(ringAtoms.length >= 4 ? ringAtoms : resAtoms.filter(isHeavyAtom));
    if (!recRingCenter) continue;

    // 从配体上选取离该芳香环心 6.0 Å 内最近的芳香/重原子簇重心作为堆积中心
    const heavyLig = ligandAtoms.filter(isHeavyAtom);
    const anchorLig = nearestAtomToPoint(heavyLig, recRingCenter, true);
    const anchorPt = atomPoint(anchorLig);
    if (!anchorPt) continue;
    const clusterLig = heavyLig.filter((a: any) => {
      const p = atomPoint(a);
      return p && dist3D(p, anchorPt) <= 2.3;
    });
    const ligCenter = centroidOfAtoms(clusterLig.length >= 3 ? clusterLig : [anchorLig]);
    if (!ligCenter) continue;

    const residueId = `${chain}:${actResn}${tok.resi}`;
    const dist =
      pi.distance_A != null && Number.isFinite(Number(pi.distance_A))
        ? Number(Number(pi.distance_A).toFixed(2))
        : Number(dist3D(recRingCenter, ligCenter).toFixed(2));
    pushEdge({
      id: `pi_${i}_${residueId}`,
      category: 'pi_stacking',
      residueId,
      residueLabel: formatPaperResidueLabel(actResn, tok.resi, chain, showChain),
      chain,
      resi: tok.resi,
      resn: actResn,
      start: recRingCenter,
      end: ligCenter,
      distance: dist,
      subtype: pi.type || 'parallel',
      source: 'agro_pi',
    });
  }

  // ── 源 4：binding_residues 补充（若某分类仅存在残基名而无逐原子边）─────
  const br: Record<string, string[]> = summary.binding_residues || {};
  for (const [key, resTokens] of Object.entries(br)) {
    const cat = ITYPE_TO_CATEGORY[key.toLowerCase()];
    if (!cat || !Array.isArray(resTokens)) continue;
    for (const token of resTokens) {
      const tok = parseResidueToken(token);
      if (!tok || tok.resi == null) continue;
      const chain = tok.chain || 'A';
      const resAtoms = findResidueAtoms(receptorModel, chain, tok.resi, tok.resn);
      if (!resAtoms.length) continue;
      const actResn = String(resAtoms[0].resn || tok.resn || '').toUpperCase();
      const residueId = `${chain}:${actResn}${tok.resi}`;
      const alreadyHas = edges.some((e) => e.residueId === residueId && e.category === cat);
      if (alreadyHas) continue;
      const pair = closestAtomPair(resAtoms, ligandAtoms, true);
      if (!pair || pair.dist > 5.5) continue;
      const pa = atomPoint(pair.a)!;
      const pb = atomPoint(pair.b)!;
      pushEdge({
        id: `br_${cat}_${residueId}`,
        category: cat,
        residueId,
        residueLabel: formatPaperResidueLabel(actResn, tok.resi, chain, showChain),
        chain,
        resi: tok.resi,
        resn: actResn,
        start: pa,
        end: pb,
        distance: Number(pair.dist.toFixed(2)),
        source: 'binding_summary',
      });
    }
  }

  // ── 源 5：无 pose（如突变/机理独立预览页）时的轻量几何回退 ─────────────
  if (!pose && edges.length === 0) {
    const resMap = new Map<string, { recAtom: any; ligAtom: any; dist: number; cat: InteractionCategory }>();
    for (const la of ligandAtoms) {
      if (!isHeavyAtom(la)) continue;
      const lp = atomPoint(la);
      if (!lp) continue;
      const le = String(la.elem || la.element || '').toUpperCase();
      for (const ra of receptorAtoms) {
        if (!isHeavyAtom(ra)) continue;
        const rp = atomPoint(ra);
        if (!rp) continue;
        const d = dist3D(lp, rp);
        if (d > 4.0) continue;
        const re = String(ra.elem || ra.element || '').toUpperCase();
        const isMetal = METAL_ELEMENTS.includes(re);
        let cat: InteractionCategory | null = null;
        if (isMetal && ['N', 'O', 'S'].includes(le) && d <= 2.8) {
          cat = 'metal_complex';
        } else if (['N', 'O'].includes(le) && ['N', 'O'].includes(re) && d <= 3.35) {
          cat = 'hydrogen_bond';
        } else if (le === 'C' && re === 'C' && d <= 3.9 && !ra.hetflag) {
          cat = 'hydrophobic';
        }
        if (!cat) continue;
        const rk = `${ra.chain || 'A'}:${String(ra.resn || '').toUpperCase()}${ra.resi}_${cat}`;
        const prev = resMap.get(rk);
        if (!prev || d < prev.dist) {
          resMap.set(rk, { recAtom: ra, ligAtom: la, dist: d, cat });
        }
      }
    }
    for (const [rk, hit] of resMap.entries()) {
      const ch = String(hit.recAtom.chain || 'A').trim();
      const rsn = String(hit.recAtom.resn || '').toUpperCase();
      const rsi = Number(hit.recAtom.resi);
      const rid = `${ch}:${rsn}${rsi}`;
      pushEdge({
        id: `geo_${rk}`,
        category: hit.cat,
        residueId: rid,
        residueLabel: formatPaperResidueLabel(rsn, rsi, ch, showChain),
        chain: ch,
        resi: rsi,
        resn: rsn,
        start: atomPoint(hit.recAtom)!,
        end: atomPoint(hit.ligAtom)!,
        distance: Number(hit.dist.toFixed(2)),
        source: 'geometric_fallback',
      });
    }
  }

  // ── 汇总需要展示侧链与标签的高亮残基 ─────────────────────────────────
  const resBucket = new Map<string, HighlightResidue>();
  const ensureRes = (chain: string, resi: number, resn: string, cat: InteractionCategory, coord: Point3D) => {
    const rid = `${chain}:${resn}${resi}`;
    const isMetal =
      cat === 'metal_complex' ||
      METAL_ELEMENTS.includes(resn) ||
      AROMATIC_RESIDUES.size < 0; // type clarity
    const prev = resBucket.get(rid);
    if (prev) {
      if (!prev.categories.includes(cat)) prev.categories.push(cat);
      return;
    }
    resBucket.set(rid, {
      chain,
      resi,
      resn,
      residueId: rid,
      label: formatPaperResidueLabel(resn, resi, chain, showChain),
      isMetal,
      categories: [cat],
      anchorCoord: coord,
    });
  };

  for (const e of edges) {
    ensureRes(e.chain, e.resi, e.resn, e.category, e.start);
  }

  // 若 summary.contact_residues 存在而尚未建边（如仅邻接残基），也保证有侧链展示
  const contactTokens: string[] = Array.isArray(summary.contact_residues) ? summary.contact_residues : [];
  for (const tokStr of contactTokens) {
    const tok = parseResidueToken(tokStr);
    if (!tok || tok.resi == null) continue;
    const ch = tok.chain || 'A';
    const resAtoms = findResidueAtoms(receptorModel, ch, tok.resi, tok.resn);
    if (!resAtoms.length) continue;
    const actResn = String(resAtoms[0].resn || tok.resn || '').toUpperCase();
    const rid = `${ch}:${actResn}${tok.resi}`;
    if (resBucket.has(rid)) continue;
    const anchor = atomPoint(resAtoms.find((a: any) => String(a.atom).trim() === 'CA') || resAtoms[0]);
    if (!anchor) continue;
    ensureRes(ch, tok.resi, actResn, METAL_ELEMENTS.includes(actResn) ? 'metal_complex' : 'hydrophobic', anchor);
  }

  const allResidues = Array.from(resBucket.values());
  return {
    edges,
    residues: allResidues.filter((r) => !r.isMetal),
    metalResidues: allResidues.filter((r) => r.isMetal),
  };
}

/**
 * 搜集距配体 radiusA Å 内的蛋白残基列表（供 4.5 Å 全口袋残基模式使用）
 */
export function pocketResiduesWithin(receptorModel: any, ligandModel: any, radiusA = 4.5): Array<{ chain: string; resi: number; resn: string }> {
  const recAtoms: any[] = receptorModel?.selectedAtoms?.({ hetflag: false }) || [];
  const ligAtoms: any[] = (ligandModel?.selectedAtoms?.({}) || []).filter(isHeavyAtom);
  if (!recAtoms.length || !ligAtoms.length) return [];

  const r2 = radiusA * radiusA;
  const seen = new Map<string, { chain: string; resi: number; resn: string }>();
  for (const ra of recAtoms) {
    if (!isHeavyAtom(ra)) continue;
    const key = `${ra.chain || 'A'}_${ra.resi}_${ra.resn}`;
    if (seen.has(key)) continue;
    for (const la of ligAtoms) {
      const dx = ra.x - la.x;
      const dy = ra.y - la.y;
      const dz = ra.z - la.z;
      if (dx * dx + dy * dy + dz * dz <= r2) {
        seen.set(key, {
          chain: String(ra.chain || 'A').trim(),
          resi: Number(ra.resi),
          resn: String(ra.resn || '').toUpperCase(),
        });
        break;
      }
    }
  }
  return Array.from(seen.values());
}

'use client';

import React, {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
} from 'react';
import {
  Camera,
  ChevronDown,
  ChevronUp,
  Crosshair,
  Download,
  FileCode2,
  Layers,
  Maximize2,
  RotateCcw,
  Ruler,
  SlidersHorizontal,
  Tag,
} from 'lucide-react';
import {
  CHAIN_PALETTE,
  CPK_ATOM_COLORS,
  INTERACTION_CATEGORIES,
  INTERACTION_EN_LABELS,
  INTERACTION_STYLES,
  LIGAND_CARBON_HEX,
  METAL_ELEMENTS,
  NC_PASTEL_STOPS,
  PROTEIN_COLOR_SCHEMES,
  PROTEIN_RESIDUES,
  SS_COLORS,
  WATER_RESIDUES,
  type BgOption,
  type ExportResolution,
  type ExtractedInteractions,
  type HydrogenDisplay,
  type InteractionCategory,
  type LigandPalette,
  type LigandRep,
  type MoleculeViewerProps,
  type MoleculeViewerRef,
  type Point3D,
  type ProteinColorScheme,
  type PubPreset,
  type ResidueScope,
  type SurfaceOption,
  type ViewScope,
} from './MoleculeViewer/types';
import { convertPdbqtToPdb, dist3D, parseResidueToken, sdfCentroid } from './MoleculeViewer/pdbqtUtils';
import { extractStructuredInteractions, pocketResiduesWithin } from './MoleculeViewer/interactionParser';
import { useI18n } from '@/lib/i18n';

export type { MoleculeViewerProps, MoleculeViewerRef };

declare global {
  interface Window {
    $3Dmol: any;
  }
}

const PRESET_LABELS: Array<{ id: PubPreset; label: string; labelEn: string; desc: string; descEn: string }> = [
  { id: 'publication', label: '出版顶刊', labelEn: 'Publication', desc: '纯白底 · 通透银蓝 Cartoon · 琥珀配体 · 完整 PLIP 虚线', descEn: 'Pure white background · slate cartoon · amber ligand · full PLIP dashed contacts' },
  { id: 'binding_closeup', label: '仅互作特写', labelEn: 'Binding Closeup', desc: '隐藏蛋白主链，仅保留配体 + 关键互作残基 + 金属 + 键长（正交）', descEn: 'Hide backbone; retain ligand, key interacting side chains, metals & distances' },
  { id: 'pocket_surface', label: '口袋表面', labelEn: 'Pocket Surface', desc: '叠加口袋 8 Å 半透明凹槽表面展示空间契合', descEn: 'Overlay 8 Å translucent pocket SES surface for shape complementarity' },
  { id: 'illustrate', label: '矢量描边', labelEn: 'Outline', desc: '黑边 Outline 轮廓增强卡通插画质感', descEn: 'Ink outline mode for crisp figure illustration' },
  { id: 'dark_presentation', label: '深色演示', labelEn: 'Dark Slide', desc: '深空藏青底高对比演示风格，适合汇报 PPT', descEn: 'High-contrast dark navy canvas tailored for presentations' },
];

const VIEW_SCOPE_LABELS: Array<{ id: ViewScope; label: string; labelEn: string }> = [
  { id: 'full_protein', label: '完整靶标蛋白', labelEn: 'Full Receptor' },
  { id: 'interacting_subunits', label: '仅配体与互作亚基', labelEn: 'Interacting Chains' },
  { id: 'pocket_ribbon', label: '10 Å 局部口袋飘带', labelEn: '10 Å Pocket Ribbon' },
  { id: 'ligand_residues_only', label: '仅配体与互作残基', labelEn: 'Ligand & Residues Only' },
];

function rgbToHex(r: number, g: number, b: number): string {
  const clamp = (v: number) => Math.max(0, Math.min(255, Math.round(v)));
  return '#' + [clamp(r), clamp(g), clamp(b)].map((v) => v.toString(16).padStart(2, '0')).join('');
}

function interpolateStops(t: number, stops: Array<[number, number, number]>): string {
  const u = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(u));
  const f = u - idx;
  const a = stops[idx];
  const b = stops[idx + 1];
  return rgbToHex(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f);
}

/**
 * 构建 7 套顶刊级蛋白主链 Cartoon 着色参数（含 colorfunc 动态逐残基着色）
 */
function buildProteinCartoonSpec(
  recModel: any,
  scheme: ProteinColorScheme,
  isDark: boolean,
  opacity: number,
  thickness = 0.34,
  illustrateMode = false
): Record<string, any> {
  const base: Record<string, any> = {
    style: 'oval',
    thickness,
    arrows: true,
    opacity,
  };

  if (scheme === 'slate_silver') {
    return { ...base, color: isDark ? '#64748B' : illustrateMode ? '#93B4CE' : '#CBD5E1' };
  }
  if (scheme === 'sage_teal') {
    return { ...base, color: isDark ? '#4E8A81' : '#8FB8B0' };
  }
  if (scheme === 'warm_ivory') {
    return { ...base, color: isDark ? '#94A3B8' : '#E5DFD3' };
  }
  if (scheme === 'secondary_structure') {
    const loopHex = isDark ? '#64748B' : SS_COLORS.c;
    return {
      ...base,
      colorfunc: (atom: any) => {
        if (atom?.ss === 'h') return SS_COLORS.h;
        if (atom?.ss === 's') return SS_COLORS.s;
        return loopHex;
      },
    };
  }

  const allAtoms: any[] = recModel?.selectedAtoms?.({ hetflag: false }) || [];
  if (scheme === 'by_chain') {
    const chains = Array.from(new Set(allAtoms.map((a) => String(a.chain || 'A').trim()))).sort();
    const chainMap = new Map<string, string>();
    chains.forEach((ch, idx) => chainMap.set(ch, CHAIN_PALETTE[idx % CHAIN_PALETTE.length]));
    return {
      ...base,
      colorfunc: (atom: any) => chainMap.get(String(atom?.chain || 'A').trim()) || CHAIN_PALETTE[0],
    };
  }

  if (scheme === 'nc_pastel') {
    const bounds = new Map<string, { min: number; max: number }>();
    for (const a of allAtoms) {
      const ch = String(a.chain || 'A').trim();
      const rs = Number(a.resi);
      if (!Number.isFinite(rs)) continue;
      const b = bounds.get(ch);
      if (!b) bounds.set(ch, { min: rs, max: rs });
      else {
        if (rs < b.min) b.min = rs;
        if (rs > b.max) b.max = rs;
      }
    }
    return {
      ...base,
      colorfunc: (atom: any) => {
        const ch = String(atom?.chain || 'A').trim();
        const b = bounds.get(ch);
        if (!b || b.max <= b.min) return '#4E9A96';
        const t = (Number(atom?.resi) - b.min) / (b.max - b.min);
        return interpolateStops(t, NC_PASTEL_STOPS);
      },
    };
  }

  // plddt_confidence
  let maxB = 1.0;
  for (let i = 0; i < Math.min(allAtoms.length, 300); i++) {
    if (Number(allAtoms[i]?.b) > maxB) maxB = Number(allAtoms[i].b);
  }
  const scale100 = maxB > 1.5;
  return {
    ...base,
    colorfunc: (atom: any) => {
      const raw = Number(atom?.b);
      if (!Number.isFinite(raw)) return '#94A3B8';
      const val = scale100 ? raw : raw * 100;
      if (val >= 90) return '#2563EB';
      if (val >= 70) return '#38BDF8';
      if (val >= 50) return '#EAB308';
      return '#F97316';
    },
  };
}

const HYDROPHOBIC_SET = ['ALA', 'VAL', 'LEU', 'ILE', 'MET', 'PHE', 'TRP', 'PRO'];
const HYDROPHILIC_SET = ['ARG', 'LYS', 'ASP', 'GLU', 'ASN', 'GLN', 'HIS', 'HID', 'HIE', 'HIP', 'SER', 'THR', 'TYR', 'CYS', 'GLY'];
const HEAVY_ELEMS = ['C', 'N', 'O', 'S', 'P', 'F', 'CL', 'BR', 'I', 'B', 'SE'];

/**
 * 统一对选定原子施加碳骨架色 + 标准 CPK 杂原子色（半键着色，PyMOL 级质感）
 */
function styleWithCpk(
  model: any,
  baseSel: Record<string, any>,
  styleFactory: (color: string) => Record<string, any>,
  carbonHex: string,
  hydrogenMode: HydrogenDisplay = 'none',
  useAdd = false
) {
  if (!model || typeof model.setStyle !== 'function') return;
  model.setStyle({ ...baseSel, elem: 'C' }, styleFactory(carbonHex), useAdd);
  for (const [el, hex] of Object.entries(CPK_ATOM_COLORS)) {
    if (el === 'H') continue;
    model.setStyle({ ...baseSel, elem: el }, styleFactory(hex), useAdd);
  }
  if (hydrogenMode === 'all') {
    model.setStyle({ ...baseSel, elem: 'H' }, styleFactory(CPK_ATOM_COLORS.H), useAdd);
  }
}

function fitPocketOrAll(
  viewer: any,
  hasPose: boolean,
  ligandSdf?: string | null,
  ligandModel?: any,
  extracted?: ExtractedInteractions | null
): boolean {
  try {
    let points: Point3D[] = [];
    if (ligandModel?.selectedAtoms) {
      for (const a of (ligandModel.selectedAtoms({}) || [])) {
        if (Number.isFinite(a.x) && Number.isFinite(a.y) && Number.isFinite(a.z)) {
          points.push({ x: a.x, y: a.y, z: a.z });
        }
      }
    }
    if (!points.length && hasPose) {
      const c = sdfCentroid(ligandSdf);
      if (c) points.push(c);
    }
    if (extracted?.edges?.length) {
      for (const e of extracted.edges) {
        points.push(e.start, e.end);
      }
    }
    if (points.length > 0) {
      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
      for (const p of points) {
        if (p.x < minX) minX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.z < minZ) minZ = p.z;
        if (p.x > maxX) maxX = p.x;
        if (p.y > maxY) maxY = p.y;
        if (p.z > maxZ) maxZ = p.z;
      }
      const cx = (minX + maxX) / 2;
      const cy = (minY + maxY) / 2;
      const cz = (minZ + maxZ) / 2;
      const halfSpan = Math.max(6.2, Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.55 + 2.5);
      const r2 = halfSpan * halfSpan;
      viewer.zoomTo({
        predicate: (atom: any) =>
          (atom.x - cx) ** 2 + (atom.y - cy) ** 2 + (atom.z - cz) ** 2 <= r2,
      });
      viewer.zoom(0.88);
      viewer.render();
      return true;
    }
    viewer.zoomTo();
    viewer.zoom(0.88);
    viewer.render();
  } catch { /* disposed */ }
  return false;
}

const MoleculeViewer = forwardRef<MoleculeViewerRef, MoleculeViewerProps>(({
  receptorPdb,
  ligandPdbqt,
  ligandSdf,
  ghostPdbqt,
  comparisonSdf,
  comparisonLabel,
  ensembleSdfs,
  agroTrustGate,
  interactionsOverride,
  pose,
  pocket,
  width = 960,
  height = 580,
  ligandName,
  affinity,
  showGridBox,
  onExportPdf,
  onExportPml,
  taskId,
  candidateId,
  center,
  size,
  renderStyle: initialRenderStyle,
  surfaceMode: initialSurfaceMode,
  ligandStyle: initialLigandStyle,
}, ref) => {
  const { isEn, pick } = useI18n();
  const containerRef = useRef<HTMLDivElement>(null);
  const viewerRef = useRef<any>(null);
  const threeDmolRef = useRef<any>(null);
  const didFitRef = useRef(false);

  // 模型引用（不再猜测易漂移的数字模型索引）
  const receptorModelRef = useRef<any>(null);
  const ligandModelRef = useRef<any>(null);
  const comparisonModelRef = useRef<any>(null);
  const ensembleModelsRef = useRef<any[]>([]);
  const extractedRef = useRef<ExtractedInteractions>({ edges: [], residues: [], metalResidues: [] });
  const focusShapesRef = useRef<any[]>([]);
  const measureShapesRef = useRef<any[]>([]);
  const focusedResidueRef = useRef<string | null>(null);

  const [isClient, setIsClient] = useState(false);
  const [layoutReady, setLayoutReady] = useState(false);
  const [isViewerReady, setIsViewerReady] = useState(false);
  const [viewerError, setViewerError] = useState<string | null>(null);

  // ── 出版级渲染状态（默认即顶刊论文标准，告别蜘蛛网线） ───────────────
  const [preset, setPreset] = useState<PubPreset>(() => {
    if (initialRenderStyle === 'cell' || initialSurfaceMode === 'neutral_surface') return 'pocket_surface';
    if (initialRenderStyle === 'professional') return 'illustrate';
    return 'publication';
  });
  const [surfaceOpt, setSurfaceOpt] = useState<SurfaceOption>(() => {
    if (initialSurfaceMode === 'hydrophobic') return 'hydrophobic';
    if (initialSurfaceMode === 'neutral_surface') return 'pocket_ses';
    return 'none';
  });
  const [ligandRep, setLigandRep] = useState<LigandRep>(() => {
    if (initialLigandStyle === 'line' || initialLigandStyle === 'cross') return 'line';
    if (initialLigandStyle === 'sphere') return 'sphere';
    return 'stick';
  });
  const [ligandPalette, setLigandPalette] = useState<LigandPalette>('amber');
  const [viewScope, setViewScope] = useState<ViewScope>('full_protein');
  const [proteinScheme, setProteinScheme] = useState<ProteinColorScheme>('slate_silver');
  const [hidePeptideBackbone, setHidePeptideBackbone] = useState<boolean>(true);
  const [proteinOpacity, setProteinOpacity] = useState<number>(0.78);
  const [hydrogenDisplay, setHydrogenDisplay] = useState<HydrogenDisplay>('polar');
  const [residueScope, setResidueScope] = useState<ResidueScope>('plip');
  const [bgOpt, setBgOpt] = useState<BgOption>('white');
  const [orthographic, setOrthographic] = useState<boolean>(false);
  const [depthCue, setDepthCue] = useState<boolean>(true);
  const [slabEnabled, setSlabEnabled] = useState<boolean>(false);
  const [slabHalfWidth, setSlabHalfWidth] = useState<number>(18);
  const [outlineEnabled, setOutlineEnabled] = useState<boolean>(false);
  const [showResidueLabels, setShowResidueLabels] = useState<boolean>(true);
  const [showDistanceLabels, setShowDistanceLabels] = useState<boolean>(false);
  const [boxVisible, setBoxVisible] = useState<boolean>(false);

  // 六大互作类别独立开关（默认全部点亮）
  const [enabledCategories, setEnabledCategories] = useState<Record<InteractionCategory, boolean>>({
    metal_complex: true,
    hydrogen_bond: true,
    salt_bridge: true,
    pi_stacking: true,
    halogen_bond: true,
    hydrophobic: true,
  });

  // 悬浮工具栏与面板开关
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [legendOpen, setLegendOpen] = useState(true);
  const [pngMenuOpen, setPngMenuOpen] = useState(false);
  const [exportRes, setExportRes] = useState<ExportResolution>(2400);
  const [transparentPng, setTransparentPng] = useState(false);
  const [cleanPng, setCleanPng] = useState(false);
  const [embedLegendPng, setEmbedLegendPng] = useState(true);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);
  const [isExportingPng, setIsExportingPng] = useState(false);

  // 原子悬浮探针 + 残基聚焦 + 测距/测角
  const [hoverInfo, setHoverInfo] = useState<string | null>(null);
  const [focusedResidue, setFocusedResidue] = useState<string | null>(null);
  const [focusedAtomPair, setFocusedAtomPair] = useState<{ label: string; residueId?: string } | null>(null);
  const [measureMode, setMeasureMode] = useState(false);
  const [measureAtoms, setMeasureAtoms] = useState<Array<{ label: string; coord: Point3D }>>([]);
  const [measureResult, setMeasureResult] = useState<{ a: string; b: string; distance: number } | null>(null);
  const [measureAngle, setMeasureAngle] = useState<{ a: string; b: string; c: string; angle: number } | null>(null);

  const shouldShowGridBox = Boolean(showGridBox) && boxVisible;

  // 当前各互作类别计数（用于左下交互式图例徽章）
  const [edgeCounts, setEdgeCounts] = useState<Record<InteractionCategory, number>>({
    metal_complex: 0,
    hydrogen_bond: 0,
    salt_bridge: 0,
    pi_stacking: 0,
    halogen_bond: 0,
    hydrophobic: 0,
  });

  const flashNotice = useCallback((msg: string) => {
    setStatusNotice(msg);
    window.setTimeout(() => {
      setStatusNotice((prev) => (prev === msg ? null : prev));
    }, 3200);
  }, []);

  // 应用预设风格（一键协调背景、视图范围、蛋白配色、表面、描边、雾化）
  const applyPreset = useCallback((next: PubPreset) => {
    setPreset(next);
    if (next === 'publication') {
      setBgOpt('white');
      setViewScope('full_protein');
      setSurfaceOpt('none');
      setProteinOpacity(0.78);
      setOutlineEnabled(false);
      setDepthCue(true);
      setOrthographic(false);
      setLigandPalette('amber');
      if (residueScope === 'none') setResidueScope('plip');
    } else if (next === 'binding_closeup') {
      setBgOpt('white');
      setViewScope('ligand_residues_only');
      setSurfaceOpt('none');
      setOutlineEnabled(false);
      setDepthCue(false);
      setOrthographic(true);
      setShowResidueLabels(true);
      setShowDistanceLabels(true);
      setLigandPalette('amber');
      if (residueScope === 'none') setResidueScope('plip');
    } else if (next === 'pocket_surface') {
      setBgOpt('white');
      setViewScope('interacting_subunits');
      setSurfaceOpt('pocket_ses');
      setProteinOpacity(0.55);
      setOutlineEnabled(false);
      setDepthCue(true);
    } else if (next === 'illustrate') {
      setBgOpt('white');
      setViewScope('full_protein');
      setSurfaceOpt('none');
      setProteinOpacity(0.92);
      setOutlineEnabled(true);
      setDepthCue(false);
    } else if (next === 'dark_presentation') {
      setBgOpt('dark');
      setViewScope('full_protein');
      setSurfaceOpt('none');
      setProteinOpacity(0.84);
      setOutlineEnabled(false);
      setDepthCue(true);
      setLigandPalette('amber');
    }
  }, [residueScope]);

  useEffect(() => {
    setIsClient(true);
  }, []);

  // ── 清理辅助 Shapes（不误删 GridBox 以外的测量或聚焦标记） ─────────────
  const clearShapeList = (viewer: any, listRef: React.MutableRefObject<any[]>) => {
    if (!viewer || typeof viewer.removeShape !== 'function') {
      listRef.current = [];
      return;
    }
    for (const s of listRef.current) {
      if (s != null) {
        try { viewer.removeShape(s); } catch { /* disposed */ }
      }
    }
    listRef.current = [];
  };

  // ── 核心语义分层渲染引擎（无任何延迟竞态，同步原子清理） ────────────────
  const applySceneStyles = useCallback(() => {
    const viewer = viewerRef.current;
    const $3Dmol = threeDmolRef.current || (typeof window !== 'undefined' ? window.$3Dmol : null);
    if (!viewer) return;

    const isDark = bgOpt === 'dark';
    const bgHex = isDark ? '#0F172A' : bgOpt === 'soft_gray' ? '#F8FAFC' : '#FFFFFF';

    try {
      viewer.setBackgroundColor(bgHex, 1.0);
    } catch { /* ignore */ }

    try {
      viewer.setProjection?.(orthographic ? 'orthographic' : 'perspective');
    } catch { /* ignore */ }

    try {
      viewer.enableFog?.(depthCue);
    } catch { /* ignore */ }

    try {
      if (outlineEnabled) {
        viewer.setViewStyle?.({ style: 'outline', color: isDark ? '#F8FAFC' : '#1E293B', width: 0.035 });
      } else {
        viewer.setViewStyle?.({ style: 'default' });
      }
    } catch { /* ignore */ }

    try {
      if (slabEnabled) {
        viewer.setSlab?.(-slabHalfWidth, slabHalfWidth);
      } else {
        viewer.setSlab?.(-120, 120);
      }
    } catch { /* ignore */ }

    // 彻底清理之前的 Surface、Shape 与 Label，统一在此帧重绘
    try { viewer.removeAllSurfaces?.(); } catch { /* ignore */ }
    try { viewer.removeAllShapes?.(); } catch { /* ignore */ }
    try { viewer.removeAllLabels?.(); } catch { /* ignore */ }
    focusShapesRef.current = [];
    measureShapesRef.current = [];

    const recModel = receptorModelRef.current;
    const ligModel = ligandModelRef.current;

    // 预先解析结构化 PLIP + 催化金属 + π-π 堆积互作（用于互作亚基筛选与居中聚焦）
    let extracted: ExtractedInteractions = { edges: [], residues: [], metalResidues: [] };
    if (recModel && ligModel) {
      extracted = extractStructuredInteractions({
        pose,
        agroTrustGate,
        interactionsOverride,
        receptorModel: recModel,
        ligandModel: ligModel,
      });
    }
    extractedRef.current = extracted;

    // 1. 受体语义分层渲染：先全清空，绝对禁止残留未定样式的细线（蜘蛛网元凶）
    if (recModel) {
      recModel.setStyle({}, {});

      const allRecAtoms: any[] = recModel.selectedAtoms?.({}) || [];
      const allProteinChains = Array.from(
        new Set(allRecAtoms.filter((a: any) => !a.hetflag).map((a: any) => String(a.chain || 'A').trim()))
      ).filter(Boolean);

      if (viewScope !== 'ligand_residues_only') {
        const effOpacity = viewScope === 'pocket_ribbon' ? Math.min(proteinOpacity, 0.5) : proteinOpacity;
        const cartoonSpec = buildProteinCartoonSpec(
          recModel,
          proteinScheme,
          isDark,
          effOpacity,
          0.34,
          preset === 'illustrate' || outlineEnabled
        );

        if (viewScope === 'full_protein') {
          recModel.setStyle({ hetflag: false }, { cartoon: cartoonSpec });
        } else if (viewScope === 'interacting_subunits') {
          const activeChains = new Set<string>();
          for (const e of extracted.edges) {
            if (e.chain) activeChains.add(e.chain);
          }
          for (const r of extracted.residues) {
            if (r.chain) activeChains.add(r.chain);
          }
          if (ligModel) {
            for (const pr of pocketResiduesWithin(recModel, ligModel, 6.0)) {
              if (pr.chain) activeChains.add(pr.chain);
            }
          }
          if (allProteinChains.length > 1 && activeChains.size > 0) {
            recModel.setStyle({ hetflag: false, chain: Array.from(activeChains) }, { cartoon: cartoonSpec });
          } else if (ligModel) {
            const subRes = pocketResiduesWithin(recModel, ligModel, 14.0);
            const resiList = Array.from(new Set(subRes.map((r) => r.resi)));
            if (resiList.length > 0) {
              recModel.setStyle({ hetflag: false, resi: resiList }, { cartoon: cartoonSpec });
            } else {
              recModel.setStyle({ hetflag: false }, { cartoon: cartoonSpec });
            }
          } else {
            recModel.setStyle({ hetflag: false }, { cartoon: cartoonSpec });
          }
        } else if (viewScope === 'pocket_ribbon' && ligModel) {
          const pocketRes = pocketResiduesWithin(recModel, ligModel, 10.0);
          const resiList = Array.from(new Set(pocketRes.map((r) => r.resi)));
          if (resiList.length > 0) {
            recModel.setStyle({ hetflag: false, resi: resiList }, { cartoon: cartoonSpec });
          }
        }
      }

      // 有机非金属非水辅因子（如 HEM / FAD / NAD）
      const cofactorResns = Array.from(
        new Set(
          allRecAtoms
            .filter(
              (a: any) =>
                a.hetflag &&
                !WATER_RESIDUES.includes(String(a.resn || '').toUpperCase()) &&
                !METAL_ELEMENTS.includes(String(a.elem || a.element || '').toUpperCase())
            )
            .map((a: any) => String(a.resn || '').toUpperCase())
            .filter(Boolean)
        )
      );
      if (cofactorResns.length > 0) {
        styleWithCpk(
          recModel,
          { hetflag: true, resn: cofactorResns },
          (c) => ({ stick: { color: c, radius: 0.135 } }),
          isDark ? '#F472B6' : '#BE185D',
          'none',
          true
        );
      }

      // 催化金属离子光泽微球（区分铁钴铜赤红、锌钢青、镁锰钙深翠）
      const metalHexByElem: Record<string, string> = {
        FE: '#B23A3E',
        CO: '#B23A3E',
        CU: '#C2410C',
        ZN: '#4A77A8',
        MG: '#0F766E',
        MN: '#7C3AED',
        CA: '#0D9488',
        NI: '#0F766E',
        MO: '#0369A1',
      };
      for (const el of METAL_ELEMENTS) {
        recModel.setStyle(
          { elem: el },
          { sphere: { scale: 0.56, color: metalHexByElem[el] || '#B23A3E' } }
        );
      }

      // 4.5 Å 内口袋保守结构水（仅展示距离配体较近的晶体水）
      if (ligModel) {
        const ligHeavy = (ligModel.selectedAtoms?.({ elem: HEAVY_ELEMS }) || []);
        const waterAtoms = recModel.selectedAtoms?.({ resn: WATER_RESIDUES }) || [];
        const nearbyWaters = new Set<string>();
        for (const wa of waterAtoms) {
          for (const la of ligHeavy) {
            if (Math.hypot(wa.x - la.x, wa.y - la.y, wa.z - la.z) <= 4.5) {
              nearbyWaters.add(`${wa.chain || 'A'}_${wa.resi}`);
              break;
            }
          }
        }
        for (const wk of nearbyWaters) {
          const [ch, rs] = wk.split('_');
          recModel.setStyle(
            { chain: ch, resi: Number(rs), resn: WATER_RESIDUES, elem: 'O' },
            { sphere: { scale: 0.25, color: '#EF4444', opacity: 0.88 } }
          );
        }
      }
    }

    // 2. 主配体渲染（高对比暖琥珀金/湖青/翡翠/CPK + 半键杂原子配色，隐去碳上杂乱氢）
    if (ligModel) {
      ligModel.setStyle({}, {});
      const carbonHex = LIGAND_CARBON_HEX[ligandPalette];
      const ligSel: Record<string, any> = {};
      if (ligandRep === 'stick') {
        styleWithCpk(ligModel, ligSel, (c) => ({ stick: { color: c, radius: 0.21 } }), carbonHex, hydrogenDisplay, false);
      } else if (ligandRep === 'ball_stick') {
        styleWithCpk(
          ligModel,
          ligSel,
          (c) => ({ stick: { color: c, radius: 0.15 }, sphere: { color: c, scale: 0.27 } }),
          carbonHex,
          hydrogenDisplay,
          false
        );
      } else if (ligandRep === 'sphere') {
        styleWithCpk(ligModel, ligSel, (c) => ({ sphere: { color: c, scale: 0.78 } }), carbonHex, hydrogenDisplay, false);
      } else {
        styleWithCpk(ligModel, ligSel, (c) => ({ line: { color: c, linewidth: 2.5 } }), carbonHex, hydrogenDisplay, false);
      }
    }

    // 3. 比较候选 B（若开启对比）& 全构象叠影（ghost / ensemble）
    if (comparisonModelRef.current) {
      comparisonModelRef.current.setStyle({}, {});
      styleWithCpk(
        comparisonModelRef.current,
        {},
        (c) => ({ stick: { color: c, radius: 0.17, opacity: 0.88 } }),
        '#0EA5E9',
        'none',
        false
      );
    }
    for (const ensModel of ensembleModelsRef.current) {
      if (!ensModel) continue;
      ensModel.setStyle(
        { elem: HEAVY_ELEMS },
        { stick: { color: '#64748B', radius: 0.1, opacity: 0.36 } }
      );
    }

    // 4. 统计互作计数（用于左下交互式图例徽章）
    const counts: Record<InteractionCategory, number> = {
      metal_complex: 0,
      hydrogen_bond: 0,
      salt_bridge: 0,
      pi_stacking: 0,
      halogen_bond: 0,
      hydrophobic: 0,
    };
    for (const e of extracted.edges) {
      counts[e.category] = (counts[e.category] || 0) + 1;
    }
    setEdgeCounts(counts);

    // 5. 高亮结合残基侧链（使用 setStyle(..., true) 叠加，确保不破坏主链 Cartoon！）
    const sidechainCarbon = isDark ? '#93C5FD' : '#5B8DB8';
    const labeledResidues = new Set<string>();
    const ligCenter = sdfCentroid(ligandSdf) || (ligModel ? (() => {
      const a = ligModel.selectedAtoms?.({ elem: HEAVY_ELEMS }) || [];
      if (!a.length) return null;
      return {
        x: a.reduce((s: number, p: any) => s + p.x, 0) / a.length,
        y: a.reduce((s: number, p: any) => s + p.y, 0) / a.length,
        z: a.reduce((s: number, p: any) => s + p.z, 0) / a.length,
      };
    })() : null);

    if (recModel && residueScope !== 'none') {
      const targetList =
        residueScope === 'pocket_45' && ligModel
          ? pocketResiduesWithin(recModel, ligModel, 4.5).map((r) => ({
              chain: r.chain,
              resi: r.resi,
              resn: r.resn,
              residueId: `${r.chain}:${r.resn}${r.resi}`,
              label: `${r.resn.charAt(0)}${r.resn.slice(1).toLowerCase()}${r.resi}`,
              isMetal: false,
              categories: [] as InteractionCategory[],
              anchorCoord: null as any,
            }))
          : extracted.residues;

      const trimBackbone = viewScope === 'ligand_residues_only' && hidePeptideBackbone;
      const backboneSkip = new Set(['N', 'C', 'O', 'OXT']);

      for (const r of targetList) {
        const hasVisibleCat =
          residueScope === 'pocket_45' ||
          r.categories.length === 0 ||
          r.categories.some((c) => enabledCategories[c]);
        if (!hasVisibleCat) continue;

        const isGly = String(r.resn || '').toUpperCase() === 'GLY';
        const baseResSel: Record<string, any> =
          trimBackbone && !isGly
            ? {
                chain: r.chain,
                resi: r.resi,
                hetflag: false,
                predicate: (a: any) => !backboneSkip.has(String(a?.atom || '').trim().toUpperCase()),
              }
            : { chain: r.chain, resi: r.resi, hetflag: false };

        styleWithCpk(
          recModel,
          baseResSel,
          (c) => ({ stick: { color: c, radius: 0.148 } }),
          sidechainCarbon,
          'none',
          true
        );
        if (trimBackbone && !isGly) {
          recModel.setStyle(
            {
              chain: r.chain,
              resi: r.resi,
              hetflag: false,
              predicate: (a: any) => backboneSkip.has(String(a?.atom || '').trim().toUpperCase()),
            },
            {},
            false
          );
        }

        if (showResidueLabels && !labeledResidues.has(r.residueId)) {
          labeledResidues.add(r.residueId);
          // 优先取 CA 或 anchorCoord 沿外推方向微移 1.4 Å
          const rAtoms = recModel.selectedAtoms?.({ chain: r.chain, resi: r.resi, hetflag: false }) || [];
          const caAtom = rAtoms.find((a: any) => String(a.atom).trim() === 'CA') || rAtoms[0];
          const basePt: Point3D | null =
            r.anchorCoord || (caAtom ? { x: caAtom.x, y: caAtom.y, z: caAtom.z } : null);
          if (basePt) {
            let lx = basePt.x, ly = basePt.y, lz = basePt.z;
            if (ligCenter) {
              const dx = basePt.x - ligCenter.x;
              const dy = basePt.y - ligCenter.y;
              const dz = basePt.z - ligCenter.z;
              const norm = Math.hypot(dx, dy, dz) || 1;
              lx += (dx / norm) * 1.45;
              ly += (dy / norm) * 1.45;
              lz += (dz / norm) * 1.45;
            }
            viewer.addLabel?.(r.label, {
              position: { x: lx, y: ly, z: lz },
              font: 'Arial, Helvetica, sans-serif',
              fontSize: 11,
              fontColor: isDark ? '#F8FAFC' : '#0F172A',
              backgroundColor: isDark ? '#1E293B' : '#FFFFFF',
              backgroundOpacity: 0.88,
              borderColor: isDark ? '#475569' : '#CBD5E1',
              borderThickness: 1,
              inFront: true,
              showBackground: true,
              alignment: 'center',
            });
          }
        }
      }

      // 金属离子标签（只要金属类别开启且显示标签）
      if (showResidueLabels && enabledCategories.metal_complex) {
        for (const mr of extracted.metalResidues) {
          if (labeledResidues.has(mr.residueId)) continue;
          labeledResidues.add(mr.residueId);
          viewer.addLabel?.(mr.label, {
            position: {
              x: mr.anchorCoord.x,
              y: mr.anchorCoord.y + 1.15,
              z: mr.anchorCoord.z,
            },
            font: 'Arial, Helvetica, sans-serif',
            fontSize: 11,
            fontColor: '#FFFFFF',
            backgroundColor: '#0F766E',
            backgroundOpacity: 0.92,
            borderColor: '#115E59',
            borderThickness: 1,
            inFront: true,
            showBackground: true,
            alignment: 'center',
          });
        }
      }
    }

    // 6. 绘制 PLIP 原子级彩色互作虚线（按分类精控粗细/步长）
    for (const edge of extracted.edges) {
      if (!enabledCategories[edge.category]) continue;
      const spec = INTERACTION_STYLES[edge.category];
      try {
        viewer.addCylinder({
          start: edge.start,
          end: edge.end,
          radius: spec.radius,
          color: spec.color,
          dashed: true,
          dashLength: spec.dashLength,
          gapLength: spec.gapLength,
          opacity: spec.opacity,
          fromCap: 1,
          toCap: 1,
        });
        // π-π 堆积在两端芳香环心各加一个小环心锚球（PyMOL pseudoatom 风格）
        if (edge.category === 'pi_stacking') {
          viewer.addSphere?.({ center: edge.start, radius: 0.16, color: spec.color, opacity: 0.85 });
          viewer.addSphere?.({ center: edge.end, radius: 0.16, color: spec.color, opacity: 0.85 });
        }
        if (showDistanceLabels && Number.isFinite(edge.distance)) {
          viewer.addLabel?.(`${edge.distance.toFixed(2)} Å`, {
            position: {
              x: (edge.start.x + edge.end.x) / 2,
              y: (edge.start.y + edge.end.y) / 2,
              z: (edge.start.z + edge.end.z) / 2,
            },
            font: 'Arial, Helvetica, sans-serif',
            fontSize: 10,
            fontColor: '#FFFFFF',
            backgroundColor: spec.color,
            backgroundOpacity: 0.9,
            inFront: true,
            showBackground: true,
            alignment: 'center',
          });
        }
      } catch { /* ignore */ }
    }

    // 7. 局域或全局分子表面（pocket_ses 仅算配体 8 Å 内口袋残基凹槽，丝滑美观且秒出）
    if (recModel && surfaceOpt !== 'none' && $3Dmol?.SurfaceType) {
      try {
        const stype = $3Dmol.SurfaceType.SES || $3Dmol.SurfaceType.MS || $3Dmol.SurfaceType.VDW;
        if (surfaceOpt === 'pocket_ses' && ligModel) {
          const pocketRes = pocketResiduesWithin(recModel, ligModel, 8.0);
          const resiNums = Array.from(new Set(pocketRes.map((r) => r.resi)));
          const sel = resiNums.length > 0 ? { resi: resiNums, hetflag: false } : { hetflag: false };
          viewer.addSurface(
            stype,
            { opacity: 0.34, color: isDark ? '#475569' : '#E2E8F0' },
            sel,
            sel
          );
        } else if (surfaceOpt === 'global_ses') {
          viewer.addSurface(
            stype,
            { opacity: 0.25, color: isDark ? '#475569' : '#E2E8F0' },
            { hetflag: false },
            { hetflag: false }
          );
        } else if (surfaceOpt === 'hydrophobic') {
          const scopeRes = ligModel ? pocketResiduesWithin(recModel, ligModel, 8.5) : [];
          const resiNums = scopeRes.length > 0 ? Array.from(new Set(scopeRes.map((r) => r.resi))) : undefined;
          const hydroSel = resiNums
            ? { resi: resiNums, resn: HYDROPHOBIC_SET, hetflag: false }
            : { resn: HYDROPHOBIC_SET, hetflag: false };
          const philSel = resiNums
            ? { resi: resiNums, resn: HYDROPHILIC_SET, hetflag: false }
            : { resn: HYDROPHILIC_SET, hetflag: false };
          const boundSel = resiNums ? { resi: resiNums, hetflag: false } : { hetflag: false };
          viewer.addSurface(stype, { opacity: 0.44, color: '#E8CA94' }, hydroSel, boundSel);
          viewer.addSurface(stype, { opacity: 0.36, color: '#B6CDE2' }, philSel, boundSel);
        }
      } catch (err) {
        console.warn('[MoleculeViewer] 表面生成降级:', err);
      }
    }

    // 8. 可选声明位点盒（配置或结果核对阶段手动开启）
    if (shouldShowGridBox && (pocket || (center && size))) {
      const boxCenter = center || (pocket ? { x: pocket.center_x, y: pocket.center_y, z: pocket.center_z } : { x: 0, y: 0, z: 0 });
      const boxDim = size
        ? { w: size.x, h: size.y, d: size.z }
        : pocket
          ? { w: pocket.size_x, h: pocket.size_y, d: pocket.size_z }
          : { w: 22, h: 22, d: 22 };
      try {
        viewer.addBox({ center: boxCenter, dimensions: boxDim, color: '#4A77A8', opacity: 0.14, wireframe: false });
        viewer.addBox({ center: boxCenter, dimensions: boxDim, color: '#2F4B6E', wireframe: true, linewidth: 2 });
        viewer.addSphere({ center: boxCenter, radius: 0.7, color: '#C88A32', opacity: 0.9 });
      } catch { /* ignore */ }
    }

    // 9. 重绘当前保留中的焦点或测量几何标记（如残基焦点球 / 原子对柱）
    if (focusedResidueRef.current && focusedResidueRef.current !== '__ATOM_PAIR__' && recModel) {
      const tok = parseResidueToken(focusedResidueRef.current);
      if (tok?.resi != null) {
        const sel = tok.chain ? { chain: tok.chain, resi: tok.resi } : { resi: tok.resi };
        const atoms = recModel.selectedAtoms?.(sel) || [];
        if (atoms.length > 0) {
          const pt = {
            x: atoms.reduce((s: number, a: any) => s + a.x, 0) / atoms.length,
            y: atoms.reduce((s: number, a: any) => s + a.y, 0) / atoms.length,
            z: atoms.reduce((s: number, a: any) => s + a.z, 0) / atoms.length,
          };
          const sh = viewer.addSphere({ center: pt, radius: 1.8, color: '#F59E0B', opacity: 0.3 });
          if (sh) focusShapesRef.current.push(sh);
        }
      }
    }

    try {
      viewer.render();
    } catch { /* disposed */ }
  }, [
    bgOpt,
    orthographic,
    depthCue,
    outlineEnabled,
    slabEnabled,
    slabHalfWidth,
    preset,
    viewScope,
    proteinScheme,
    hidePeptideBackbone,
    proteinOpacity,
    ligandPalette,
    ligandRep,
    hydrogenDisplay,
    residueScope,
    enabledCategories,
    showResidueLabels,
    showDistanceLabels,
    surfaceOpt,
    shouldShowGridBox,
    pocket,
    center,
    size,
    pose,
    agroTrustGate,
    interactionsOverride,
    ligandSdf,
  ]);

  // ── 容器尺寸就绪探针（确保 WebGL canvas 从非 0 尺寸初始化） ────────────
  useEffect(() => {
    if (!isClient || !containerRef.current) return;
    const probe = containerRef.current;
    if (probe.clientWidth > 0 && probe.clientHeight > 0) {
      setLayoutReady(true);
      return;
    }
    const timer = window.setInterval(() => {
      if (probe.clientWidth > 0 && probe.clientHeight > 0) {
        setLayoutReady(true);
        window.clearInterval(timer);
      }
    }, 60);
    const stop = window.setTimeout(() => window.clearInterval(timer), 15000);
    return () => {
      window.clearInterval(timer);
      window.clearTimeout(stop);
    };
  }, [isClient]);

  // ── 管线 A：数据加载（仅在结构内容发生变化时重建模型 + 同步全清着色） ──
  useEffect(() => {
    if (!isClient || !layoutReady || !containerRef.current) return;
    let cancelled = false;

    const mountAndLoad = async () => {
      try {
        let $3Dmol = threeDmolRef.current || window.$3Dmol;
        if (!$3Dmol) {
          const mod: any = await import('3dmol');
          $3Dmol = mod?.createViewer ? mod : mod?.default?.createViewer ? mod.default : window.$3Dmol;
          if (!$3Dmol?.createViewer) {
            throw new Error(isEn ? '3Dmol module did not export createViewer' : '本地 3Dmol 模块未导出 createViewer');
          }
          threeDmolRef.current = $3Dmol;
          window.$3Dmol = $3Dmol;
        }
        if (cancelled || !containerRef.current) return;

        // WebGL 预检
        try {
          const testCanvas = document.createElement('canvas');
          const gl = testCanvas.getContext('webgl') || testCanvas.getContext('experimental-webgl');
          if (!gl) throw new Error(isEn ? 'WebGL hardware rendering is unavailable in this browser' : '浏览器未启用 WebGL 硬件渲染');
        } catch (glErr: any) {
          setViewerError(glErr?.message || (isEn ? 'WebGL is not supported in this environment' : '当前环境不支持 WebGL'));
          return;
        }

        const container = containerRef.current;
        if (!viewerRef.current) {
          viewerRef.current = $3Dmol.createViewer(container, {
            defaultcolors: $3Dmol.rasmolElementColors,
            backgroundColor: '#FFFFFF',
            antialias: true,
            preserveDrawingBuffer: true,
            cartoonQuality: 14,
          });
          const canvas = container.querySelector('canvas');
          if (canvas) {
            canvas.style.position = 'relative';
            canvas.style.zIndex = '0';
            canvas.style.width = '100%';
            canvas.style.height = '100%';
          }
        }

        const viewer = viewerRef.current;
        viewer.clear();
        receptorModelRef.current = null;
        ligandModelRef.current = null;
        comparisonModelRef.current = null;
        ensembleModelsRef.current = [];
        didFitRef.current = false;

        // 1. 加载受体
        if (receptorPdb && receptorPdb.trim()) {
          const recModel = viewer.addModel(receptorPdb, 'pdb', { keepH: true });
          if (recModel) {
            recModel.setStyle({}, {}); // 立即清空防止未着色帧闪出蜘蛛网
            receptorModelRef.current = recModel;
          }
        }

        // 2. 加载主配体（SDF 优先 -> pose.sdf_content -> PDBQT 转换）
        const activeSdf = (ligandSdf && ligandSdf.trim()) ? ligandSdf : (pose?.sdf_content && pose.sdf_content.trim() ? pose.sdf_content : null);
        if (activeSdf) {
          const ligModel = viewer.addModel(activeSdf, 'sdf', { keepH: true });
          if (ligModel) {
            ligModel.setStyle({}, {});
            ligandModelRef.current = ligModel;
          }
        } else {
          const activePdbqt = (ligandPdbqt && ligandPdbqt.trim()) ? ligandPdbqt : (pose?.pdbqt_content || '');
          if (activePdbqt.trim()) {
            const ligPdb = convertPdbqtToPdb(activePdbqt);
            if (ligPdb.trim()) {
              const ligModel = viewer.addModel(ligPdb, 'pdb', {
                keepH: true,
                noSecondaryStructure: true,
                assignbonds: true,
                assignhetatm: true,
              });
              if (ligModel) {
                ligModel.setStyle({}, {});
                ligandModelRef.current = ligModel;
              }
            }
          }
        }

        // 3. 加载显式比较候选 B
        if (comparisonSdf && comparisonSdf.trim()) {
          const cmpModel = viewer.addModel(comparisonSdf, 'sdf', { keepH: true });
          if (cmpModel) {
            cmpModel.setStyle({}, {});
            comparisonModelRef.current = cmpModel;
          }
        }

        // 4. 加载全构象叠影（ensembleSdfs 或 ghostPdbqt）
        const ensList: any[] = [];
        if (Array.isArray(ensembleSdfs) && ensembleSdfs.length > 0) {
          for (const esdf of ensembleSdfs.slice(0, 8)) {
            if (!esdf || !esdf.trim()) continue;
            const em = viewer.addModel(esdf, 'sdf');
            if (em) {
              em.setStyle({}, {});
              ensList.push(em);
            }
          }
        } else if (ghostPdbqt && ghostPdbqt.trim()) {
          const gp = convertPdbqtToPdb(ghostPdbqt);
          if (gp.trim()) {
            const gm = viewer.addModel(gp, 'pdb');
            if (gm) {
              gm.setStyle({}, {});
              ensList.push(gm);
            }
          }
        }
        ensembleModelsRef.current = ensList;

        // 同步执行样式分级与聚焦，不依赖任何猜测延时
        applySceneStyles();
        if (!focusedResidueRef.current) {
          fitPocketOrAll(viewer, Boolean(pose || ligandModelRef.current), activeSdf, ligandModelRef.current, extractedRef.current);
          didFitRef.current = true;
        }
        setIsViewerReady(true);
      } catch (err: any) {
        if (!cancelled) {
          console.error('[MoleculeViewer] Load error:', err);
          setViewerError(pick('3D 视图加载失败：', '3D viewer load failed: ') + (err?.message || pick('未知错误', 'Unknown error')));
        }
      }
    };

    void mountAndLoad();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [receptorPdb, ligandSdf, ligandPdbqt, pose, comparisonSdf, ghostPdbqt, ensembleSdfs, isClient, layoutReady]);

  // ── 管线 B：样式与互作实时切换（绝不重置用户旋转/缩放视角） ─────────────
  useEffect(() => {
    if (!isViewerReady || !viewerRef.current) return;
    applySceneStyles();
  }, [isViewerReady, applySceneStyles]);

  // ── ResizeObserver 视口同步（严禁手动改写 canvas width/height 属性以免撕裂 gl.viewport 导致右上角偏移） ──
  const lastSizeRef = useRef<{ w: number; h: number }>({ w: 0, h: 0 });
  useEffect(() => {
    if (!isViewerReady || !containerRef.current) return;
    const container = containerRef.current;
    const sync = () => {
      const viewer = viewerRef.current;
      if (!viewer || !container) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w <= 0 || h <= 0) return;
      const prev = lastSizeRef.current;
      const sizeJump = Math.abs(w - prev.w) > 24 || Math.abs(h - prev.h) > 24;
      lastSizeRef.current = { w, h };
      try {
        if (typeof viewer.setWidth === 'function' && typeof viewer.setHeight === 'function') {
          viewer.setWidth(w);
          viewer.setHeight(h);
        } else {
          viewer.resize(w, h);
        }
        const canvas = container.querySelector('canvas');
        if (canvas) {
          canvas.style.width = '100%';
          canvas.style.height = '100%';
        }
        if (sizeJump && !focusedResidueRef.current) {
          fitPocketOrAll(viewer, Boolean(pose || ligandModelRef.current), ligandSdf, ligandModelRef.current, extractedRef.current);
        } else {
          viewer.render();
        }
      } catch { /* disposed */ }
    };
    sync();
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(sync) : null;
    ro?.observe(container);
    window.addEventListener('resize', sync);
    return () => {
      ro?.disconnect();
      window.removeEventListener('resize', sync);
    };
  }, [isViewerReady, ligandSdf, pose]);

  // ── 原子悬停探针 + 点击测距/测角 ────────────────────────────────────────
  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || !isViewerReady) return;

    try {
      viewer.setHoverable?.(
        {},
        true,
        (atom: any) => {
          if (!atom) return;
          const resn = String(atom.resn || '').toUpperCase();
          const res = resn ? `${resn}${atom.resi ?? ''}` : 'Ligand';
          const ch = atom.chain ? `${atom.chain}:` : '';
          setHoverInfo(`${ch}${res} · ${atom.atom || atom.elem || '?'} (${atom.elem || '?'})`);
        },
        () => setHoverInfo(null)
      );
    } catch { /* ignore */ }

    if (typeof viewer.setClickable !== 'function') return;
    if (!measureMode) {
      try { viewer.setClickable({}, false); } catch { /* disposed */ }
      return;
    }

    viewer.setClickable({}, true, (atom: any) => {
      if (!atom) return;
      const coord = { x: Number(atom.x), y: Number(atom.y), z: Number(atom.z) };
      if (![coord.x, coord.y, coord.z].every(Number.isFinite)) return;
      const label = `${atom.chain ? atom.chain + ':' : ''}${atom.resn ?? 'LIG'}${atom.resi ?? ''}.${atom.atom || atom.elem || atom.serial}`;

      setMeasureAtoms((prev) => {
        const next = prev.length >= 3 ? [{ label, coord }] : [...prev, { label, coord }];
        clearShapeList(viewer, measureShapesRef);
        for (const pt of next) {
          const sp = viewer.addSphere?.({ center: pt.coord, radius: 0.34, color: '#0284C7', opacity: 0.92 });
          if (sp) measureShapesRef.current.push(sp);
        }
        if (next.length === 2) {
          const [p, q] = next;
          const d = dist3D(p.coord, q.coord);
          setMeasureResult({ a: p.label, b: q.label, distance: d });
          setMeasureAngle(null);
          const cy = viewer.addCylinder?.({
            start: p.coord, end: q.coord, radius: 0.09, color: '#0284C7', dashed: true, dashLength: 0.2, gapLength: 0.14, fromCap: 1, toCap: 1,
          });
          if (cy) measureShapesRef.current.push(cy);
        } else if (next.length === 3) {
          const [p, q, r] = next;
          const v1 = { x: p.coord.x - q.coord.x, y: p.coord.y - q.coord.y, z: p.coord.z - q.coord.z };
          const v2 = { x: r.coord.x - q.coord.x, y: r.coord.y - q.coord.y, z: r.coord.z - q.coord.z };
          const n1 = Math.hypot(v1.x, v1.y, v1.z);
          const n2 = Math.hypot(v2.x, v2.y, v2.z);
          if (n1 > 1e-6 && n2 > 1e-6) {
            const cosv = Math.min(1, Math.max(-1, (v1.x * v2.x + v1.y * v2.y + v1.z * v2.z) / (n1 * n2)));
            setMeasureAngle({ a: p.label, b: q.label, c: r.label, angle: (Math.acos(cosv) * 180) / Math.PI });
          }
          const c1 = viewer.addCylinder?.({ start: p.coord, end: q.coord, radius: 0.08, color: '#0284C7', dashed: true, fromCap: 1, toCap: 1 });
          const c2 = viewer.addCylinder?.({ start: q.coord, end: r.coord, radius: 0.08, color: '#7C3AED', dashed: true, fromCap: 1, toCap: 1 });
          if (c1) measureShapesRef.current.push(c1);
          if (c2) measureShapesRef.current.push(c2);
        } else {
          setMeasureResult(null);
          setMeasureAngle(null);
        }
        try { viewer.render(); } catch { /* ignore */ }
        return next;
      });
    });

    return () => {
      try { viewer.setClickable({}, false); } catch { /* disposed */ }
    };
  }, [measureMode, isViewerReady]);

  // ── 跨 Tab 残基聚焦 & 原子对聚焦事件总线 ───────────────────────────────
  const applyResidueFocus = useCallback((residueId: string) => {
    const viewer = viewerRef.current;
    const rid = String(residueId ?? '').trim();
    if (!rid) return;
    focusedResidueRef.current = rid;
    setFocusedResidue(rid);
    setFocusedAtomPair(null);
    if (residueScope === 'none') setResidueScope('plip');
    setShowResidueLabels(true);
    if (!viewer) return;
    const tok = parseResidueToken(rid);
    if (!tok || tok.resi == null) return;
    const sel: Record<string, any> = tok.chain ? { chain: tok.chain, resi: tok.resi } : { resi: tok.resi };
    clearShapeList(viewer, focusShapesRef);
    const recModel = receptorModelRef.current;
    const atoms = recModel?.selectedAtoms?.(sel) || [];
    if (atoms.length > 0) {
      const centerPt = {
        x: atoms.reduce((s: number, a: any) => s + a.x, 0) / atoms.length,
        y: atoms.reduce((s: number, a: any) => s + a.y, 0) / atoms.length,
        z: atoms.reduce((s: number, a: any) => s + a.z, 0) / atoms.length,
      };
      const sp = viewer.addSphere?.({ center: centerPt, radius: 1.85, color: '#F59E0B', opacity: 0.34 });
      if (sp) focusShapesRef.current.push(sp);
    }
    try {
      viewer.zoomTo(sel, 350);
      window.setTimeout(() => {
        try { viewer.zoom(0.84); viewer.render(); } catch { /* disposed */ }
      }, 370);
    } catch { /* disposed */ }
  }, [residueScope]);

  const applyAtomPairFocus = useCallback((detail: { residueId?: string; protCoords?: number[]; ligCoords?: number[]; label?: string }) => {
    const viewer = viewerRef.current;
    const pc = Array.isArray(detail?.protCoords) && detail.protCoords.length === 3 ? detail.protCoords.map(Number) : null;
    const lc = Array.isArray(detail?.ligCoords) && detail.ligCoords.length === 3 ? detail.ligCoords.map(Number) : null;
    if (!pc || !lc || pc.some((n) => !Number.isFinite(n)) || lc.some((n) => !Number.isFinite(n))) {
      if (detail?.residueId) applyResidueFocus(detail.residueId);
      return;
    }
    const rid = String(detail?.residueId ?? '').trim();
    focusedResidueRef.current = rid || '__ATOM_PAIR__';
    setFocusedResidue(null);
    setFocusedAtomPair({ label: String(detail?.label || rid || pick('蛋白-配体原子对', 'Protein-Ligand Atom Pair')).trim(), residueId: rid || undefined });
    if (!viewer) return;

    clearShapeList(viewer, focusShapesRef);
    const pPt = { x: pc[0], y: pc[1], z: pc[2] };
    const lPt = { x: lc[0], y: lc[1], z: lc[2] };
    const cy = viewer.addCylinder?.({ start: pPt, end: lPt, radius: 0.14, color: '#06B6D4', fromCap: 1, toCap: 1 });
    const sp1 = viewer.addSphere?.({ center: pPt, radius: 0.44, color: '#0EA5E9', opacity: 0.9 });
    const sp2 = viewer.addSphere?.({ center: lPt, radius: 0.44, color: '#10B981', opacity: 0.9 });
    focusShapesRef.current = [cy, sp1, sp2].filter(Boolean);

    const tok = parseResidueToken(rid);
    if (tok?.resi != null) {
      const sel = tok.chain ? { chain: tok.chain, resi: tok.resi } : { resi: tok.resi };
      try {
        viewer.zoomTo(sel, 340);
        window.setTimeout(() => { try { viewer.zoom(0.9); viewer.render(); } catch { /* ignore */ } }, 360);
      } catch { /* ignore */ }
    } else {
      viewer.center?.({ x: (pc[0] + lc[0]) / 2, y: (pc[1] + lc[1]) / 2, z: (pc[2] + lc[2]) / 2 }, 320);
    }
    try { viewer.render(); } catch { /* ignore */ }
  }, [applyResidueFocus]);

  useEffect(() => {
    const onFit = () => {
      const viewer = viewerRef.current;
      if (!viewer || focusedResidueRef.current) return;
      fitPocketOrAll(viewer, Boolean(pose || ligandModelRef.current), ligandSdf, ligandModelRef.current, extractedRef.current);
    };
    const onFocusRes = (e: Event) => {
      const rid = (e as CustomEvent)?.detail?.residueId;
      if (typeof rid === 'string' && rid.trim()) applyResidueFocus(rid);
    };
    const onFocusPair = (e: Event) => {
      const detail = (e as CustomEvent)?.detail;
      if (detail && (detail.protCoords || detail.residueId)) applyAtomPairFocus(detail);
    };
    window.addEventListener('agrodock:fit-view', onFit);
    window.addEventListener('agrodock:focus-residue', onFocusRes);
    window.addEventListener('agrodock:focus-atom-pair', onFocusPair);
    return () => {
      window.removeEventListener('agrodock:fit-view', onFit);
      window.removeEventListener('agrodock:focus-residue', onFocusRes);
      window.removeEventListener('agrodock:focus-atom-pair', onFocusPair);
    };
  }, [applyAtomPairFocus, applyResidueFocus, ligandSdf, pose]);

  useEffect(() => {
    if (!isViewerReady) return;
    const pending =
      (typeof window !== 'undefined' ? (window as any).__agrodockFocusResidue : null) || focusedResidueRef.current;
    if (typeof pending === 'string' && pending.trim() && pending !== '__ATOM_PAIR__') {
      if (typeof window !== 'undefined') (window as any).__agrodockFocusResidue = null;
      const t = window.setTimeout(() => applyResidueFocus(pending), 160);
      return () => window.clearTimeout(t);
    }
  }, [isViewerReady, applyResidueFocus]);

  // 组件卸载清理
  useEffect(() => {
    return () => {
      try { viewerRef.current?.clear?.(); } catch { /* ignore */ }
      viewerRef.current = null;
    };
  }, []);

  // ── 300 DPI 高清科研出图与服务端归档 ───────────────────────────────────
  const captureHighResPng = useCallback(async (opts: {
    downloadLocal: boolean;
    uploadArchive: boolean;
    transparentBg: boolean;
    pureFigure: boolean;
  }) => {
    const viewer = viewerRef.current;
    const container = containerRef.current;
    if (!viewer || !container) return;

    setIsExportingPng(true);
    try {
      const cssW = container.clientWidth || width;
      const cssH = container.clientHeight || height;
      const aspect = cssH > 0 && cssW > 0 ? cssH / cssW : 0.625;
      const targetW = exportRes;
      const targetH = Math.max(900, Math.round(targetW * aspect));
      const curBgHex = bgOpt === 'dark' ? '#0F172A' : bgOpt === 'soft_gray' ? '#F8FAFC' : '#FFFFFF';

      if (opts.transparentBg) {
        viewer.setBackgroundColor?.('#FFFFFF', 0.0);
      }
      viewer.setWidth?.(targetW);
      viewer.setHeight?.(targetH);
      viewer.render();

      const canvas = container.querySelector('canvas') as HTMLCanvasElement | null;
      if (!canvas || !canvas.width) throw new Error('未找到可导出的渲染画布');
      let dataUrl = canvas.toDataURL('image/png');

      // 恢复原始视口与背景色（切勿手动覆写 canvas attribute，交由 3Dmol 自动维护）
      viewer.setBackgroundColor?.(curBgHex, 1.0);
      viewer.setWidth?.(cssW);
      viewer.setHeight?.(cssH);
      canvas.style.width = '100%';
      canvas.style.height = '100%';
      viewer.render();

      // 非纯净模式或开启内嵌英文出版图例时，叠加矢量 Arial 角标与交互图例
      const liveCounts: Partial<Record<InteractionCategory, number>> = {};
      for (const e of extractedRef.current.edges) {
        liveCounts[e.category] = (liveCounts[e.category] || 0) + 1;
      }
      const activeCats = INTERACTION_CATEGORIES.filter((c) => enabledCategories[c] && (liveCounts[c] || 0) > 0);
      if (!opts.pureFigure || (embedLegendPng && activeCats.length > 0)) {
        dataUrl = await new Promise<string>((resolve) => {
          const img = new Image();
          img.onload = () => {
            try {
              const outCanvas = document.createElement('canvas');
              outCanvas.width = img.width;
              outCanvas.height = img.height;
              const ctx = outCanvas.getContext('2d');
              if (!ctx) { resolve(dataUrl); return; }
              ctx.drawImage(img, 0, 0);

              const fontSize = Math.max(22, Math.round(outCanvas.width / 86));
              const margin = Math.round(fontSize * 1.1);

              // 左下角：SCI 出版级英文 Arial 虚线图例
              if (embedLegendPng && activeCats.length > 0) {
                const rowH = Math.round(fontSize * 1.48);
                const padX = Math.round(fontSize * 0.8);
                const padY = Math.round(fontSize * 0.6);
                const dashW = Math.round(fontSize * 1.6);
                ctx.font = `normal ${fontSize}px Arial, Helvetica, sans-serif`;
                ctx.textBaseline = 'middle';
                const maxLabelW = Math.max(...activeCats.map((c) => ctx.measureText(INTERACTION_EN_LABELS[c]).width));
                const lx = margin;
                const lBoxW = dashW + fontSize * 0.6 + maxLabelW + padX * 2;
                const lBoxH = activeCats.length * rowH + padY * 2;
                const ly = outCanvas.height - margin - lBoxH;
                ctx.fillStyle = bgOpt === 'dark' ? 'rgba(15, 23, 42, 0.85)' : 'rgba(255, 255, 255, 0.90)';
                ctx.fillRect(lx, ly, lBoxW, lBoxH);
                ctx.strokeStyle = bgOpt === 'dark' ? 'rgba(148, 163, 184, 0.35)' : 'rgba(15, 23, 42, 0.16)';
                ctx.lineWidth = Math.max(1.5, Math.round(fontSize / 14));
                ctx.strokeRect(lx, ly, lBoxW, lBoxH);
                activeCats.forEach((cat, idx) => {
                  const spec = INTERACTION_STYLES[cat];
                  const cy = ly + padY + idx * rowH + rowH / 2;
                  ctx.save();
                  ctx.strokeStyle = spec.color;
                  ctx.lineWidth = Math.max(3, Math.round(fontSize / 5.5));
                  ctx.setLineDash([Math.round(fontSize * 0.42), Math.round(fontSize * 0.25)]);
                  ctx.beginPath();
                  ctx.moveTo(lx + padX, cy);
                  ctx.lineTo(lx + padX + dashW, cy);
                  ctx.stroke();
                  ctx.restore();
                  ctx.fillStyle = bgOpt === 'dark' ? '#F8FAFC' : '#0F172A';
                  ctx.fillText(INTERACTION_EN_LABELS[cat], lx + padX + dashW + fontSize * 0.55, cy);
                });
              }

              // 右下角：精炼全英文参数角标（确保 SCI 论文图片零中文字符）
              if (!opts.pureFigure) {
                const lines: string[] = [];
                const hasNonAscii = (s?: string | null) => Boolean(s && /[^\x20-\x7E]/.test(s));
                if (ligandName && !hasNonAscii(ligandName)) {
                  lines.push(ligandName);
                } else {
                  const fallbackId = candidateId ? candidateId.slice(0, 8) : taskId ? taskId.slice(0, 8) : '1';
                  lines.push(`Candidate ${fallbackId}`);
                }
                if (pose?.mode != null) lines.push(`Pose #${pose.mode}${typeof affinity === 'number' ? ` · ${affinity.toFixed(2)} kcal/mol` : ''}`);
                if (taskId) lines.push(`AgroDock · ${taskId.slice(0, 8)} · ${outCanvas.width}×${outCanvas.height}px`);
                if (lines.length > 0) {
                  const lineH = Math.round(fontSize * 1.42);
                  const padX = Math.round(fontSize * 0.75);
                  const padY = Math.round(fontSize * 0.55);
                  ctx.font = `bold ${fontSize}px Arial, Helvetica, sans-serif`;
                  ctx.textBaseline = 'top';
                  const maxW = Math.max(...lines.map((l) => ctx.measureText(l).width));
                  const boxW = maxW + padX * 2;
                  const boxH = lines.length * lineH + padY * 2;
                  const bx = outCanvas.width - margin - boxW;
                  const by = outCanvas.height - margin - boxH;
                  ctx.fillStyle = 'rgba(255, 255, 255, 0.90)';
                  ctx.fillRect(bx, by, boxW, boxH);
                  ctx.strokeStyle = 'rgba(15, 23, 42, 0.16)';
                  ctx.lineWidth = Math.max(1.5, Math.round(fontSize / 14));
                  ctx.strokeRect(bx, by, boxW, boxH);
                  ctx.fillStyle = '#0F172A';
                  lines.forEach((ln, idx) => ctx.fillText(ln, bx + padX, by + padY + idx * lineH));
                }
              }
              resolve(outCanvas.toDataURL('image/png'));
            } catch {
              resolve(dataUrl);
            }
          };
          img.onerror = () => resolve(dataUrl);
          img.src = dataUrl;
        });
      }

      if (opts.downloadLocal) {
        const a = document.createElement('a');
        a.href = dataUrl;
        a.download = `agrodock_3d_${candidateId ? candidateId.slice(0, 12) : pose?.mode ? `pose${pose.mode}` : 'structure'}_${targetW}px.png`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        flashNotice(isEn ? `✓ Exported high-res PNG (${targetW}×${targetH} px)` : `✓ 已导出高清 PNG (${targetW}×${targetH} px)`);
      }

      if (opts.uploadArchive && taskId) {
        const parts = dataUrl.split(',');
        const bin = atob(parts[1]);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        const blob = new Blob([bytes], { type: 'image/png' });
        const form = new FormData();
        form.append('image', blob, 'captured_structure.png');
        if (candidateId) form.append('candidate_id', candidateId);
        const apiBase = process.env.NEXT_PUBLIC_API_URL || '/api';
        const res = await fetch(`${apiBase}/capture/structure/${encodeURIComponent(taskId)}`, {
          method: 'POST',
          body: form,
        });
        if (res.ok) {
          flashNotice(
            isEn
              ? `✓ High-res 3D figure archived (${targetW}×${targetH} px)`
              : `✓ 高清 3D 渲染图已保存并归档至科研报告 (${targetW}×${targetH} px)`,
          );
        }
      }
    } catch (e: any) {
      flashNotice(`${pick('出图失败：', 'Export failed: ')}${e?.message || pick('请重试', 'Please retry')}`);
    } finally {
      setIsExportingPng(false);
    }
  }, [affinity, bgOpt, candidateId, embedLegendPng, enabledCategories, exportRes, flashNotice, height, isEn, ligandName, pick, pose, taskId, width]);

  const handleExportPdf = useCallback(async () => {
    const viewer = viewerRef.current;
    const container = containerRef.current;
    if (!viewer || !container) return;
    try {
      const { default: jsPDF } = await import('jspdf');
      const cssW = container.clientWidth || width;
      const cssH = container.clientHeight || height;
      const aspect = cssH > 0 && cssW > 0 ? cssH / cssW : 0.625;
      const tw = 1800;
      const th = Math.max(700, Math.round(tw * aspect));
      viewer.setWidth?.(tw);
      viewer.setHeight?.(th);
      viewer.render();
      const canvas = container.querySelector('canvas') as HTMLCanvasElement | null;
      if (!canvas) throw new Error(isEn ? 'Render canvas not found' : '未找到渲染画布');
      const imgData = canvas.toDataURL('image/png', 1.0);
      viewer.setWidth?.(cssW);
      viewer.setHeight?.(cssH);
      viewer.render();

      const pdf = new jsPDF({ orientation: tw > th ? 'landscape' : 'portrait', unit: 'px', format: [tw, th] });
      pdf.addImage(imgData, 'PNG', 0, 0, tw, th, undefined, 'FAST');
      pdf.save(`agrodock_3d_${candidateId || 'pose'}.pdf`);
      onExportPdf?.();
    } catch (err: any) {
      flashNotice(`${pick('PDF 导出失败：', 'PDF export failed: ')}${err?.message || pick('未知错误', 'Unknown error')}`);
    }
  }, [candidateId, flashNotice, height, isEn, onExportPdf, pick, width]);

  useImperativeHandle(ref, () => ({
    handleCapture: async () => {
      await captureHighResPng({
        downloadLocal: true,
        uploadArchive: Boolean(taskId),
        transparentBg: transparentPng,
        pureFigure: cleanPng,
      });
    },
    handleExportPdf: () => {
      void handleExportPdf();
    },
  }), [captureHighResPng, cleanPng, handleExportPdf, taskId, transparentPng]);

  const resetFocusToPocket = () => {
    focusedResidueRef.current = null;
    setFocusedResidue(null);
    setFocusedAtomPair(null);
    if (typeof window !== 'undefined') (window as any).__agrodockFocusResidue = null;
    if (!viewerRef.current) return;
    clearShapeList(viewerRef.current, focusShapesRef);
    fitPocketOrAll(viewerRef.current, Boolean(pose || ligandModelRef.current), ligandSdf, ligandModelRef.current, extractedRef.current);
  };

  if (!isClient) {
    return (
      <div style={{ height: `${height}px` }} className="w-full rounded-xl border border-slate-200 bg-slate-50 flex items-center justify-center text-sm text-slate-500">
        {pick('正在加载出版级 3D 结构渲染引擎…', 'Loading 3D molecular renderer...')}
      </div>
    );
  }

  if (viewerError) {
    return (
      <div style={{ height: `${height}px` }} className="w-full rounded-xl border border-amber-300 bg-amber-50 flex flex-col items-center justify-center p-6 text-center">
        <p className="text-sm font-bold text-amber-900 mb-1">{pick('WebGL 3D 渲染暂不可用', 'WebGL 3D Rendering Unavailable')}</p>
        <p className="text-xs text-amber-700 max-w-md">{viewerError}</p>
      </div>
    );
  }

  const totalEdges = Object.values(edgeCounts).reduce((a, b) => a + b, 0);

  return (
    <div className="w-full relative z-0 isolate rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden">
      {/* ── 顶部科研工具栏 ── */}
      <div className="px-3 py-2 bg-slate-50/90 border-b border-slate-200 space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1">
            <span className="text-[11px] font-bold text-slate-500 mr-1 hidden sm:inline">{pick('科研预设：', 'Presets:')}</span>
            {PRESET_LABELS.map((p) => (
              <button
                key={p.id}
                type="button"
                title={isEn ? p.descEn : p.desc}
                onClick={() => applyPreset(p.id)}
                className={`px-2.5 py-1 rounded-lg text-xs font-bold transition-all ${
                  preset === p.id
                    ? 'bg-emerald-600 text-white shadow-sm'
                    : 'bg-white text-slate-700 border border-slate-200 hover:border-emerald-300 hover:text-emerald-700'
                }`}
              >
                {isEn ? p.labelEn : p.label}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <label className="flex items-center gap-1 text-xs">
              <span className="text-[11px] font-bold text-slate-500">{pick('视图：', 'Scope:')}</span>
              <select
                aria-label={pick('视图范围', 'View Scope')}
                value={viewScope}
                onChange={(e) => setViewScope(e.target.value as ViewScope)}
                className="px-2 py-1 rounded-lg border border-slate-200 bg-white text-xs font-semibold text-slate-700 focus:outline-none focus:border-emerald-500"
              >
                {VIEW_SCOPE_LABELS.map((v) => (
                  <option key={v.id} value={v.id}>
                    {isEn ? v.labelEn : v.label}
                  </option>
                ))}
              </select>
            </label>

            <label
              className="flex items-center gap-1.5 text-xs"
              title={(() => {
                const s = PROTEIN_COLOR_SCHEMES.find((x) => x.id === proteinScheme);
                return s ? (isEn ? s.descEn : s.desc) : undefined;
              })()}
            >
              <span className="text-[11px] font-bold text-slate-500">{pick('配色：', 'Color:')}</span>
              <span
                className="w-2.5 h-2.5 rounded-full border border-slate-300 shrink-0"
                style={{
                  backgroundColor:
                    PROTEIN_COLOR_SCHEMES.find((s) => s.id === proteinScheme)?.swatch || '#93ACC6',
                }}
              />
              <select
                aria-label={pick('蛋白配色', 'Protein Coloring')}
                value={proteinScheme}
                disabled={viewScope === 'ligand_residues_only'}
                onChange={(e) => setProteinScheme(e.target.value as ProteinColorScheme)}
                className="px-2 py-1 rounded-lg border border-slate-200 bg-white text-xs font-semibold text-slate-700 focus:outline-none focus:border-emerald-500 disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {PROTEIN_COLOR_SCHEMES.map((s) => (
                  <option key={s.id} value={s.id} title={isEn ? s.descEn : s.desc}>
                    {isEn ? s.labelEn : s.label}
                  </option>
                ))}
              </select>
            </label>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 pt-1.5 border-t border-slate-200/70">
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              title={pick('聚焦结合口袋（配体与关键互作残基）', 'Center camera on binding pocket')}
              onClick={() =>
                viewerRef.current &&
                fitPocketOrAll(
                  viewerRef.current,
                  Boolean(pose || ligandModelRef.current),
                  ligandSdf,
                  ligandModelRef.current,
                  extractedRef.current
                )
              }
              className="px-2.5 py-1 rounded-lg text-xs font-semibold bg-white border border-slate-200 text-slate-700 hover:bg-slate-100 flex items-center gap-1"
            >
              <Crosshair className="w-3.5 h-3.5 text-emerald-600" />
              {pick('聚焦口袋', 'Pocket')}
            </button>
            <button
              type="button"
              title={pick('蛋白全局视角', 'Fit whole receptor')}
              onClick={() => {
                if (!viewerRef.current) return;
                viewerRef.current.zoomTo();
                viewerRef.current.zoom(0.9);
                viewerRef.current.render();
              }}
              className="px-2.5 py-1 rounded-lg text-xs font-semibold bg-white border border-slate-200 text-slate-700 hover:bg-slate-100 flex items-center gap-1"
            >
              <Maximize2 className="w-3.5 h-3.5 text-slate-500" />
              {pick('全貌', 'Reset')}
            </button>
            <button
              type="button"
              title={pick('切换正交投影（论文制图消除透视畸变）', 'Toggle orthographic projection')}
              onClick={() => setOrthographic((v) => !v)}
              className={`px-2.5 py-1 rounded-lg text-xs font-semibold border transition-colors ${
                orthographic ? 'bg-indigo-600 text-white border-indigo-600' : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-100'
              }`}
            >
              {pick('正交', 'Ortho')}
            </button>
            <button
              type="button"
              title={pick('开启/关闭深度景深雾化', 'Toggle depth-cue fog')}
              onClick={() => setDepthCue((v) => !v)}
              className={`px-2.5 py-1 rounded-lg text-xs font-semibold border transition-colors ${
                depthCue ? 'bg-sky-600 text-white border-sky-600' : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-100'
              }`}
            >
              {pick('景深', 'Fog')}
            </button>
            <button
              type="button"
              title={pick('显示/隐藏残基编号微标签', 'Toggle residue labels')}
              onClick={() => setShowResidueLabels((v) => !v)}
              className={`px-2.5 py-1 rounded-lg text-xs font-semibold border flex items-center gap-1 transition-colors ${
                showResidueLabels ? 'bg-teal-600 text-white border-teal-600' : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-100'
              }`}
            >
              <Tag className="w-3.5 h-3.5" />
              {pick('标签', 'Labels')}
            </button>
            <button
              type="button"
              title={pick('显示互作距离（Å）', 'Show interaction distances (Å)')}
              onClick={() => setShowDistanceLabels((v) => !v)}
              className={`px-2.5 py-1 rounded-lg text-xs font-semibold border transition-colors ${
                showDistanceLabels ? 'bg-violet-600 text-white border-violet-600' : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-100'
              }`}
            >
              {pick('键长', 'Dist.')}
            </button>
            <button
              type="button"
              title={pick('点选两个原子测距离，第三个原子测夹角', 'Pick 2 atoms for distance or 3 for angle')}
              onClick={() => {
                setMeasureMode((v) => !v);
                setMeasureAtoms([]);
                setMeasureResult(null);
                setMeasureAngle(null);
              }}
              className={`px-2.5 py-1 rounded-lg text-xs font-semibold border flex items-center gap-1 transition-colors ${
                measureMode ? 'bg-amber-600 text-white border-amber-600' : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-100'
              }`}
            >
              <Ruler className="w-3.5 h-3.5" />
              {pick('测距', 'Measure')}
            </button>
            <button
              type="button"
              title={pick('展开高级材质、Z-Slab切面、配体样式与背景微调', 'Advanced surface, Z-slab, ligand & background controls')}
              onClick={() => setAdvancedOpen((v) => !v)}
              className={`px-2.5 py-1 rounded-lg text-xs font-semibold border flex items-center gap-1 transition-colors ${
                advancedOpen ? 'bg-slate-800 text-white border-slate-800' : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-100'
              }`}
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              {pick('微调', 'Style')}
            </button>
          </div>

          <div className="flex items-center gap-1.5 relative z-20">
            <div className="inline-flex rounded-lg shadow-sm">
              <button
                type="button"
                disabled={isExportingPng}
                onClick={() =>
                  void captureHighResPng({
                    downloadLocal: true,
                    uploadArchive: Boolean(taskId),
                    transparentBg: transparentPng,
                    pureFigure: cleanPng,
                  })
                }
                className="px-3 py-1 rounded-l-lg bg-emerald-600 text-white text-xs font-bold hover:bg-emerald-700 disabled:opacity-50 flex items-center gap-1.5"
              >
                <Camera className="w-3.5 h-3.5" />
                {isExportingPng ? pick('渲染中…', 'Rendering...') : pick('高清 PNG', 'Hi-Res PNG')}
              </button>
              <button
                type="button"
                onClick={() => setPngMenuOpen((v) => !v)}
                className="px-1.5 py-1 rounded-r-lg bg-emerald-700 text-white hover:bg-emerald-800 border-l border-emerald-500"
                title={pick('PNG 出图选项（分辨率 / 英文图例 / 透明背景 / 纯净无角标）', 'PNG export options')}
              >
                <ChevronDown className="w-3.5 h-3.5" />
              </button>
            </div>
            {pngMenuOpen && (
              <div className="absolute right-0 top-9 w-64 rounded-xl border border-slate-200 bg-white shadow-xl p-3 space-y-2.5 text-xs z-30">
                <div className="font-bold text-slate-800 border-b border-slate-100 pb-1">{pick('出版级 PNG 出图设置', 'PNG Figure Export Settings')}</div>
                <div className="space-y-1">
                  <div className="text-[11px] font-semibold text-slate-500">{pick('导出分辨率', 'Resolution')}</div>
                  <div className="grid grid-cols-3 gap-1">
                    {(
                      [
                        { res: 1800 as ExportResolution, label: '1800px' },
                        { res: 2400 as ExportResolution, label: '2400px·300DPI' },
                        { res: 3600 as ExportResolution, label: '3600px·600DPI' },
                      ]
                    ).map((opt) => (
                      <button
                        key={opt.res}
                        type="button"
                        onClick={() => setExportRes(opt.res)}
                        className={`px-1.5 py-1 rounded border text-[11px] font-semibold transition-colors ${
                          exportRes === opt.res
                            ? 'bg-emerald-600 text-white border-emerald-600'
                            : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>
                <label className="flex items-center justify-between cursor-pointer text-slate-700">
                  <span>{pick('内嵌英文图例 (Arial)', 'Embed Legend (Arial)')}</span>
                  <input
                    type="checkbox"
                    checked={embedLegendPng}
                    onChange={(e) => setEmbedLegendPng(e.target.checked)}
                    className="rounded text-emerald-600"
                  />
                </label>
                <label className="flex items-center justify-between cursor-pointer text-slate-700">
                  <span>{pick('透明底色 (用于 PPT/排版)', 'Transparent Background')}</span>
                  <input
                    type="checkbox"
                    checked={transparentPng}
                    onChange={(e) => setTransparentPng(e.target.checked)}
                    className="rounded text-emerald-600"
                  />
                </label>
                <label className="flex items-center justify-between cursor-pointer text-slate-700">
                  <span>{pick('纯净无角标 (论文插图模式)', 'Clean Canvas (No Watermark)')}</span>
                  <input
                    type="checkbox"
                    checked={cleanPng}
                    onChange={(e) => setCleanPng(e.target.checked)}
                    className="rounded text-emerald-600"
                  />
                </label>
                <button
                  type="button"
                  onClick={() => {
                    setPngMenuOpen(false);
                    void captureHighResPng({
                      downloadLocal: true,
                      uploadArchive: Boolean(taskId),
                      transparentBg: transparentPng,
                      pureFigure: cleanPng,
                    });
                  }}
                  className="w-full py-1.5 rounded-lg bg-emerald-600 text-white font-bold hover:bg-emerald-700 flex items-center justify-center gap-1.5"
                >
                  <Download className="w-3.5 h-3.5" />
                  {pick(`立即渲染下载 (${exportRes}px)`, `Render & Download (${exportRes}px)`)}
                </button>
              </div>
            )}

            {onExportPml && (
              <button
                type="button"
                onClick={onExportPml}
                title={pick('导出 PyMOL 出版级复现脚本 (.pml)', 'Export PyMOL reproducibility script (.pml)')}
                className="px-2.5 py-1 rounded-lg bg-white border border-slate-200 text-slate-700 text-xs font-bold hover:border-emerald-400 hover:text-emerald-700 flex items-center gap-1"
              >
                <FileCode2 className="w-3.5 h-3.5 text-indigo-600" />
                .PML
              </button>
            )}
          </div>
        </div>
      </div>

      {/* ── 可折叠高级微调抽屉 ── */}
      {advancedOpen && (
        <div className="px-4 py-3 bg-slate-50 border-b border-slate-200 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
          <div className="space-y-1.5">
            <div className="font-bold text-slate-700 flex items-center justify-between">
              <span>{pick('蛋白飘带透明度', 'Cartoon Opacity')}</span>
              <span className="font-mono text-emerald-700">{Math.round(proteinOpacity * 100)}%</span>
            </div>
            <input
              type="range"
              min={0.15}
              max={1.0}
              step={0.05}
              value={proteinOpacity}
              onChange={(e) => setProteinOpacity(parseFloat(e.target.value))}
              className="w-full accent-emerald-600"
            />
            <div className="flex items-center justify-between pt-1">
              <label className="flex items-center gap-1.5 font-semibold text-slate-700 cursor-pointer">
                <input type="checkbox" checked={slabEnabled} onChange={(e) => setSlabEnabled(e.target.checked)} className="rounded text-emerald-600" />
                <span>{pick('Z-Slab 切面裁剪', 'Z-Slab Clipping')}</span>
              </label>
              {slabEnabled && (
                <span className="font-mono text-[11px] text-slate-500">±{slabHalfWidth} Å</span>
              )}
            </div>
            {slabEnabled && (
              <input
                type="range"
                min={6}
                max={32}
                step={2}
                value={slabHalfWidth}
                onChange={(e) => setSlabHalfWidth(parseInt(e.target.value, 10))}
                className="w-full accent-sky-600"
              />
            )}
          </div>

          <div className="space-y-1.5">
            <div className="font-bold text-slate-700">{pick('口袋表面 & 描边', 'Surface & Outline')}</div>
            <div className="grid grid-cols-2 gap-1">
              {[
                { id: 'none', label: pick('无表面', 'None') },
                { id: 'pocket_ses', label: pick('口袋凹槽', 'Pocket SES') },
                { id: 'hydrophobic', label: pick('疏水/亲水', 'Hydrophobic') },
                { id: 'global_ses', label: pick('全局表面', 'Global SES') },
              ].map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setSurfaceOpt(m.id as SurfaceOption)}
                  className={`px-2 py-1 rounded border font-semibold ${
                    surfaceOpt === m.id ? 'bg-slate-800 text-white border-slate-800' : 'bg-white text-slate-700 border-slate-200'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
            <label className="flex items-center gap-1.5 font-semibold text-slate-700 cursor-pointer pt-1">
              <input type="checkbox" checked={outlineEnabled} onChange={(e) => setOutlineEnabled(e.target.checked)} className="rounded text-emerald-600" />
              <span>{pick('黑线轮廓描边 (Illustrate)', 'Black Ink Outline')}</span>
            </label>
            <label
              className="flex items-center gap-1.5 font-semibold text-slate-700 cursor-pointer"
              title={pick('在局部特写模式下隐藏 N/C/O/OXT 主链原子', 'Hide backbone N/C/O/OXT atoms in closeup mode')}
            >
              <input
                type="checkbox"
                checked={hidePeptideBackbone}
                onChange={(e) => setHidePeptideBackbone(e.target.checked)}
                className="rounded text-emerald-600"
              />
              <span>{pick('仅保留侧链与 Cα（隐藏断头肽键）', 'Side Chains & Cα Only')}</span>
            </label>
          </div>

          <div className="space-y-1.5">
            <div className="font-bold text-slate-700">{pick('配体呈现与配色', 'Ligand Style & Palette')}</div>
            <div className="flex flex-wrap gap-1">
              {[
                { id: 'stick', label: pick('棍棒', 'Stick') },
                { id: 'ball_stick', label: pick('球棍', 'Ball-Stick') },
                { id: 'sphere', label: pick('空间填充', 'Sphere') },
                { id: 'line', label: pick('细线', 'Line') },
              ].map((rep) => (
                <button
                  key={rep.id}
                  type="button"
                  onClick={() => setLigandRep(rep.id as LigandRep)}
                  className={`px-2 py-0.5 rounded border font-semibold ${
                    ligandRep === rep.id ? 'bg-amber-600 text-white border-amber-600' : 'bg-white text-slate-700 border-slate-200'
                  }`}
                >
                  {rep.label}
                </button>
              ))}
            </div>
            <div className="flex flex-wrap gap-1 pt-0.5">
              {[
                { id: 'amber', label: pick('琥珀金', 'Amber'), dot: '#D97706' },
                { id: 'teal', label: pick('湖青', 'Teal'), dot: '#0D9488' },
                { id: 'emerald', label: pick('翡翠绿', 'Emerald'), dot: '#059669' },
                { id: 'cpk', label: pick('经典灰CPK', 'Slate CPK'), dot: '#475569' },
              ].map((pal) => (
                <button
                  key={pal.id}
                  type="button"
                  onClick={() => setLigandPalette(pal.id as LigandPalette)}
                  className={`px-2 py-0.5 rounded border font-semibold flex items-center gap-1 ${
                    ligandPalette === pal.id ? 'bg-slate-800 text-white border-slate-800' : 'bg-white text-slate-700 border-slate-200'
                  }`}
                >
                  <span className="w-2 h-2 rounded-full" style={{ backgroundColor: pal.dot }} />
                  {pal.label}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="font-bold text-slate-700">{pick('残基范围、氢原子与背景', 'Residues, H & Canvas')}</div>
            <div className="flex flex-wrap gap-1">
              {[
                { id: 'plip', label: pick('PLIP 关键残基', 'PLIP Contacts') },
                { id: 'pocket_45', label: pick('4.5 Å 全口袋', '4.5 Å Pocket') },
                { id: 'none', label: pick('隐藏侧链', 'Hide Sidechains') },
              ].map((sc) => (
                <button
                  key={sc.id}
                  type="button"
                  onClick={() => setResidueScope(sc.id as ResidueScope)}
                  className={`px-2 py-0.5 rounded border font-semibold ${
                    residueScope === sc.id ? 'bg-emerald-600 text-white border-emerald-600' : 'bg-white text-slate-700 border-slate-200'
                  }`}
                >
                  {sc.label}
                </button>
              ))}
            </div>
            <div className="flex flex-wrap items-center gap-1 pt-0.5">
              {[
                { id: 'polar', label: pick('隐碳氢(推荐)', 'Polar H Only') },
                { id: 'all', label: pick('显示全氢', 'All Hydrogens') },
              ].map((h) => (
                <button
                  key={h.id}
                  type="button"
                  onClick={() => setHydrogenDisplay(h.id as HydrogenDisplay)}
                  className={`px-2 py-0.5 rounded border font-semibold ${
                    hydrogenDisplay === h.id ? 'bg-sky-700 text-white border-sky-700' : 'bg-white text-slate-700 border-slate-200'
                  }`}
                >
                  {h.label}
                </button>
              ))}
              {Boolean(showGridBox) && (
                <button
                  type="button"
                  onClick={() => setBoxVisible((v) => !v)}
                  className={`px-2 py-0.5 rounded border font-semibold ${
                    boxVisible ? 'bg-indigo-600 text-white border-indigo-600' : 'bg-white text-slate-700 border-slate-200'
                  }`}
                >
                  {boxVisible ? pick('隐位点盒', 'Hide Box') : pick('显位点盒', 'Show Box')}
                </button>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-1 pt-0.5">
              <span className="text-[11px] font-semibold text-slate-500 mr-0.5">{pick('画布背景：', 'Background:')}</span>
              {(
                [
                  { id: 'white', label: pick('纯白', 'White') },
                  { id: 'soft_gray', label: pick('柔灰', 'Soft Gray') },
                  { id: 'dark', label: pick('深空蓝', 'Navy') },
                ] as Array<{ id: BgOption; label: string }>
              ).map((bg) => (
                <button
                  key={bg.id}
                  type="button"
                  onClick={() => setBgOpt(bg.id)}
                  className={`px-2 py-0.5 rounded border font-semibold ${
                    bgOpt === bg.id ? 'bg-slate-800 text-white border-slate-800' : 'bg-white text-slate-700 border-slate-200'
                  }`}
                >
                  {bg.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* ── 跨 Tab 残基聚焦提示 / 测距提示 / 出图提示条 ── */}
      {(focusedResidue || focusedAtomPair || measureMode || statusNotice) && (
        <div className="px-3.5 py-2 bg-amber-50/90 border-b border-amber-200 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-3 text-slate-800">
            {statusNotice && <span className="font-bold text-emerald-800">{statusNotice}</span>}
            {focusedAtomPair && (
              <span className="font-bold text-cyan-900">
                {pick('🔗 聚焦原子对：', '🔗 Focused Atom Pair: ')}
                <code className="font-mono">{focusedAtomPair.label}</code>
              </span>
            )}
            {focusedResidue && (
              <span className="font-bold text-amber-950">
                {pick('🎯 聚焦残基：', '🎯 Focused Residue: ')}
                <code className="font-mono">{focusedResidue}</code>
              </span>
            )}
            {measureMode && (
              <span className="font-semibold text-sky-900">
                {pick('📏 测距/测角中：', '📏 Measuring: ')}
                {measureAngle
                  ? ` ∠ = ${measureAngle.angle.toFixed(1)}° (${measureAngle.a} - ${measureAngle.b} - ${measureAngle.c})`
                  : measureResult
                    ? isEn
                      ? ` Dist = ${measureResult.distance.toFixed(2)} Å (${measureResult.a} ↔ ${measureResult.b}) · click 3rd atom for angle`
                      : ` 距离 = ${measureResult.distance.toFixed(2)} Å (${measureResult.a} ↔ ${measureResult.b}) · 可点第3原子测夹角`
                    : measureAtoms.length === 1
                      ? isEn
                        ? ` Start ${measureAtoms[0].label} selected · click 2nd atom`
                        : ` 已选起点 ${measureAtoms[0].label} · 请点击第 2 个原子`
                      : pick('请在 3D 结构上依次点击 2 个或 3 个原子', 'Click 2 or 3 atoms on the 3D structure')}
              </span>
            )}
          </div>
          {(focusedResidue || focusedAtomPair) && (
            <button
              type="button"
              onClick={resetFocusToPocket}
              className="px-2 py-0.5 rounded border border-amber-300 bg-white text-[11px] font-bold text-amber-800 hover:bg-amber-100 flex items-center gap-1"
            >
              <RotateCcw className="w-3 h-3" />
              {pick('恢复口袋全景', 'Reset Pocket View')}
            </button>
          )}
        </div>
      )}

      {/* ── 主 WebGL 3D 画布 + 悬浮原子探针 + 左下可交互互作图例 ── */}
      <div className="relative w-full z-0 isolate" style={{ height: `${height}px`, minHeight: '420px' }}>
        <div
          ref={containerRef}
          className="w-full h-full relative z-0 isolate overflow-hidden"
          style={{ width: '100%', height: '100%' }}
        />

        {hoverInfo && (
          <div className="pointer-events-none absolute top-3 left-3 z-10 rounded-lg bg-slate-900/80 backdrop-blur-sm px-2.5 py-1 text-[11px] font-mono font-semibold text-white shadow">
            {hoverInfo}
          </div>
        )}

        {comparisonLabel && (
          <div className="pointer-events-none absolute top-3 right-3 z-10 rounded-lg bg-sky-600/90 px-2.5 py-1 text-[11px] font-bold text-white shadow">
            {pick('叠加比较 B（天蓝）：', 'Overlay B (Sky Blue): ')}
            {comparisonLabel}
          </div>
        )}

        {totalEdges > 0 && (
          <div className="absolute bottom-3 left-3 z-10 max-w-xs rounded-xl border border-slate-200/90 bg-white/92 backdrop-blur-sm shadow-md text-[11px]">
            <button
              type="button"
              onClick={() => setLegendOpen((v) => !v)}
              className="w-full px-3 py-1.5 flex items-center justify-between gap-3 font-bold text-slate-800 hover:bg-slate-50 rounded-t-xl"
            >
              <span className="flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5 text-emerald-600" />
                {pick('原子级互作图例（点击显隐）', 'Interaction Legend (Toggle)')}
              </span>
              {legendOpen ? <ChevronDown className="w-3.5 h-3.5 text-slate-400" /> : <ChevronUp className="w-3.5 h-3.5 text-slate-400" />}
            </button>
            {legendOpen && (
              <div className="px-2.5 pb-2 pt-1 flex flex-wrap gap-1.5 border-t border-slate-100">
                {INTERACTION_CATEGORIES.map((cat) => {
                  const n = edgeCounts[cat] || 0;
                  if (n === 0) return null;
                  const spec = INTERACTION_STYLES[cat];
                  const active = enabledCategories[cat];
                  return (
                    <button
                      key={cat}
                      type="button"
                      onClick={() => setEnabledCategories((prev) => ({ ...prev, [cat]: !prev[cat] }))}
                      className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md border font-semibold transition-all ${
                        active ? 'bg-white border-slate-200 text-slate-800 shadow-xs' : 'bg-slate-100 border-slate-200 text-slate-400 line-through opacity-70'
                      }`}
                    >
                      <span className="w-3 h-0.5 rounded-full inline-block" style={{ backgroundColor: spec.color, height: '3px' }} />
                      <span>{isEn ? spec.labelEn : spec.labelZh}</span>
                      <span className="font-mono text-[11px] text-slate-500">{n}</span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
});

MoleculeViewer.displayName = 'MoleculeViewer';
export default MoleculeViewer;

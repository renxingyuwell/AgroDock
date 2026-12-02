import type { Pose, Pocket } from '@/lib/api';

export type PubPreset =
  | 'publication'
  | 'binding_closeup'
  | 'pocket_surface'
  | 'illustrate'
  | 'dark_presentation';

export type ViewScope =
  | 'full_protein'
  | 'interacting_subunits'
  | 'pocket_ribbon'
  | 'ligand_residues_only';

export type ProteinColorScheme =
  | 'slate_silver'
  | 'secondary_structure'
  | 'by_chain'
  | 'nc_pastel'
  | 'plddt_confidence'
  | 'sage_teal'
  | 'warm_ivory';

export type ExportResolution = 1800 | 2400 | 3600;

export type InteractionCategory =
  | 'metal_complex'
  | 'hydrogen_bond'
  | 'salt_bridge'
  | 'pi_stacking'
  | 'halogen_bond'
  | 'hydrophobic';

export type SurfaceOption = 'none' | 'pocket_ses' | 'global_ses' | 'hydrophobic';
export type LigandRep = 'stick' | 'ball_stick' | 'sphere' | 'line';
export type LigandPalette = 'amber' | 'teal' | 'emerald' | 'cpk';
export type ResidueScope = 'plip' | 'pocket_45' | 'none';
export type BgOption = 'white' | 'soft_gray' | 'dark';
export type HydrogenDisplay = 'polar' | 'none' | 'all';

export interface MoleculeViewerProps {
  receptorPdb?: string;
  ligandPdbqt?: string;
  ligandSdf?: string;
  ghostPdbqt?: string;
  comparisonSdf?: string;
  comparisonLabel?: string;
  ensembleSdfs?: string[];
  agroTrustGate?: Record<string, any> | null;
  interactionsOverride?: any[];
  pose?: Pose;
  pocket?: Pocket | null;
  width?: number;
  height?: number;
  ligandName?: string;
  affinity?: number;
  showGridBox?: boolean;
  onExportPdf?: () => void;
  onExportPml?: () => void;
  taskId?: string | null;
  candidateId?: string | null;
  center?: { x: number; y: number; z: number };
  size?: { x: number; y: number; z: number };
  // 兼容旧属性入参
  renderStyle?: 'default' | 'nature' | 'cell' | 'professional';
  surfaceMode?: 'none' | 'neutral_surface' | 'electrostatic' | 'hydrophobic';
  ligandStyle?: 'default' | 'stick' | 'line' | 'cross' | 'sphere' | 'surface';
}

export interface MoleculeViewerRef {
  handleCapture: () => Promise<void>;
  handleExportPdf: () => void;
}

export interface Point3D {
  x: number;
  y: number;
  z: number;
}

export interface ParsedInteractionEdge {
  id: string;
  category: InteractionCategory;
  residueId: string;
  residueLabel: string;
  chain: string;
  resi: number;
  resn: string;
  start: Point3D;
  end: Point3D;
  distance: number;
  subtype?: string;
  source: 'plip' | 'agro_metal' | 'agro_pi' | 'binding_summary' | 'geometric_fallback';
}

export interface HighlightResidue {
  chain: string;
  resi: number;
  resn: string;
  residueId: string;
  label: string;
  isMetal: boolean;
  categories: InteractionCategory[];
  anchorCoord: Point3D;
}

export interface ExtractedInteractions {
  edges: ParsedInteractionEdge[];
  residues: HighlightResidue[];
  metalResidues: HighlightResidue[];
}

export interface InteractionStyleSpec {
  category: InteractionCategory;
  labelZh: string;
  labelEn: string;
  color: string;
  radius: number;
  dashLength: number;
  gapLength: number;
  opacity: number;
  badgeCls: string;
}

export const INTERACTION_CATEGORIES: InteractionCategory[] = [
  'metal_complex',
  'hydrogen_bond',
  'salt_bridge',
  'pi_stacking',
  'halogen_bond',
  'hydrophobic',
];

export const INTERACTION_STYLES: Record<InteractionCategory, InteractionStyleSpec> = {
  metal_complex: {
    category: 'metal_complex',
    labelZh: '催化金属配位',
    labelEn: 'Metal Coordination',
    color: '#0F766E',
    radius: 0.088,
    dashLength: 0.18,
    gapLength: 0.12,
    opacity: 0.96,
    badgeCls: 'bg-teal-50 text-teal-800 border-teal-300',
  },
  hydrogen_bond: {
    category: 'hydrogen_bond',
    labelZh: '氢键',
    labelEn: 'Hydrogen Bond',
    color: '#1D4ED8',
    radius: 0.075,
    dashLength: 0.22,
    gapLength: 0.16,
    opacity: 0.94,
    badgeCls: 'bg-blue-50 text-blue-800 border-blue-300',
  },
  salt_bridge: {
    category: 'salt_bridge',
    labelZh: '盐桥/静电',
    labelEn: 'Salt Bridge / Electrostatic',
    color: '#BE123C',
    radius: 0.08,
    dashLength: 0.24,
    gapLength: 0.14,
    opacity: 0.94,
    badgeCls: 'bg-rose-50 text-rose-800 border-rose-300',
  },
  pi_stacking: {
    category: 'pi_stacking',
    labelZh: 'π-π 堆积',
    labelEn: 'π-π Stacking',
    color: '#7C3AED',
    radius: 0.074,
    dashLength: 0.2,
    gapLength: 0.18,
    opacity: 0.92,
    badgeCls: 'bg-violet-50 text-violet-800 border-violet-300',
  },
  halogen_bond: {
    category: 'halogen_bond',
    labelZh: '卤键',
    labelEn: 'Halogen Bond',
    color: '#0284C7',
    radius: 0.07,
    dashLength: 0.2,
    gapLength: 0.16,
    opacity: 0.92,
    badgeCls: 'bg-sky-50 text-sky-800 border-sky-300',
  },
  hydrophobic: {
    category: 'hydrophobic',
    labelZh: '疏水接触',
    labelEn: 'Hydrophobic Contacts',
    color: '#D97706',
    radius: 0.048,
    dashLength: 0.16,
    gapLength: 0.2,
    opacity: 0.72,
    badgeCls: 'bg-amber-50 text-amber-800 border-amber-300',
  },
};

export const PROTEIN_RESIDUES = [
  'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
  'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
  'HID', 'HIE', 'HIP', 'CYX', 'MSE', 'SEC',
];

export const METAL_ELEMENTS = ['FE', 'ZN', 'MG', 'MN', 'CO', 'CU', 'CA', 'NI', 'MO'];
export const WATER_RESIDUES = ['HOH', 'WAT', 'DOD'];

export const LIGAND_CARBON_HEX: Record<LigandPalette, string> = {
  amber: '#D97706',
  teal: '#0D9488',
  emerald: '#059669',
  cpk: '#475569',
};

export const CPK_ATOM_COLORS: Record<string, string> = {
  O: '#DC2626',
  N: '#2563EB',
  S: '#CA8A04',
  P: '#EA580C',
  F: '#16A34A',
  CL: '#15803D',
  BR: '#991B1B',
  I: '#6D28D9',
  B: '#DB2777',
  SE: '#EA580C',
  H: '#E2E8F0',
};

export const INTERACTION_EN_LABELS: Record<InteractionCategory, string> = {
  metal_complex: 'Metal coord.',
  hydrogen_bond: 'H-bond',
  salt_bridge: 'Salt bridge',
  pi_stacking: 'pi-pi stacking',
  halogen_bond: 'Halogen bond',
  hydrophobic: 'Hydrophobic',
};

export const PROTEIN_COLOR_SCHEMES: Array<{
  id: ProteinColorScheme;
  label: string;
  labelEn: string;
  swatch: string;
  desc: string;
  descEn: string;
}> = [
  { id: 'slate_silver', label: '雅致银蓝', labelEn: 'Slate Silver', swatch: '#CBD5E1', desc: 'SCI 顶刊最常用低饱和单色，突显配体与侧链', descEn: 'Clean low-saturation monochrome to highlight ligand & binding residues' },
  { id: 'secondary_structure', label: '二级结构', labelEn: 'Secondary Structure', swatch: '#5B8DB8', desc: 'α-螺旋钢青蓝 · β-折叠暖沙金 · Loop 柔银灰', descEn: 'Steel blue helices · warm amber sheets · soft slate loops' },
  { id: 'by_chain', label: '多亚基按链', labelEn: 'By Chain', swatch: '#6FA89B', desc: '莫兰迪低饱和多链色盘，清晰区分同/异源亚基', descEn: 'Muted multi-chain palette distinguishing subunits clearly' },
  { id: 'nc_pastel', label: 'N→C 柔彩渐变', labelEn: 'N->C Pastel Gradient', swatch: '#4E9A96', desc: '柔和高雅的青绿→暖杏 N→C 渐变（非荧光彩虹）', descEn: 'Refined teal-to-coral N->C gradient (publication safe)' },
  { id: 'plddt_confidence', label: 'pLDDT 置信度', labelEn: 'pLDDT Confidence', swatch: '#2563EB', desc: 'AlphaFold / Boltz 局部置信度蓝→黄→橙映射', descEn: 'AlphaFold / Boltz per-residue pLDDT confidence map' },
  { id: 'sage_teal', label: '鼠尾草青', labelEn: 'Sage Teal', swatch: '#8FB8B0', desc: '清新农林植物靶标学术汇报配色', descEn: 'Crisp sage-teal theme for agricultural target figures' },
  { id: 'warm_ivory', label: '象牙暖白', labelEn: 'Warm Ivory', swatch: '#E5DFD3', desc: '极简温润象牙白骨架，强衬托深色金属与芳环', descEn: 'Warm ivory backbone contrasting dark metals and aromatics' },
];

export const CHAIN_PALETTE = [
  '#5B8DB8',
  '#D6A96C',
  '#6FA89B',
  '#9F8AB8',
  '#C98A8B',
  '#7C93A8',
  '#B89B72',
  '#64958F',
];

export const NC_PASTEL_STOPS: Array<[number, number, number]> = [
  [59, 110, 140],   // #3B6E8C 钢青
  [78, 154, 150],   // #4E9A96 湖青
  [126, 184, 138],  // #7EB88A 鼠尾草绿
  [223, 193, 110],  // #DFC16E 麦穗金
  [214, 123, 103],  // #D67B67 陶釉珊瑚
];

export const SS_COLORS = {
  h: '#5B8DB8',
  s: '#D4A359',
  c: '#D8DEE6',
};

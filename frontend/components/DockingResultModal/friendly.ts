/**
 * Unified bilingual human-friendly translation helpers for DockingResultModal.
 */

export const TIER_LABELS: Record<string, string> = {
  high: '证据充分（高置信）',
  sufficient: '证据充分',
  moderate: '证据中等（需配实验对照）',
  insufficient: '证据不足（仅探索参考）',
  exploratory: '探索性结果',
  robust_hypothesis: '稳健构象假设',
  mutation_candidate: '突变候选（仍需实验）',
};

export const TIER_LABELS_EN: Record<string, string> = {
  high: 'High Evidence (High Confidence)',
  sufficient: 'Sufficient Evidence',
  moderate: 'Moderate Evidence (Control Assay Recommended)',
  insufficient: 'Insufficient Evidence (Exploratory Only)',
  exploratory: 'Exploratory Pose Hypothesis',
  robust_hypothesis: 'Robust Pose Hypothesis',
  mutation_candidate: 'Mutation Candidate (Verify Experimentally)',
};

export const BLOCKER_LABELS: Record<string, string> = {
  predicted_receptor_requires_independent_structural_validation: '预测受体结构需要独立结构评估',
  requested_site_specific_protonation_not_applied: '位点敏感质子化未成功应用',
  site_specific_protonation_not_preserved_in_docking_model: '位点敏感质子化状态未被证明传递到最终 PDBQT',
  state_space_truncated: '配体化学状态空间被截断',
  insufficient_sampling: '采样次数不足',
  no_replicate_convergence: '重复采样未收敛',
  cluster_fraction_too_low: '主导结构簇占比过低',
  pocket_not_confirmed: '活性口袋未获双方法确认',
  pocket_not_supported_in_blind_search: '盲对接口袋缺乏跨方法或高置信度能量支撑',
  pose_confidence_or_cross_method_support_insufficient: '结合姿态缺少高 CNN 评分或独立引擎几何印证',
  interaction_polar_quality_not_satisfied: '关键极性互作网络未满足或存在未补偿极性包埋',
  ligand_out_of_pocket: '配体位于口袋之外',
  pose_outside_target_pocket: '配体质心超出目标口袋有效半径',
  posebusters_validation_failed: '未通过 PoseBusters 物理化学几何校验',
  posebusters_physical_chemical_passed: '通过 PoseBusters 适用物理化学与立体几何核验',
  pocket_boundary_verified: '配体质心位于目标口袋核心边界内',
  fast_multi_box_rule_d_pose_selection: '通过 AgroDock-Fast 多盒检索与物理-CNN 共识优选',
  crystal_grade_sidechain_relaxation: '已完成局部诱导契合受控侧链弛豫',
  plip_sidechain_interaction_consensus: 'PLIP 原子级检测确认存在明确侧链/催化核心互作',
  no_independent_engine_validation: '缺少独立引擎验证',
  out_of_pocket_excluded: '袋外构象（已排除推荐）',
  qualified_candidate: '合格可分析候选',
  recommended_hypothesis: '推荐结合假说',
  fast_single_run: 'Fast 多盒极速单链路',
};

export const BLOCKER_LABELS_EN: Record<string, string> = {
  predicted_receptor_requires_independent_structural_validation: 'Predicted receptor requires independent structural validation',
  requested_site_specific_protonation_not_applied: 'Requested site-specific protonation was not applied',
  site_specific_protonation_not_preserved_in_docking_model: 'Site-specific protonation not proven in final PDBQT',
  state_space_truncated: 'Ligand chemical state space truncated',
  insufficient_sampling: 'Insufficient replicate sampling',
  no_replicate_convergence: 'Replicate runs did not converge',
  cluster_fraction_too_low: 'Dominant cluster fraction too low',
  pocket_not_confirmed: 'Pocket lacks dual-method confirmation',
  pocket_not_supported_in_blind_search: 'Blind-docking pocket lacks orthogonal support',
  pose_confidence_or_cross_method_support_insufficient: 'Pose lacks high CNN score or orthogonal engine support',
  interaction_polar_quality_not_satisfied: 'Key polar network unsatisfied or buried polar penalty detected',
  ligand_out_of_pocket: 'Ligand placed outside target pocket',
  pose_outside_target_pocket: 'Ligand centroid exceeds target pocket radius',
  posebusters_validation_failed: 'Failed PoseBusters physicochemical geometry check',
  posebusters_physical_chemical_passed: 'Passed PoseBusters stereochemical & clash checks',
  pocket_boundary_verified: 'Ligand centroid verified inside target pocket boundary',
  fast_multi_box_rule_d_pose_selection: 'Selected by AgroDock-Fast multi-box + 3D-CNN Rule D arbitration',
  crystal_grade_sidechain_relaxation: 'Controlled local induced-fit side-chain relaxation applied',
  plip_sidechain_interaction_consensus: 'PLIP confirms reproducible side-chain/catalytic interactions',
  no_independent_engine_validation: 'Missing independent orthogonal engine validation',
  out_of_pocket_excluded: 'Out-of-pocket pose (excluded from formal recommendation)',
  qualified_candidate: 'Physically qualified candidate',
  recommended_hypothesis: 'Recommended binding hypothesis',
  fast_single_run: 'Fast single-engine multi-box pipeline',
};

export const INFORMATIONAL_LABELS: Record<string, string> = {
  predicted_receptor_structure_used: '受体为预测结构（AlphaFold 等）：口袋与侧链构象需结合独立结构证据评估',
  blind_pocket_without_orthogonal_engine_confirmation: '盲对接口袋依赖强结合能与高 CNN 支撑，缺少独立跨方法几何印证',
  fast_tier_single_engine_no_boltz_diffdock_md: 'Fast 极速初筛档不运行 Boltz-2 共折叠、DiffDock 与分子动力学（属省时计算边界，非错误）',
  exploratory_screening_hypothesis: '本档产物定位为快速初筛与探索性突变假说，高关键实验前建议用 Standard/Pro 复核',
  boltz_diffdock_unavailable_or_skipped: '当前档位或运行未触发 Boltz-2 / DiffDock 跨引擎交叉校验',
  protenix_skipped_in_fast_standard: '仅 Pro 档难例门控会按需触发 Protenix 二次仲裁',
};

export const INFORMATIONAL_LABELS_EN: Record<string, string> = {
  predicted_receptor_structure_used: 'Predicted receptor model used (e.g., AlphaFold); evaluate pocket geometry cautiously',
  blind_pocket_without_orthogonal_engine_confirmation: 'Blind pocket relies on physics score & 3D-CNN without orthogonal co-folding',
  fast_tier_single_engine_no_boltz_diffdock_md: 'Fast triage omits Boltz-2 co-folding, DiffDock & MD by design for rapid CPU execution',
  exploratory_screening_hypothesis: 'Exploratory screening hypothesis; corroborate with Standard/Pro before wet-lab mutagenesis',
  boltz_diffdock_unavailable_or_skipped: 'Boltz-2 / DiffDock cross-validation skipped or unavailable in current tier',
  protenix_skipped_in_fast_standard: 'Protenix arbitration runs only on hard-case gate triggers in AgroDock-Pro',
};

export const CLUSTERING_LABELS: Record<string, string> = {
  butina_receptor_frame_symmetry_aware: '受体坐标系、对称感知聚类',
  receptor_frame_butina: '受体坐标系聚类',
  butina: '结构相似度聚类',
};

export const CLUSTERING_LABELS_EN: Record<string, string> = {
  butina_receptor_frame_symmetry_aware: 'Receptor-frame symmetry-aware RMSD clustering',
  receptor_frame_butina: 'Receptor-frame Butina clustering',
  butina: 'Conformational similarity clustering',
};

export function localizeBackendPhrase(text: unknown, lang: 'zh' | 'en' = 'zh'): string {
  const s = String(text ?? '').trim();
  if (!s || lang !== 'en') return s;
  if (!/[\u4e00-\u9fff]/.test(s)) return s;
  const pairs: Array<[string, string]> = [
    ['未满足证据准入门槛', 'Did not satisfy full evidence gate threshold'],
    ['单范式或 Fast 模式未满足双模型一致共识', 'Single-engine or Fast mode lacks dual-model consensus'],
    ['通过 AgroDock-Fast 多盒检索与物理-CNN 共识优选', 'Selected via AgroDock-Fast multi-box physics + 3D-CNN consensus'],
    ['未开启双次独立验证', 'Native two-call verification disabled'],
    ['姿态未通过物理门控', 'Pose failed physical gate'],
    ['构象位于口袋之外', 'Ligand placed outside target pocket'],
    ['催化金属配位', 'Catalytic Metal Coordination'],
    ['氢键', 'Hydrogen Bond'],
    ['疏水作用', 'Hydrophobic Contact'],
    ['盐桥', 'Salt Bridge'],
    ['π-π 堆积', 'π-π Stacking'],
    ['卤键', 'Halogen Bond'],
    ['水桥', 'Water Bridge'],
    ['正式交付候选', 'Formal Delivery Candidate'],
    ['备选/对比构象', 'Alternative / Comparison Pose'],
    ['已自动保留金属与辅因子', 'Intrinsic metals & cofactors preserved'],
    ['默认移除游离溶剂水', 'Bulk solvent waters stripped'],
  ];
  let out = s;
  for (const [zh, en] of pairs) {
    out = out.split(zh).join(en);
  }
  if (/[\u4e00-\u9fff]/.test(out)) {
    return 'See quantitative metrics and structured physical gate flags.';
  }
  return out;
}

export function tierLabel(tier: unknown, lang: 'zh' | 'en' = 'zh'): string {
  const k = String(tier ?? '');
  if (lang === 'en') return TIER_LABELS_EN[k] ?? (k || 'Exploratory Hypothesis');
  return TIER_LABELS[k] ?? (k || '探索性结果');
}

export function blockerLabel(item: string, lang: 'zh' | 'en' = 'zh'): string {
  if (lang === 'en') {
    return BLOCKER_LABELS_EN[item] ?? INFORMATIONAL_LABELS_EN[item] ?? localizeBackendPhrase(item, 'en');
  }
  return BLOCKER_LABELS[item] ?? INFORMATIONAL_LABELS[item] ?? item;
}

export function clusteringLabel(method: unknown, lang: 'zh' | 'en' = 'zh'): string {
  const k = String(method ?? '');
  if (lang === 'en') return CLUSTERING_LABELS_EN[k] ?? 'Receptor-frame symmetry-aware RMSD clustering';
  return CLUSTERING_LABELS[k] ?? '受体坐标系、对称感知 RMSD 聚类';
}

export const INTERACTION_TYPE_LABELS: Record<string, { label: string; labelEn: string; plain: string; plainEn: string }> = {
  hydrogen_bond: { label: '氢键', labelEn: 'H-Bond', plain: '方向性强的特异性识别', plainEn: 'Directional specific polar anchor' },
  h_bond: { label: '氢键', labelEn: 'H-Bond', plain: '方向性强的特异性识别', plainEn: 'Directional specific polar anchor' },
  hbond: { label: '氢键', labelEn: 'H-Bond', plain: '方向性强的特异性识别', plainEn: 'Directional specific polar anchor' },
  hydrophobic: { label: '疏水作用', labelEn: 'Hydrophobic', plain: '疏水接触：提供结合稳定性', plainEn: 'Non-polar pocket burial & affinity stability' },
  salt_bridge: { label: '盐桥', labelEn: 'Salt Bridge', plain: '正负电荷间的强静电作用', plainEn: 'Strong electrostatic attraction between formal charges' },
  pi_stacking: { label: 'π-π 堆积', labelEn: 'π-π Stacking', plain: '芳香环堆积相互作用', plainEn: 'Aromatic ring stacking stabilization' },
  pi_stack: { label: 'π-π 堆积', labelEn: 'π-π Stacking', plain: '芳香环堆积相互作用', plainEn: 'Aromatic ring stacking stabilization' },
  pi_pi: { label: 'π-π 堆积', labelEn: 'π-π Stacking', plain: '芳香环堆积相互作用', plainEn: 'Aromatic ring stacking stabilization' },
  pi_cation: { label: 'π-阳离子', labelEn: 'π-Cation', plain: '芳香环与正电荷的静电作用', plainEn: 'Cation-aromatic electrostatic interaction' },
  halogen_bond: { label: '卤键', labelEn: 'Halogen Bond', plain: '卤素与氢键受体间的方向性作用', plainEn: 'Directional sigma-hole halogen contact' },
  halogen: { label: '卤键', labelEn: 'Halogen Bond', plain: '卤素与氢键受体间的方向性作用', plainEn: 'Directional sigma-hole halogen contact' },
  water_bridge: { label: '水桥', labelEn: 'Water Bridge', plain: '通过水分子介导的间接氢键', plainEn: 'Water-mediated hydrogen bonding network' },
  metal_complex: { label: '金属配位', labelEn: 'Metal Coord.', plain: '与催化金属离子的配位螯合作用', plainEn: 'Catalytic metal ion coordination / chelation' },
  metal: { label: '金属配位', labelEn: 'Metal Coord.', plain: '与催化金属离子的配位螯合作用', plainEn: 'Catalytic metal ion coordination / chelation' },
};

export function formatInteractionTypes(types: unknown, lang: 'zh' | 'en' = 'zh'): string {
  if (!types) return '—';
  let list: string[] = [];
  if (Array.isArray(types)) {
    list = types.map((t) => String(t).trim()).filter(Boolean);
  } else if (typeof types === 'object') {
    list = Object.keys(types as Record<string, unknown>).filter(Boolean);
  } else {
    list = String(types).split(/[,，/]/).map((s) => s.trim()).filter(Boolean);
  }
  if (list.length === 0) return '—';
  return list
    .map((t) => {
      const item = INTERACTION_TYPE_LABELS[t.toLowerCase()];
      if (!item) return localizeBackendPhrase(t, lang);
      return lang === 'en' ? item.labelEn : item.label;
    })
    .join(' · ');
}

export function formatContactToken(token: string, lang: 'zh' | 'en' = 'zh'): string {
  const raw = String(token ?? '').trim();
  if (!raw) return '—';
  const colonIdx = raw.indexOf(':');
  if (colonIdx > 0) {
    const prefix = raw.slice(0, colonIdx).toLowerCase();
    const rest = raw.slice(colonIdx + 1);
    const info = INTERACTION_TYPE_LABELS[prefix];
    if (info) {
      return lang === 'en' ? `${info.labelEn} (${rest})` : `${info.label}（${rest}）`;
    }
  }
  return raw;
}

const POSEBUSTERS_CHECK_MAP: Record<string, { label: string; labelEn: string; desc: string; descEn: string }> = {
  mol_pred_loaded: { label: '配体分子可解析', labelEn: 'Ligand Readable', desc: '对接生成的配体三维结构化学格式合法、RDKit 可读', descEn: 'Generated ligand 3D SDF parses cleanly in RDKit' },
  mol_cond_loaded: { label: '受体蛋白可解析', labelEn: 'Receptor Readable', desc: '蛋白受体 PDB 元素列、占位数与拓扑结构完整合法', descEn: 'Receptor PDB topology and element records are valid' },
  sanitization: { label: '化学价态与芳香性合法', labelEn: 'Valence & Aromaticity', desc: '原子化合价、键级与芳香环闭合均通过化学校验', descEn: 'Atomic valences, bond orders, and aromatic rings pass sanitization' },
  inchi_convertible: { label: '化学身份可标准化追溯', labelEn: 'InChI Identity Consistent', desc: '配体分子结构可无损转换并与输入分子严格一致', descEn: 'Structure converts cleanly to canonical InChI matching input identity' },
  all_atoms_connected: { label: '分子无断裂碎片', labelEn: 'All Atoms Connected', desc: '配体全部原子保持单连通拓扑，无键断裂现象', descEn: 'Ligand forms a single connected molecular graph' },
  bond_lengths: { label: '键长物理合理', labelEn: 'Bond Lengths', desc: '共价键键长处于晶体化学统计学正常区间内', descEn: 'Covalent bond lengths within crystallographic tolerance' },
  bond_angles: { label: '键角物理合理', labelEn: 'Bond Angles', desc: '分子内键角无严重张力畸变', descEn: 'Valence bond angles free of geometric distortion' },
  internal_steric_clash: { label: '配体内部无自碰撞', labelEn: 'No Internal Steric Clash', desc: '分子自身折叠原子间未发生非物理重叠挤压', descEn: 'No severe non-bonded intramolecular atom overlaps' },
  aromatic_ring_flatness: { label: '芳香环共面性合理', labelEn: 'Aromatic Ring Flatness', desc: '苯环等芳香环保持平面构象，未发生异常扭曲', descEn: 'Aromatic rings preserve planarity without puckering distortion' },
  double_bond_flatness: { label: '双键顺反共面合理', labelEn: 'Double Bond Planarity', desc: '共轭或双键几何构型保持平面且未意外翻转', descEn: 'Double-bond stereochemistry and planarity remain intact' },
  internal_energy: { label: '构象内能合理', labelEn: 'Internal Conformational Energy', desc: '结合姿态下的分子张力能不过高，处于可达构象区', descEn: 'Ligand internal strain stays within thermally accessible bounds' },
  'protein-ligand_maximum_distance': { label: '未飘离受体表面', labelEn: 'Within Protein Reach', desc: '配体确实处于蛋白受体的有效接触距离范围内', descEn: 'Ligand lies within interactive contact distance of receptor' },
  minimum_distance_to_protein: { label: '与蛋白骨架无原子碰撞', labelEn: 'No Protein Steric Clash', desc: '配体与蛋白原子保持安全范德华间距，无穿模挤压', descEn: 'No severe van der Waals overlap against receptor atoms' },
  minimum_distance_to_organic_cofactors: { label: '与有机辅因子无碰撞', labelEn: 'No Organic Cofactor Clash', desc: '配体与口袋内血红素/FAD 等有机辅因子未发生空间穿模', descEn: 'No steric clash with heme, FAD, or NAD cofactors' },
  minimum_distance_to_inorganic_cofactors: { label: '与金属/无机辅因子无碰撞', labelEn: 'No Metal / Inorganic Clash', desc: '配体与铁硫簇或金属离子中心间距合理', descEn: 'Valid clearance relative to catalytic metals and clusters' },
  minimum_distance_to_waters: { label: '与保留结晶水无碰撞', labelEn: 'No Crystal Water Clash', desc: '配体与口袋保留水分子无空间冲突', descEn: 'No clash against conserved crystallographic water molecules' },
  volume_overlap_with_protein: { label: '蛋白体积排斥合法', labelEn: 'Protein Volume Overlap', desc: '配体未侵入蛋白原子电子云核心占有体积', descEn: 'Ligand excluded volume respects receptor electron envelope' },
  volume_overlap_with_organic_cofactors: { label: '有机辅因子体积排斥合法', labelEn: 'Organic Cofactor Volume Overlap', desc: '与有机辅因子无超限体积重叠', descEn: 'Within excluded volume limits vs. organic cofactors' },
  volume_overlap_with_inorganic_cofactors: { label: '金属辅因子体积排斥合法', labelEn: 'Inorganic Cofactor Volume Overlap', desc: '与无机辅因子无超限体积重叠', descEn: 'Within excluded volume limits vs. inorganic cofactors' },
  volume_overlap_with_waters: { label: '水分子体积排斥合法', labelEn: 'Water Volume Overlap', desc: '与保留水分子无超限体积重叠', descEn: 'Within excluded volume limits vs. conserved waters' },
};

export function posebustersCheckLabel(name: string, lang: 'zh' | 'en' = 'zh'): { label: string; desc: string } {
  const row = POSEBUSTERS_CHECK_MAP[name];
  if (!row) {
    return {
      label: name,
      desc: lang === 'en' ? 'PoseBusters stereochemical & physical validation metric' : 'PoseBusters 物理几何与化学合规检查项',
    };
  }
  return lang === 'en' ? { label: row.labelEn, desc: row.descEn } : { label: row.label, desc: row.desc };
}

export function modeNameLabel(mode: unknown, lang: 'zh' | 'en' = 'zh'): string {
  const m = String(mode ?? '').toLowerCase();
  if (lang === 'en') {
    const mapEn: Record<string, string> = {
      research: 'Research Precision Workflow',
      standard: 'Standard Mode (Single-Run Fast)',
      precise: 'Precise Mode (Enhanced Sampling + Opt.)',
      consensus: 'Consensus Mode (Vina + Vinardo)',
      crossval: 'AI Cross-Validation (GNINA/DiffDock + MD)',
      native_two_call: 'Dual-Site Joint Arbitration',
    };
    return mapEn[m] ?? String(mode ?? 'Not recorded');
  }
  const map: Record<string, string> = {
    research: '科研完整流程（微状态 + 重复采样 + 门控）',
    standard: '标准模式（单轮快速采样）',
    precise: '精确模式（增强采样 + 局部优化）',
    consensus: '共识模式（Vina + Vinardo 双打分评估）',
    crossval: 'AI 交叉验证模式（GNINA/DiffDock + MD）',
    native_two_call: '双位点联合优选模式',
  };
  return map[m] ?? String(mode ?? '未记录');
}

export function policyValueLabel(val: unknown, lang: 'zh' | 'en' = 'zh'): string {
  const raw = String(val ?? '').trim();
  if (lang === 'en') {
    const mapEn: Record<string, string> = {
      ready: 'Ready',
      prepared: 'Prepared',
      failed: 'Preparation Alert',
      remove_all: 'Strip bulk waters (default)',
      keep_all: 'Keep all waters',
      keep_binding_site: 'Keep pocket waters',
      keep_crystal_waters: 'Keep pocket crystal waters',
      keep_conserved: 'Retain conserved water bridges',
      retain_key: 'Retain key water bridges',
      retain_cofactors: 'Retain cofactors & metals',
      keep_metals_and_cofactors: 'Preserve metals & cofactors',
      auto_safe: 'Auto-preserve catalytic metals & cofactors',
      propka_ph: 'PROPKA3 pH-adaptive protonation',
      single_ph74: 'Standard pH 7.4 protonation state',
      high_trust: 'High Trust',
      moderate_trust: 'Moderate Trust',
      low_trust: 'Low Trust',
      reject: 'Review / Reject',
      compared_to_prepared_state_not_crystal_pose: 'Relaxation drift vs. prepared start (not crystal RMSD)',
      manual: 'Manual box coordinates',
      auto: 'Adaptive conservative policy',
      fpocket: 'fpocket geometric cavity scan',
      p2rank: 'P2Rank ML pocket prediction',
      consensus_pocket: 'Cross-validated consensus pocket',
      binding_site_residues: 'Defined by anchor residues',
      high: 'High Agreement',
      medium: 'Moderate Agreement',
      low: 'Low Agreement',
      pending: 'Pending',
      single_pose: 'Single-pose atomic analysis',
      single_pose_stored: 'Archived pose atomic analysis',
      cluster_consensus: 'Dominant cluster consensus',
    };
    return mapEn[raw] ?? localizeBackendPhrase(raw || 'Not recorded', 'en');
  }
  const map: Record<string, string> = {
    ready: '准备就绪',
    prepared: '已完成准备',
    failed: '准备异常',
    remove_all: '默认移除游离溶剂水',
    keep_all: '全部保留',
    keep_binding_site: '保留口袋附近结构水',
    keep_crystal_waters: '保留口袋结晶水',
    keep_conserved: '保守水桥保留策略',
    retain_key: '保守水桥保留策略',
    retain_cofactors: '保留辅因子与金属中心',
    keep_metals_and_cofactors: '自动保留金属与辅因子',
    auto_safe: '安全保留催化金属与辅因子',
    propka_ph: 'PropKa pH 自适应质子化',
    single_ph74: '单一 pH 7.4 标准质子态',
    high_trust: '高可信度',
    moderate_trust: '中等可信度',
    low_trust: '低可信度',
    reject: '建议驳回复核',
    compared_to_prepared_state_not_crystal_pose: '相对准备态起始坐标弛豫偏移（非实验晶体真值比较）',
    manual: '人工指定口袋中心与盒尺寸',
    auto: '保守策略自适应',
    fpocket: 'Fpocket 自动空腔识别',
    p2rank: 'P2Rank 智能结合位点预测',
    consensus_pocket: '多算法共识结合位点识别',
    binding_site_residues: '依据指定关键残基定位',
    high: '高一致性',
    medium: '中等一致性',
    low: '一致性较低',
    pending: '待计算',
    single_pose: '单构象原子级分析',
    single_pose_stored: '已归档构象原子级分析',
    cluster_consensus: '主导结构簇共识',
  };
  return map[raw] ?? (raw || '未记录');
}

export const EXPERIMENT_TERMS: Record<string, string> = {
  SPR: '表面等离子共振：实时测量分子结合',
  BLI: '生物膜干涉：免标记实时结合检测',
  MST: '微量热泳动：测量热泳迁移变化',
  ITC: '等温滴定量热：直接测定结合热力学（Kd、ΔH）',
  CD: '圆二色光谱：检测蛋白二级结构/折叠',
  DSF: '差示扫描荧光：热稳定性筛选',
  SEC: '尺寸排阻色谱：检测聚集与单分散性',
  DMSO: '二甲亚砜：常用助溶剂',
};

export const EXPERIMENT_TERMS_EN: Record<string, string> = {
  SPR: 'Surface Plasmon Resonance: real-time label-free Kd & kinetics',
  BLI: 'Bio-Layer Interferometry: real-time optical binding assay',
  MST: 'Microscale Thermophoresis: solution-phase affinity measurement',
  ITC: 'Isothermal Titration Calorimetry: direct thermodynamic ΔH and Kd',
  CD: 'Circular Dichroism: verifies WT vs. mutant protein folding',
  DSF: 'NanoDSF Thermal Shift: monitors folding stability upon mutation',
  SEC: 'Size-Exclusion Chromatography: verifies monodispersity',
  DMSO: 'Dimethyl sulfoxide: standard co-solvent control',
};

/**
 * 前端 API 客户端
 * 提供与后端 FastAPI 服务交互的所有函数和类型定义
 */

export const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || '/api';


// ==================== 类型定义 ====================

export interface DockingConfig {
  experimental_ph?: number;
  ph_tolerance?: number;
  research_question?: string;
  binding_evidence?: string;
  center_x: number;
  center_y: number;
  center_z: number;
  size_x: number;
  size_y: number;
  size_z: number;
  exhaustiveness: number;
  exhaustiveness_mode?: 'auto' | 'custom';  // 自动/自定义模式
  num_modes: number;
  num_modes_mode?: 'auto' | 'custom';  // 构象数量自动/自定义模式
  energy_range?: number;  // 新增：能量范围
  scoring_function?: string;
  cpu_threads?: number;
  // 配体准备与高级采样参数
  num_conformers?: number;
  docking_mode?: 'research' | 'standard' | 'precise' | 'crossval'; // 显式模式标识
  consensus_mode?: boolean;
  adaptive_box?: boolean;
  screening_mode?: 'fast' | 'standard' | 'precise';
  // 配体准备增强
  enumerate_tautomers?: boolean;  // 枚举互变异构体
  // 高级采样
  conformer_search_depth?: 'fast' | 'standard' | 'deep';  // 构象搜索强度
  seed?: number; // 随机种子
  num_replicates?: number; // 多轮重复对接
  flexible_docking?: 'auto' | 'rigid' | 'flexible' | boolean; // 柔性对接
  max_flex_residues?: number;
  constraints?: string[];     // 药效团约束
  heterogen_policy?: 'auto_safe' | 'remove_all' | 'preserve_all' | 'selected';
  keep_heterogens?: string[];
  // 口袋预测元数据
  pocket_predictor?: 'p2rank' | 'fpocket' | 'simple' | null;
  pocket_score?: number | null;
  // P2Rank 口袋置信度 (0-1)，区别于 score（P2Rank score 是 0-30 加权分）
  pocket_probability?: number | null;
  // 可选显式协议与选择器（科研预设自动绑定，用户无需手动填写）
  protocol_id?: string;
  selector_id?: string;
  declared_state_id?: string;
  // 显式位点意图（坐标不表达意图）
  site_policy?: 'auto' | 'user_selected';
  native_two_call?: boolean;  // 可选双盒自动位点（每口袋各一次采样）
  // 盒子来源追踪
  box_source?: 'manual' | 'fpocket' | 'p2rank' | 'pocketeer' | 'reference_ligand' | 'key_residues';
  water_policy?: string;
  selected_water_ids?: string[];
  receptor_model_id?: number;
  receptor_altloc_choices?: Record<string, string>;
  protonation_policy?: string;
  // === AgroDock 三档能力体系 ===
  tier?: 'fast' | 'standard' | 'pro';
  enable_protenix?: boolean;
}

export interface AgroAuditSummary {
  brand?: string;
  tier?: 'fast' | 'standard' | 'pro' | string;
  tier_name?: string;
  consensus_channel?: string | null;
  channel_label_zh?: string | null;
  consensus_reason?: string | null;
  pb_valid?: boolean | null;
  pb_passed_count?: number | null;
  pb_total_checks?: number | null;
  pb_failed_rules?: string[];
  trust_tier?: string | null;
  calibrated_confidence?: number | null;
  gate_pass?: boolean | null;
  agro_ciq?: number | null;
  agro_ciq_tier?: string | null;
  hard_blockers?: string[];
  warnings?: string[];
  microenv_flags?: {
    metal_heme?: boolean;
    water_bridge?: boolean;
    organic_cofactor?: boolean;
    membrane_tm?: boolean;
    covalent_nac_ready?: boolean;
    cyp_heme_som?: boolean;
    is_polyanionic_or_zwitterion?: boolean;
  };
  agro_trust_gate?: Record<string, any> | null;
}

export interface Pocket {
  pocket_id: number;
  center_x: number;
  center_y: number;
  center_z: number;
  size_x: number;
  size_y: number;
  size_z: number;
  volume?: number | null;
  score?: number;
  // P2Rank 置信度 (0-1)，区别于 score（P2Rank score 是 0-30 加权分）
  probability?: number;
  description?: string;
  predictor?: 'p2rank' | 'fpocket' | 'simple';
  method?: 'auto' | 'manual' | 'ligand';
  // 方案A：P2Rank 残基级证据（深度证据）
  residue_evidence?: {
    available: boolean;
    count: number;
    total_contact?: number;
    avg_probability?: number | null;
    residues?: { chain: string; label: number; name: string; probability: number }[];
  };
  // 方案A：双方法空间交叉验证
  cross_validation?: {
    status: 'dual_confirmed' | 'p2rank_only' | 'fpocket_only';
    nearest_fpocket_id?: number | null;
    nearest_p2rank_id?: number | null;
    center_distance?: number | null;
    note?: string;
  };
}

export interface UploadResponse {
  receptor_id: string;
  receptor_path: string;
  pockets: Pocket[];
  best_pocket: Pocket | null;
  pocket_method?: 'p2rank' | 'fpocket';
  pocket_warning?: string | null;
  pocket_warning_en?: string | null;
  // 权威化：upload 同时返回两种方法的预测结果，前端可切换
  p2rank_pockets?: Pocket[];
  fpocket_pockets?: Pocket[];
  methods_available?: string[];
  // 方案A：双方法交叉验证汇总
  cross_validation?: {
    dual_confirmed: number;
    p2rank_only: number;
    fpocket_only: number;
    best_pocket_id?: number | null;
    dist_threshold?: number;
  } | null;
  propka_analysis?: PropKaAnalysis | null;
}

// PropKa 质子化分析结果
export interface PropKaAnalysis {
  ph: number;
  residues: Record<string, {
    residue: string;
    chain: string;
    number: number;
    pka: number;
  }>;
  protonation_changes: Array<{
    residue: string;
    type: 'protonate' | 'deprotonate';
    reason: string;
  }>;
}

export interface StructureComplexProfile {
  schema_version?: string;
  structure_source_type: 'predicted_model' | 'experimental_or_uniform' | string;
  confidence_granularity?: string;
  plddt_scale?: string;
  global_mean_plddt?: number | null;
  pocket_mean_plddt?: number | null;
  pocket_confidence_tier?: string;
  low_plddt_pocket_residues?: string[];
  chain_ids?: string[];
  is_multichain_complex?: boolean;
  n_interface_residues?: number;
  contacted_chains?: string[];
  chain_contact_counts?: Record<string, number>;
  is_interfacial_pocket?: boolean;
  pocket_cofactors?: string[];
  preserved_pocket_waters_count?: number;
  has_metal_or_heme_cofactor?: boolean;
  complex_pocket_interpretation?: string;
}

export interface CrystalRelaxationReport {
  schema_version?: string;
  available?: boolean;
  relaxed?: boolean;
  method?: string;
  rigid_min_dist_A?: number | null;
  relaxed_min_dist_A?: number | null;
  clashes_resolved?: boolean;
  backbone_rmsd_A?: number;
  ligand_rmsd_drift_A?: number;
  recovered_interactions?: Array<{
    type: string;
    residue_id: string;
    distance?: number | null;
    contact_region?: string;
    induced_fit_recovered?: boolean;
  }>;
  recovered_residue_ids?: string[];
  n_recovered_polar_contacts?: number;
  interpretation?: string;
}

export interface CrystalInteractionQuality {
  buried_polar_total: number;
  buried_polar_satisfied: number;
  unsatisfied_buried_polar_count: number;
  repulsive_polar_pair_count?: number;
  satisfied_polar_fraction: number;
  specific_polar_contacts: number;
  potential_water_bridge_residues?: string[];
  water_mediated_satisfied_count?: number;
  metal_coordination_contacts?: number;
  crystal_quality_score: number;
  quality_tier: 'crystal_grade' | 'polar_satisfied_hydrophobic' | 'acceptable' | 'buried_polar_penalty' | 'unknown' | string;
}

export interface InteractionSummary {
  num_hbonds: number;
  num_hydrophobic: number;
  num_pi_pi: number;
  num_salt_bridges: number;
  num_halogen_bonds: number;
  description?: string;
  seed?: number;      // 随机种子
  variant?: string;   // 变体名称
  conformer?: number; // 构象编号
  replicate?: number; // 重复编号
  binding_residues?: {
    hydrogen_bond?: string[];
    hydrophobic?: string[];
    pi_stacking?: string[];
    salt_bridge?: string[];
    halogen_bond?: string[];
  };
  energy_decomposition?: {
    h_bond: number;
    hydrophobic: number;
    pi_stacking: number;
    salt_bridge: number;
    halogen: number;
    total: number;
  };
  details?: any;
  // ODDT RF-Score 相关字段
  rf_score_v1?: number;
  rf_score_v2?: number;
  rf_score_v3?: number;
  rf_score_avg?: number;
  // 重复采样统计
  replicate_stats?: {
    mean: number;
    std: number;
    ci_95_low: number;
    ci_95_high: number;
    count: number;
  };
  ligand_microstate?: {
    microstate_index?: number;
    protomer_index?: number;
    smiles?: string;
    protomer_smiles?: string | null;
    formal_charge?: number;
    source?: string;
    selection_policy?: string;
    candidate_protomer_count?: number;
    retained_protomer_count?: number;
    retained_microstate_count?: number;
    protonation_ambiguous?: boolean;
    state_space_truncated?: boolean;
    manual_review_reasons?: string[];
    population_rank_available?: boolean;
    raw_docking_scores_cross_charge_comparable?: boolean;
  };
  cluster_protomer_coverage?: number;
  cluster_microstate_coverage?: number;
  ligand_state_space_truncated?: boolean;
  final_rank?: number;
  pre_final_rank_mode?: number;
  pose_sha256?: string;
  is_recommended?: boolean;
  recommended_reason?: string;
  structure_complex_profile?: StructureComplexProfile;
  crystal_relaxation?: CrystalRelaxationReport;
  crystal_interaction_quality?: CrystalInteractionQuality;
}

export interface Pose {
  mode: number;
  affinity: number;
  dist_from_rmsd_lower?: number;
  dist_from_rmsd_upper?: number;
  rmsd_lb?: number;
  rmsd_ub?: number;
  reliability_score?: number;  // 采样置信度 (0-1)
  ai_score?: number;
  rf_score?: number;  // RF-SCORE (pKd)
  interaction_score?: number;
  interaction_summary?: string | InteractionSummary;
  sdf_content?: string;
  pdbqt_content?: string;
  composite_score?: number;  // 综合科学评分 (0-100)
    score_breakdown?: {  // 评分详情
      affinity_score?: number;
      interaction_score?: number;
      ml_score?: number;
      sampling_score?: number;
      geometry_score?: number;
      composite_score?: number;
      mode_type?: string;
      consensus_score?: number;
      score_level?: string;
    };
}


export interface DockingResult {
  task_id: string;
  status: 'pending' | 'processing' | 'completed' | 'failed' | 'queued' | 'cancelled';
  success: boolean;
  tier?: string;
  tier_name?: string;
  agro_audit?: AgroAuditSummary | null;
  openmm_ifd?: {
    executed?: boolean;
    available?: boolean;
    refined?: boolean;
    platform?: string | null;
    wall_s?: number | null;
    ligand_rmsd_drift_A?: number | null;
    sphere_radius_A?: number;
    simulation_ps?: number;
    reason?: string | null;
  } | null;
  tiered_engine_status?: Record<string, string>;
  best_affinity?: number;
  poses: Pose[];
  receptor_pdb?: string;
  receptor_structure_source?: 'prepared_receptor' | 'original_receptor_fallback';
  prepared_receptor_path?: string;
  receptor_pdb_content?: string;
  ligand_pdbqt?: string;
  ligand_sdf?: string;
  ligand_input?: string;
  ligand_is_smiles?: boolean;
  log_content?: string;
  error_message?: string;
  created_at: string;
  completed_at?: string;
  reliability_score?: number;
  reliability_level?: string;
  heuristic_quality_score?: number;
  reliability_is_calibrated_probability?: boolean;
  evidence_readiness?: {
    evidence_tier: 'high' | 'sufficient' | 'moderate' | 'exploratory' | 'robust_hypothesis' | 'mutation_candidate' | 'insufficient' | string;
    mutation_candidate_ready: boolean;
    experimentally_validated: boolean;
    is_calibrated_probability: boolean;
    four_layer_gate?: {
      physical_acceptable: boolean;
      pocket_supported: boolean;
      pose_supported: boolean;
      interaction_hypothesis_ready: boolean;
    };
    min_aux_rmsd_A?: number | null;
    supports: string[];
    blockers: string[];
    informational?: string[];
    interpretation: string;
  };
  research_bundle_available?: boolean;
  fast_pipeline_meta?: {
    n_boxes_searched?: number;
    pb_local_repaired?: boolean;
    use_cpu_two_stage?: boolean;
  };
  research_decision?: {
    decision_id: string; protocol_version: string;
    state: 'recommended_hypothesis' | 'competing_hypotheses' | 'indeterminate';
    delivery_status?: string;
    primary_candidate_id?: string | null;
    candidate_count: number; eligible_candidate_count: number;
    recommended_candidate_ids: string[]; competing_candidate_ids: string[];
    quality_advisory?: {
      level?: 'usable_screening' | 'caution_screening' | 'not_recommended' | string;
      label_zh?: string;
      actionable?: boolean;
    };
    cross_state_selection_status?: 'unresolved_without_population_weights' | 'single_or_population_ranked_state';
    chemical_state_hypotheses?: Array<{
      state_id: string; smiles?: string | null; formal_charge?: number | null;
      protomer_smiles?: string | null; representative_candidate_id: string;
      candidate_ids: string[]; population_rank_available: boolean;
      selection_scope: 'within_exact_ligand_state';
    }>;
    blockers: string[];
  };
  method_evidence?: {
    method: string; status: string; state_count: number;
    records: Array<{status: string; msa_mode: string; chemical_state_smiles: string;
      samples: number; candidates: Array<{model: string; physical_blockers: string[]}>}>;
  };
  mode_protocol?: Record<string, any>;
  receptor_preparation_manifest?: Record<string, any>;
  structure_complex_profile?: StructureComplexProfile;
  crystal_relaxation?: CrystalRelaxationReport;
  mutagenesis_plan?: {
    available: boolean;
    mutation_candidate_ready: boolean;
    advisory_mode?: 'fast_screening_hypothesis' | 'confirmed_two_call' | string;
    evidence_is_experimental: boolean;
    ddg_predicted: boolean;
    interpretation: string;
    n_reproducible_candidates?: number;
    n_induced_fit_recovered_candidates?: number;
    n_interface_bridge_candidates?: number;
    candidates: Array<{
      residue_id: string;
      chain: string;
      resname: string;
      resnr: number;
      insertion_code?: string;
      interaction_types: string[];
      pose_occupancy: number;
      sample_pose_frequency?: number;
      replicate_coverage: number;
      microstate_coverage: number;
      protomer_coverage: number;
      contact_scope?: 'sidechain' | 'backbone_only' | 'both' | string;
      sidechain_fraction?: number;
      min_distance?: number | null;
      passes_contact_reproducibility: boolean;
      priority_score: number;
      mutation_priority_score?: number;
      contact_role?: 'ligand_binding_only' | 'inter_subunit_bridge' | string;
      is_interface_residue?: boolean;
      interface_partner_chains?: string[];
      interface_partner_residues?: string[];
      residue_plddt?: number | null;
      plddt_tier?: string;
      induced_fit_recovered?: boolean;
      selection_source?: string;
      functional_motif_annotation?: string | null;
      resistance_hotspot_annotation?: string | null;
      in_silico_sensitivity_preview?: {
        expected_impact_tier: 'high_impact_anchor' | 'moderate_modulator' | 'steric_probe' | 'backbone_insensitive' | string;
        expected_impact_label: string;
        predicted_disrupted_contacts: number;
        disrupted_specific_polar_count: number;
        sidechain_dependency_score: number;
        primary_mutation_probe?: string | null;
        rationale: string;
      } | null;
      recommended_mutations: Array<{
        mutation: string;
        category?: string;
        purpose: string;
        priority_rank?: number;
        interface_safe?: boolean;
      }>;
      cautions: string[];
    }>;
    backbone_only_contacts?: Array<{
      residue_id: string;
      interaction_types: string[];
      pose_occupancy: number;
      note: string;
    }>;
    negative_control_candidates?: Array<{
      residue_id: string;
      chain: string;
      resname: string;
      resnr: number;
      insertion_code?: string;
      min_distance_angstrom: number;
      control_type: string;
      control_label: string;
      recommended_mutations: Array<{ mutation: string; category?: string; purpose: string }>;
    }>;
    controls: string[];
  };
  final_pose_identity?: {
    available: boolean;
    top1_final_rank?: number | null;
    top1_pose_sha256?: string | null;
    top1_pre_final_rank_mode?: number | null;
    display_poses_synchronized?: boolean;
    display_pose_count?: number;
  };
  issues?: string[];
  pocket?: Pocket; // Grid Box 配置信息
  adaptive_box_info?: {
    enabled: boolean;
    strategy?: 'increase_only' | 'bidirectional';
    original: { size_x: number; size_y: number; size_z: number };
    calculated: { size_x: number; size_y: number; size_z: number };
    final?: { size_x: number; size_y: number; size_z: number };
  };
  _comparison?: ComparisonResult; // Client-side cache for comparison result
  docking_config?: {
    exhaustiveness?: number;
    num_modes?: number;
    scoring_function?: string;
    cpu_threads?: number;
    num_conformers?: number;
    num_replicates?: number;  // 三轮对接的重复次数
    consensus_mode?: boolean;  // 共识对接模式
    adaptive_box?: boolean;
    center_x?: number;
    center_y?: number;
    center_z?: number;
    size_x?: number;
    size_y?: number;
    size_z?: number;
    cpu_model?: string;
    energy_range?: number;
    seed?: number;
    flexible_sidechains?: string[];
    flexible_docking?: 'auto' | 'rigid' | 'flexible';
    enumerate_tautomers?: boolean;
    conformer_search_depth?: 'fast' | 'standard' | 'deep';
    screening_mode?: 'fast' | 'standard' | 'precise';
    // === AG 升级元数据 ===
    docking_mode?: 'research' | 'standard' | 'precise' | 'crossval';
    box_source?: string;
    water_policy?: string;
    heterogen_policy?: string;
    keep_heterogens?: string[];
    pocket_predictor?: string;
    pocket_score?: number;
    protonation_policy?: string;
  };
  propka_analysis?: PropKaAnalysis; // PROPKA 质子化分析结果
  p4_analysis?: P4Analysis;
  experimental_guidance?: ExperimentalGuidance;
  similar_compounds_analysis?: SimilarCompoundsAnalysis; // 相似化合物分析
  flexibility_report?: FlexibilityReport; // 柔性判定报告
  cross_validation?: CrossValidationData; // DiffDock 交叉验证
  mode_analysis?: ModeAnalysis; // 模式专属分析
  // 科学分析增强数据
  structured_confidence?: Record<string, any>;
  experiment_hypotheses?: Record<string, any>;
  qc_report?: Record<string, any>;
  water_handling?: Record<string, any>;
  consensus_evidence?: Record<string, any>;
  // === P0/P1 升级 ===
  pose_diversity?: Record<string, any>;
  entropy_correction?: Record<string, any>;
  protonation_analysis?: Record<string, any>;
  pdbqt_validation?: Record<string, any>;
  interaction_fingerprint?: Record<string, any>;
  // === Deep Evaluation 升级 ===
  design_report?: Record<string, any>;
  druggability?: Record<string, any>;
  design_analysis?: Record<string, any>; // 药物设计报告（类药性 + 化学优化建议）
  qc_analysis?: Record<string, any>; // P6 对接质量检查
  ligand_exposure?: Record<string, any>;
  // === MM-GBSA 结合自由能精化 ===
  mmgbsa?: Record<string, any>;
  // === 逐残基能量分解 ===
  energy_decomposition?: Record<string, any>;
  // === 受体优化信息 ===
  receptor_optimization?: Record<string, any>;
  // === 药效团模型 ===
  pharmacophore?: Record<string, any>;
  // === 互变异构体分析 ===
  tautomer_analysis?: Record<string, any>;
  // === ADMETlab 3.0 ML 预测 ===
  admet_prediction?: Record<string, any>;
  // === Protein Crystallization Advisor ===
  crystallization_advice?: Record<string, any>;
  // === MD 稳定性验证（AI 交叉验证物理判据） ===
  md_stability_validation?: any;
  // === 回退警告: 透明标记所有降级情况 ===
  fallback_warnings?: string[];
  // === 多口袋对比对接摘要 ===
  multi_pocket_summary?: {
    enabled?: boolean;
    mode?: string;
    formal_decision?: {
      primary_candidate_id?: string | null;
      alternate_candidate_id?: string | null;
    };
    calls?: Array<{ pocket_id: string; failure_reason?: string | null }>;
    bundle_status?: 'available' | 'pending' | 'retryable' | 'unavailable';
    best_pocket_id?: number | null;
    pockets: {
      pocket_id: number | string;
      pocket_label?: string;
      pocket_score?: number | null;
      center_x?: number;
      center_y?: number;
      center_z?: number;
      best_affinity?: number | null;
      best_composite?: number | null;
      num_poses?: number;
      success?: boolean;
      // 科学化最优判定（口袋综合推荐评分）
      pocket_recommend_score?: number;
      recommendation_label?: '推荐' | '谨慎' | '不推荐';
      convergence?: number;         // 口袋内采样收敛性 (0-100)
      box_warning?: string | null;  // 盒子校验警告
      pocket_rank?: number;         // 推荐排序
    }[];
  } | null;
}

// DiffDock cross-validation result schema
export interface CrossValidationPoseData {
  vina_affinity: number;
  vina_pose_index: number;
  diffdock_confidence: number | null;
  diffdock_rank: number | null;
  cross_rmsd: number | null;
  consensus_level: 'high' | 'medium' | 'low' | 'no_match' | 'not_validated' | 'unknown';
  combined_score: number;
  wet_lab_confidence: string;
}

export interface CrossValidationData {
  success: boolean;
  method: string;
  overall_consensus: 'high' | 'medium' | 'low' | 'no_overlap' | 'not_validated' | 'unknown';
  best_consensus_rmsd: number | null;
  summary: string;
  wet_lab_recommendation: string;
  poses: CrossValidationPoseData[];
}

// 模式专属分析数据类型
export interface ModeAnalysisItem {
  label: string;
  value: string;
  type: 'text' | 'metric' | 'badge' | 'progress';
  quality?: 'excellent' | 'good' | 'moderate' | 'weak';
  badge_color?: string;
  progress?: number;
}

export interface ModeAnalysisSection {
  title: string;
  icon: string;
  items: ModeAnalysisItem[];
  note?: string;
}

export interface ModeAnalysis {
  mode_type: 'standard' | 'precise' | 'crossval';
  mode_label: string;
  analysis_depth: 'basic' | 'enhanced' | 'comprehensive';
  sections: ModeAnalysisSection[];
  dual_engine_consistency?: Record<string, any>;
  convergence_analysis?: Record<string, any>;
  ai_comparison?: Record<string, any>;
  site_recommendation?: Record<string, any>;
}

// 柔性对接分析报告类型
export interface FlexibilityReport {
  score: number;
  recommendation: 'rigid' | 'flexible';
  reason: string;
  indicators: Record<string, any>;
  flexible_residues: FlexibleResidue[];
}

export interface FlexibleResidue {
  id: string;
  chain: string;
  resid: number;
  resname: string;
  b_factor: number;
  dist: number;
  priority: number;
}

// 相似化合物分析结果类型
export interface SimilarCompound {
  compound_id: string;
  name: string;
  smiles: string;
  similarity: number;
  mw?: number;
  clogp?: number;
  hba?: number;
  hbd?: number;
  tpsa?: number;
  qed_score?: number;
  library_id?: string;
  source_file?: string;
  binding_prediction?: '高' | '中' | '低';
  prediction_rationale?: string;
}

export interface SimilarCompoundsAnalysis {
  query_smiles: string;
  total_compounds_searched: number;
  similar_compounds: SimilarCompound[];
  analysis_summary?: string;
  top_recommendation?: string;
}

export interface P4Analysis {
  binding_modes: Array<{
    mode_id: string;
    pose_count: number;
    pose_indices: number[];
    representative_pose: number;
    contact_residues: string[];
    description: string;
  }>;
  sar_hints: Array<{
    position: string;
    residue: string;
    suggestion: string;
    priority: string;
    ligand_atom_indices?: number[];
    color?: string;
  }>;
  sar_svg?: string;
}

export interface ExperimentalGuidance {
  predicted_kd: string;
  affinity_kcal: number;
  methods: Array<{
    method: string;
    suitability: string;
    parameters: Record<string, string>;
    notes?: string;
    reason?: string;
  }>;
}

// ChEMBL / 知识库类型
export interface TargetKnowledgeResponse {
  status: 'success' | 'not_found' | 'no_data' | 'no_valid_values' | 'error';
  target_chembl_id?: string;
  count?: number;
  ligand_count?: number;
  min_activity_nm?: number;
  median_activity_nm?: number;
  median_pchembl?: number;
  avg_mw?: number;
  top_ligands?: Array<{
    molecule_chembl_id: string;
    standard_type: string;
    standard_value: number;
    standard_units: string;
    ligand_efficiency?: number;
    smile?: string;
  }>;
  ligands?: Array<{
    chembl_id: string;
    max_value: number;
    mw: number;
    logp: number;
  }>;
  message?: string;
}

/**
 * 获取靶点已知配体信息 (ChEMBL)
 */
export async function getTargetKnowledge(uniprotId: string): Promise<TargetKnowledgeResponse> {
  const response = await fetch(`${API_BASE_URL}/knowledge/target_ligands?uniprot_id=${encodeURIComponent(uniprotId)}`);
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'ChEMBL 查询失败' }));
    throw new Error(error.detail || 'ChEMBL 查询失败');
  }
  return response.json();
}

// 自动序列比对与活性数据查询
export interface ProteinMatchInfo {
  uniprot_id: string;
  protein_name: string;
  organism: string;
  sequence_identity: number;  // 0-100%
  chembl_target_id?: string;
}

export interface LigandActivityData {
  median_pchembl?: number;
  avg_mw?: number;
  ligand_count: number;
  ligands: Array<{
    chembl_id: string;
    max_value: number;
    mw: number;
    logp: number;
  }>;
}

export interface AutoLookupResult {
  match_type: "exact" | "similar" | "none";
  match_info?: ProteinMatchInfo;
  ligand_activity?: LigandActivityData;
  fallback_protein?: ProteinMatchInfo;
  error_message?: string;
  from_cache?: boolean;  // 标记是否来自缓存
}

/**
 * 根据受体 PDB 内容自动查询蛋白信息和配体活性数据
 * @param receptorPdbContent PDB文件内容
 * @param chainId 链ID（可选）
 * @param taskId 任务ID，用于缓存（可选）
 * @param forceRefresh 强制刷新，忽略缓存（可选）
 */
export async function autoLookupKnowledge(
  receptorPdbContent: string,
  chainId?: string,
  taskId?: string,
  forceRefresh: boolean = false
): Promise<AutoLookupResult> {
  const response = await fetch(`${API_BASE_URL}/knowledge/auto-lookup`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      receptor_pdb_content: receptorPdbContent,
      chain_id: chainId,
      task_id: taskId,
      force_refresh: forceRefresh
    })
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'Auto lookup failed' }));
    throw new Error(error.detail || 'Auto lookup failed');
  }

  return response.json();
}




export interface TaskInfo {
  task_id: string;
  task_name?: string;
  status: 'pending' | 'processing' | 'completed' | 'failed' | 'queued' | 'cancelled';
  created_at: string;
  completed_at?: string;
  success?: boolean;
  error_message?: string;
}

export interface ComparisonResult {
  task_ids: string[];
  summary: string;
  detailed_comparison: {
    affinity_comparison?: {
      best_task_id: string;
      worst_task_id: string;
      affinity_range: [number, number];
    };
    reliability_comparison?: {
      best_task_id: string;
      worst_task_id: string;
      reliability_range: [number, number];
    };
    config_differences?: Array<{
      parameter: string;
      values: Record<string, any>;
    }>;
  };
}

// ==================== 虚拟筛选相关类型 ====================

export interface ScreeningProgress {
  total_compounds?: number;
  processed_compounds?: number;
  successful_compounds?: number;
  failed_compounds?: number;
}

export interface ScreeningTaskInfo {
  task_id: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  created_at: string;
  completed_at?: string;
  success?: boolean;
  error_message?: string;
  receptor_path?: string;
  library_source?: string;
  library_path?: string;
  library_id?: string;
  screening_progress?: ScreeningProgress;
  results_file?: string;
}

export interface ScreeningResultItem {
  ligand_index: number;
  ligand_name?: string;
  best_affinity?: number;
  num_poses?: number;
  overall_score?: number;
  ranking_tier?: 'excellent' | 'good' | 'moderate' | 'poor';
  success: boolean;
  error_message?: string;
}

export interface ScreeningResult {
  task_id: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  created_at: string;
  completed_at?: string;
  success?: boolean;
  error_message?: string;
  screening_progress?: ScreeningProgress;
  results: ScreeningResultItem[];
  results_file?: string;
}

// ==================== 配体库相关类型 ====================

export interface LibraryRecord {
  library_id: string;
  display_name?: string;
  num_molecules?: number;
  created_at?: string;
  source?: string;
  description?: string;
  [key: string]: any; // 允许其他字段
}

export interface LibraryRecordsResponse {
  libraries: LibraryRecord[];
  total_libraries: number;
  total_molecules: number;
}

export interface CompoundRecord {
  compound_id: string;
  library_id?: string;
  source_file?: string;
  name?: string;
  canonical_smiles?: string;
  inchi_key?: string;
  scaffold_smiles?: string;
  mw?: number;
  clogp?: number;
  hba?: number;
  hbd?: number;
  rotatable_bonds?: number;
  tpsa?: number;
  cas_number?: string;
  is_favorite?: boolean;
  annotation_level?: number;
  annotation_score?: number;
  [key: string]: any;
}

export interface CompoundsResponse {
  compounds: CompoundRecord[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface FilterPresetsResponse {
  presets: Array<{
    name: string;
    description: string;
    filters: Record<string, any>;
  }>;
}

// ==================== P2Rank API ====================

export interface P2RankStatus {
  available: boolean;
  java_available: boolean;
  java_version: string | null;
  p2rank_installed: boolean;
  message: string;
}

export interface P2RankInitResult extends P2RankStatus {
  success: boolean;
  actions_taken: string[];
}

/**
 * 获取 P2Rank 状态
 */
export async function getP2RankStatus(): Promise<P2RankStatus> {
  const response = await fetch(`${API_BASE_URL}/p2rank-status`);
  if (!response.ok) {
    throw new Error('获取 P2Rank 状态失败');
  }
  return response.json();
}

/**
 * 初始化 P2Rank（自动下载安装）
 */
export async function initP2Rank(): Promise<P2RankInitResult> {
  const response = await fetch(`${API_BASE_URL}/p2rank-init`, {
    method: 'POST',
  });
  if (!response.ok) {
    throw new Error('初始化 P2Rank 失败');
  }
  return response.json();
}

/**
 * 使用 P2Rank 检测口袋（按需调用）
 */
export async function detectPocketsP2Rank(receptorPath: string): Promise<{
  pockets: Pocket[];
  best_pocket: Pocket | null;
  pocket_method: 'p2rank';
  pocket_warning: string | null;
}> {
  const formData = new FormData();
  formData.append('receptor_path', receptorPath);

  const response = await fetch(`${API_BASE_URL}/p2rank-detect`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'P2Rank 检测失败' }));
    throw new Error(error.detail || 'P2Rank 检测失败');
  }
  return response.json();
}

// ==================== API 函数 ====================

/**
 * 上传受体和配体文件，分析活性口袋
 */
export async function uploadFiles(
  receptorFile: File,
  ligandFile?: File | null,
  pocketMethod?: 'fpocket' | 'p2rank'
): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append('receptor_file', receptorFile);
  if (ligandFile) {
    formData.append('ligand_file', ligandFile);
  }
  if (pocketMethod) {
    formData.append('pocket_method', pocketMethod);
  }

  const response = await fetch(`${API_BASE_URL}/upload`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '上传失败' }));
    throw new Error(error.detail || '上传失败');
  }

  return response.json();
}

export interface PreEvaluationResponse {
  ligand_features: Record<string, any>;
  receptor_features: Record<string, any>;
  recommended_mode: 'research' | 'standard' | 'precise' | 'crossval';
  reason: string;
  reason_en?: string | null;
}

/**
 * 预评估分子特征体系并推荐对接模式
 */
export async function preEvaluateDocking(
  receptorFile: File,
  ligandFile?: File | null,
  ligandSmiles?: string
): Promise<PreEvaluationResponse> {
  const formData = new FormData();
  if (receptorFile) {
    formData.append('receptor_file', receptorFile);
  }
  if (ligandFile) {
    formData.append('ligand_file', ligandFile);
  }
  if (ligandSmiles) {
    formData.append('ligand_smiles', ligandSmiles);
  }

  const response = await fetch(`${API_BASE_URL}/pre-evaluate`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '预评估失败' }));
    throw new Error(error.detail || '预评估失败');
  }

  return response.json();
}

/**
 * 运行分子对接
 */
export async function runDocking(
  params: {
    receptor_path: string;
    ligandFile: File | null;
    ligandSmiles?: string;
    ligandIsSmiles: boolean;
    existingTaskId?: string;
    taskName?: string;
    multiPockets?: Pocket[];  // 多口袋对比：勾选多个口袋分别对接并对比
    // 可选残基位点线索（链:残基[:插入码]）；后端按 AABB 解析盒并回传来源
    siteClue?: { residues: string[]; note?: string; sourceCategory?: string };
  },
  config: DockingConfig
): Promise<{ task_id: string; status: string; success: boolean; best_affinity: number | null; created_at: string; completed_at: string | null }> {
  const formData = new FormData();
  formData.append('receptor_path', params.receptor_path);
  if (params.taskName) formData.append('task_name', params.taskName);

  if (params.ligandIsSmiles && params.ligandSmiles) {
    formData.append('ligand_input', params.ligandSmiles);
    formData.append('ligand_is_smiles', 'true');
  } else if (params.ligandFile) {
    formData.append('ligand_file', params.ligandFile);
    formData.append('ligand_is_smiles', 'false');
  } else {
    throw new Error('必须提供配体文件或 SMILES');
  }

  if (params.existingTaskId) {
    formData.append('task_id', params.existingTaskId);
  }

  // Grid Box 配置
  formData.append('center_x', config.center_x.toString());
  formData.append('center_y', config.center_y.toString());
  formData.append('center_z', config.center_z.toString());
  formData.append('size_x', config.size_x.toString());
  formData.append('size_y', config.size_y.toString());
  formData.append('size_z', config.size_z.toString());
  formData.append('exhaustiveness', config.exhaustiveness.toString());
  if (config.exhaustiveness_mode) {
    formData.append('exhaustiveness_mode', config.exhaustiveness_mode);
  }
  formData.append('num_modes', config.num_modes.toString());

  if (config.scoring_function) {
    formData.append('scoring_function', config.scoring_function);
  }
  if (config.cpu_threads !== undefined) {
    formData.append('cpu_threads', config.cpu_threads.toString());
  }

  // 配体准备与高级采样参数
  if (config.num_conformers !== undefined) {
    formData.append('num_conformers', config.num_conformers.toString());
  }
  if (config.consensus_mode !== undefined) {
    formData.append('consensus_mode', config.consensus_mode.toString());
  }
  if (config.adaptive_box !== undefined) {
    formData.append('adaptive_box', config.adaptive_box.toString());
  }
  if (config.num_replicates !== undefined) {
    formData.append('num_replicates', config.num_replicates.toString());
  }
  if (config.enumerate_tautomers !== undefined) {
    formData.append('enumerate_tautomers', config.enumerate_tautomers.toString());
  }
  // seed：所有模式统一传递固定种子（默认42），保证实验可复现。
  // 关键修复：此前精确/AI 模式不传 seed → 后端 GNINA 完全随机采样 → 同一任务
  // 重跑结果不同、无法复现（违反科学严谨性）。多轮统计的“轮次间多样性”由后端
  // 用“基础种子+轮次偏移”(seed + rep_idx*1337) 实现，无需牺牲整体可复现性。
  const seedValue = config.seed ?? 42;
  formData.append('seed', seedValue.toString());
  if (config.energy_range !== undefined) {
    formData.append('energy_range', config.energy_range.toString());
  }
  if (config.screening_mode) {
    formData.append('screening_mode', config.screening_mode);
  }
  if (config.pocket_predictor) {
    formData.append('pocket_predictor', config.pocket_predictor);
  }
  if (config.pocket_score !== undefined && config.pocket_score !== null) {
    formData.append('pocket_score', config.pocket_score.toString());
  }
  if (config.pocket_probability !== undefined && config.pocket_probability !== null) {
    formData.append('pocket_probability', config.pocket_probability.toString());
  }
  if (config.flexible_docking !== undefined) {
    formData.append('flexible_docking', typeof config.flexible_docking === 'boolean'
      ? (config.flexible_docking ? 'flexible' : 'rigid') : config.flexible_docking);
  }
  if (config.max_flex_residues !== undefined) {
    formData.append('max_flex_residues', config.max_flex_residues.toString());
  }
  if (config.constraints && config.constraints.length > 0) {
    formData.append('constraints', JSON.stringify(config.constraints));
  }

  // 残基位点线索提交（后端 422 校验）
  if (params.siteClue && params.siteClue.residues && params.siteClue.residues.length > 0) {
    formData.append('site_clue_residues', JSON.stringify(params.siteClue.residues));
    formData.append('site_clue_note', params.siteClue.note ?? '');
    formData.append('site_clue_source_category', params.siteClue.sourceCategory ?? 'user_declared');
  }

  // 显式对接模式（前端模式名称 -> 后端枚举值）
  const modeMap: Record<string, string> = { research: 'research', standard: 'standard', precise: 'precise', crossval: 'crossval' };
  const backendMode = modeMap[config.docking_mode || 'research'] || 'research';
  formData.append('docking_mode', backendMode);
  // 科研模式预设绑定标准协议与自动选择器（服务端同样具备默认回退绑定）
  const RESEARCH_PRESET = { protocol_id: 'research-prepared-v3', selector_id: 'auto' } as const;
  if (backendMode === 'research') {
    formData.append('protocol_id', config.protocol_id ?? RESEARCH_PRESET.protocol_id);
    formData.append('selector_id', config.selector_id ?? RESEARCH_PRESET.selector_id);
  } else if (config.protocol_id) {
    formData.append('protocol_id', config.protocol_id);
    if (config.selector_id) formData.append('selector_id', config.selector_id);
  }
  formData.append('experimental_ph', String(config.experimental_ph ?? 7.4));
  formData.append('ph_tolerance', String(config.ph_tolerance ?? 0.2));
  formData.append('research_question', config.research_question ?? 'binding_mode');
  formData.append('binding_evidence', config.binding_evidence ?? 'unknown');
  const declaredState = config.declared_state_id?.trim();
  if (declaredState) formData.append('declared_state_id', declaredState);

  // 盒子来源：box_source=p2rank 时由服务端从实际输入受体解析口袋中心与尺寸
  if (config.box_source) {
    formData.append('box_source', config.box_source);
  }
  // 显式位点意图（auto=服务端解析 Top1；user_selected=用户指定，坐标不隐式推断意图）
  formData.append('site_policy', config.site_policy ?? 'auto');
  // 双盒自动位点可选开关 - 勾选后服务端解析 top-2 口袋并分别采样
  if (config.native_two_call) {
    formData.append('native_two_call', 'true');
  }
  if (config.water_policy) {
    formData.append('water_policy', config.water_policy);
  }
  if (config.selected_water_ids?.length) {
    formData.append('selected_water_ids', JSON.stringify(config.selected_water_ids));
  }
  if (config.receptor_model_id != null) formData.append('receptor_model_id', String(config.receptor_model_id));
  if (config.receptor_altloc_choices) formData.append('receptor_altloc_choices', JSON.stringify(config.receptor_altloc_choices));
  if (config.heterogen_policy) {
    formData.append('heterogen_policy', config.heterogen_policy);
  }
  if (config.keep_heterogens && config.keep_heterogens.length > 0) {
    formData.append('keep_heterogens', JSON.stringify(config.keep_heterogens));
  }
  if (config.protonation_policy) {
    formData.append('protonation_policy', config.protonation_policy);
  }
  if (config.tier) {
    formData.append('tier', config.tier);
  }
  if (config.enable_protenix !== undefined) {
    formData.append('enable_protenix', config.enable_protenix ? 'true' : 'false');
  }

  // 多口袋对比对接：传入口袋列表（含坐标/尺寸/score），后端对每个口袋分别对接并合并
  if (params.multiPockets && params.multiPockets.length >= 1) {
    formData.append('multi_pockets', JSON.stringify(params.multiPockets.map(p => ({
      id: p.pocket_id,
      label: p.description || `Pocket ${p.pocket_id}`,
      center_x: p.center_x,
      center_y: p.center_y,
      center_z: p.center_z,
      size_x: p.size_x,
      size_y: p.size_y,
      size_z: p.size_z,
      score: p.score,
      probability: p.probability,
      predictor: p.predictor,
    }))));
  }

  const response = await fetch(`${API_BASE_URL}/run-docking`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '对接执行失败' }));
    throw new Error(error.detail || '对接执行失败');
  }

  return response.json();
}

/**
 * 多源集成对接：GNINA(注册盒) + DiffDock(全受体) [+ Interformer(7Å 参考壳层)]
 *
 * 选择规则为 WP8 验证过的确定性管线：无参考物理过滤 (PoseBusters 0.3.1 redock)
 * + 跨引擎共识排序。参考配体坐标仅用于构造引擎位点条件，绝不参与打分或排序。
 * 开发集实测 top1 联合成功 0.722（引擎原生排序 0.389）。
 */
export async function runEnsembleDocking(params: {
  receptor_path: string;
  ligandSmiles: string;
  engines?: string[];
  referenceLigandPath?: string;
  pdbId?: string;
  box?: { center_x: number; center_y: number; center_z: number;
          size_x: number; size_y: number; size_z: number };
  gninaRuns?: number;
  diffdockSamples?: number;
  experimentalPh?: number;
  taskName?: string;
  existingTaskId?: string;
}): Promise<{ task_id: string; status: string; success: boolean | null;
              engines: string[]; result_directory: string }> {
  const formData = new FormData();
  formData.append('receptor_path', params.receptor_path);
  formData.append('ligand_input', params.ligandSmiles);
  formData.append('ligand_is_smiles', 'true');
  if (params.engines?.length) formData.append('engines', params.engines.join(','));
  if (params.referenceLigandPath) formData.append('reference_ligand_path', params.referenceLigandPath);
  if (params.pdbId) formData.append('pdb_id', params.pdbId);
  if (params.box) {
    for (const key of ['center_x', 'center_y', 'center_z', 'size_x', 'size_y', 'size_z'] as const) {
      formData.append(key, params.box[key].toString());
    }
  }
  if (params.gninaRuns !== undefined) formData.append('gnina_runs', params.gninaRuns.toString());
  if (params.diffdockSamples !== undefined) {
    formData.append('diffdock_samples', params.diffdockSamples.toString());
  }
  if (params.experimentalPh !== undefined) {
    formData.append('experimental_ph', params.experimentalPh.toString());
  }
  if (params.taskName) formData.append('task_name', params.taskName);
  if (params.existingTaskId) formData.append('task_id', params.existingTaskId);

  const response = await fetch(`${API_BASE_URL}/run-ensemble-docking`, {
    method: 'POST',
    body: formData,
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '集成对接执行失败' }));
    throw new Error(error.detail || '集成对接执行失败');
  }
  return response.json();
}

/**
 * 获取集成对接决策产物（含推荐姿势、竞争假设与物理拒绝账本）。
 */
export async function getEnsembleDecision(taskId: string): Promise<{
  task_id: string;
  status: string;
  success?: boolean | null;
  error_message?: string | null;
  ensemble_stage?: string | null;
  decision: any | null;
  summary?: any | null;
  artifact_path?: string | null;
  artifact?: any | null;
}> {
  const response = await fetch(`${API_BASE_URL}/ensemble-decision/${taskId}`);
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取集成决策失败' }));
    throw new Error(error.detail || '获取集成决策失败');
  }
  return response.json();
}

/**
 * 获取对接结果
 */
export async function getResults(taskId: string): Promise<DockingResult> {
  const response = await fetch(`${API_BASE_URL}/results/${taskId}`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取结果失败' }));
    throw new Error(error.detail || '获取结果失败');
  }

  return response.json();
}

/**
 * 获取所有对接任务列表
 */
export async function getTasks(): Promise<TaskInfo[]> {
  const response = await fetch(`${API_BASE_URL}/tasks`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取任务列表失败' }));
    throw new Error(error.detail || '获取任务列表失败');
  }

  return response.json();
}

/**
 * 比较多个对接任务的结果
 */
export async function compareDockingTasks(taskIds: string[]): Promise<ComparisonResult> {
  const response = await fetch(`${API_BASE_URL}/compare`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(taskIds),
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '比较失败' }));
    throw new Error(error.detail || '比较失败');
  }

  return response.json();
}

/**
 * 删除任务
 */
export async function deleteTask(taskId: string): Promise<{ success: boolean; message: string; task_id: string }> {
  const response = await fetch(`${API_BASE_URL}/tasks/${taskId}`, {
    method: 'DELETE',
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '删除任务失败' }));
    throw new Error(error.detail || '删除任务失败');
  }

  return response.json();
}

// ==================== 虚拟筛选相关 API 函数 ====================

/**
 * 获取所有虚拟筛选任务列表
 */
export async function getScreeningTasks(): Promise<ScreeningTaskInfo[]> {
  const response = await fetch(`${API_BASE_URL}/screening-tasks`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取虚拟筛选任务列表失败' }));
    throw new Error(error.detail || '获取虚拟筛选任务列表失败');
  }

  return response.json();
}

/**
 * 获取虚拟筛选结果
 */
export async function getScreeningResults(taskId: string): Promise<ScreeningResult> {
  const response = await fetch(`${API_BASE_URL}/screening/${taskId}`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取虚拟筛选结果失败' }));
    throw new Error(error.detail || '获取虚拟筛选结果失败');
  }

  return response.json();
}

/**
 * 删除虚拟筛选任务
 * 注意：后端使用同一个删除端点，这里提供一个别名以便于使用
 */
export async function deleteScreeningTask(taskId: string): Promise<{ success: boolean; message: string; task_id: string }> {
  return deleteTask(taskId);
}

/**
 * 下载虚拟筛选结果 (ZIP)
 */
export async function downloadScreeningResults(taskId: string): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/screening/${taskId}/download`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '下载结果失败' }));
    throw new Error(error.detail || '下载结果失败');
  }

  // 处理文件下载
  const blob = await response.blob();
  const url = window.URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `screening_results_${taskId}.zip`;
  document.body.appendChild(a);
  a.click();
  window.URL.revokeObjectURL(url);
  document.body.removeChild(a);
}

/**
 * 下载虚拟筛选分析报告 (HTML/PDF)
 */
export async function downloadScreeningReport(taskId: string, format: 'html' | 'pdf'): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/screening/${taskId}/report?format=${format}`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '下载报告失败' }));
    throw new Error(error.detail || '下载报告失败');
  }

  const blob = await response.blob();
  const url = window.URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `screening_report_${taskId}.${format}`;
  document.body.appendChild(a);
  a.click();
  window.URL.revokeObjectURL(url);
  document.body.removeChild(a);
}

/**
 * 从虚拟筛选结果创建新配体库
 */
export interface CreateLibraryFromScreeningRequest {
  library_name: string;
  affinity_threshold?: number;
  selected_ids?: string[];
}

export interface CreateLibraryFromScreeningResponse {
  success: boolean;
  library_id: string;
  library_name: string;
  compound_count: number;
  sdf_path: string;
  message: string;
}

export async function createLibraryFromScreening(
  taskId: string,
  request: CreateLibraryFromScreeningRequest
): Promise<CreateLibraryFromScreeningResponse> {
  const response = await fetch(`${API_BASE_URL}/screening/${taskId}/create-library`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request),
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '创建配体库失败' }));
    throw new Error(error.detail || '创建配体库失败');
  }

  return response.json();
}

// ==================== 虚拟筛选统计分析 API (Upgrade 6) ====================

/** 亲和力统计 */
export interface AffinityStats {
  best: number | null;
  worst: number | null;
  mean: number | null;
  std: number | null;
  median: number | null;
  q25: number | null;
  q75: number | null;
}

/** 排名层级统计 */
export interface RankingTiers {
  excellent: number;
  good: number;
  moderate: number;
  weak: number;
}

/** 统计摘要 */
export interface ScreeningStatsSummary {
  total_compounds: number;
  successful_dockings: number;
  failed_dockings: number;
  success_rate: number;
  affinity_stats: AffinityStats;
  ranking_tiers: RankingTiers;
  ranking_tiers_percent: Record<string, number>;
}

/** 富集指标 */
export interface EnrichmentMetrics {
  total_compounds: number;
  score_distribution?: {
    min: number;
    max: number;
    mean: number;
    std: number;
    percentiles: Record<string, number>;
  };
  ef_1_percent?: number;
  ef_5_percent?: number;
  ef_10_percent?: number;
  roc_auc?: number;
  hit_rate_by_threshold?: Record<string, number>;
}

/** 化学空间分析 */
export interface ChemicalSpaceAnalysis {
  analyzed_compounds?: number;
  mw_stats?: Record<string, number>;
  logp_stats?: Record<string, number>;
  tpsa_stats?: Record<string, number>;
  hbd_stats?: Record<string, number>;
  hba_stats?: Record<string, number>;
  num_unique_scaffolds?: number;
  scaffold_diversity?: number;
  top_scaffolds?: Array<{ scaffold: string; count: number; percent: number }>;
  pca_analysis?: {
    explained_variance_ratio: number[];
    total_variance_explained: number;
  };
  error?: string;
}

/** SAR 分析 */
export interface SARAnalysis {
  analyzed_top_compounds?: number;
  analyzed_bottom_compounds?: number;
  privileged_substructures?: Array<{
    name: string;
    smarts: string;
    top_frequency: number;
    bottom_frequency: number;
    enrichment_ratio: number | string;
  }>;
  unfavorable_groups?: Array<{
    name: string;
    smarts: string;
    top_frequency: number;
    bottom_frequency: number;
    depletion_ratio: number | string;
  }>;
  error?: string;
}

/** 聚类分析 (Upgrade 6) */
export interface ClusterAnalysis {
  num_clusters?: number;
  clusters_summary?: Array<{
    cluster_id: number;
    count: number;
    percentage: number;
    avg_affinity: number | null;
    features?: Record<string, number>;
    representative_scaffold?: string;
  }>;
  silhouette_score?: number;
  error?: string;
}

/** 性质分布分析 (Upgrade 6) */
export interface PropertyAnalysis {
  threshold?: number;
  num_active?: number;
  num_inactive?: number;
  comparison?: Record<string, {
    active_mean: number;
    inactive_mean: number;
  }>;
  error?: string;
}

/** 相似度分析 (Upgrade 6) */
export interface SimilarityAnalysis {
  avg_similarity?: number;
  compounds?: string[];
  matrix?: number[][];
  error?: string;
}

/** 相互作用指纹分析 */
export interface InteractionAnalysis {
  matrix?: number[][];
  residues?: string[];
  ligands?: string[];
  error?: string;
}

/** 药效团共识分析 */
export interface PharmacophoreConsensus {
  consensus: Array<{
    feature: string;
    frequency: number;
    percentage: number;
  }>;
  analyzed_count: number;
  error?: string;
}

/** 完整统计分析结果 */
export interface ScreeningStatistics {
  task_id: string;
  summary: ScreeningStatsSummary;
  enrichment: EnrichmentMetrics;
  chemical_space: ChemicalSpaceAnalysis;
  sar_analysis: SARAnalysis;
  cluster_analysis?: ClusterAnalysis;
  property_analysis?: PropertyAnalysis;
  similarity_analysis?: SimilarityAnalysis;
  interaction_analysis?: InteractionAnalysis;
  pharmacophore_consensus?: PharmacophoreConsensus;
}

/**
 * 获取虚拟筛选统计分析结果
 */
export async function getScreeningStatistics(taskId: string): Promise<ScreeningStatistics> {
  const response = await fetch(`${API_BASE_URL}/screening/${taskId}/statistics`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取统计分析失败' }));
    throw new Error(error.detail || '获取统计分析失败');
  }

  return response.json();
}

/**
 * 获取筛选结果可视化图表URL
 */
export function getScreeningPlotUrl(
  taskId: string,
  plotType: 'affinity_histogram' | 'ranking_pie' | 'property_scatter' | 'top_compounds_bar',
  options?: { x_prop?: string; y_prop?: string; top_n?: number }
): string {
  const params = new URLSearchParams();
  if (options?.x_prop) params.append('x_prop', options.x_prop);
  if (options?.y_prop) params.append('y_prop', options.y_prop);
  if (options?.top_n) params.append('top_n', options.top_n.toString());

  const queryString = params.toString();
  return `${API_BASE_URL}/screening/${taskId}/plot/${plotType}${queryString ? '?' + queryString : ''}`;
}

/**
 * 下载筛选结果可视化图表 (PDF)
 */
export async function downloadScreeningPlot(
  taskId: string,
  plotType: string,
  options?: { x_prop?: string; y_prop?: string; top_n?: number }
): Promise<void> {
  const params = new URLSearchParams();
  if (options?.x_prop) params.append('x_prop', options.x_prop);
  if (options?.y_prop) params.append('y_prop', options.y_prop);
  if (options?.top_n) params.append('top_n', options.top_n.toString());
  params.append('format', 'pdf');

  const queryString = params.toString();
  const url = `${API_BASE_URL}/screening/${taskId}/plot/${plotType}?${queryString}`;

  try {
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error('下载图表失败');
    }
    const blob = await response.blob();
    const downloadUrl = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = downloadUrl;
    link.download = `${plotType}_${taskId}.pdf`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(downloadUrl);
  } catch (error: any) {
    throw new Error(error.message || '下载图表失败');
  }
}

/**
 * 使用已知活性分子计算富集因子
 */
export async function calculateEnrichment(
  taskId: string,
  knownActives: string[]
): Promise<{ task_id: string; enrichment_metrics: EnrichmentMetrics }> {
  const response = await fetch(`${API_BASE_URL}/screening/${taskId}/enrichment`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ known_actives: knownActives }),
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '富集因子计算失败' }));
    throw new Error(error.detail || '富集因子计算失败');
  }

  return response.json();
}

// ==================== 对接报告和导出相关 API 函数 ====================

/**
 * 下载对接分析报告（PDF）
 */

/**
 * 下载对接分析报告 (HTML)
 */
export async function downloadDockingReport(
  taskId: string,
  candidateId?: string,
  lang: 'zh' | 'en' = 'zh',
): Promise<void> {
  const qs = new URLSearchParams();
  if (candidateId) qs.set('candidate_id', candidateId);
  if (lang) qs.set('lang', lang);
  const query = qs.toString() ? `?${qs.toString()}` : '';
  const url = `${API_BASE_URL}/tasks/${taskId}/report/html${query}`;

  try {
    const response = await fetch(url);

    if (!response.ok) {
      const error = await response.json().catch(() => ({ detail: lang === 'en' ? 'Failed to download HTML report' : '下载报告失败' }));
      throw new Error(error.detail || (lang === 'en' ? 'Failed to download HTML report' : '下载报告失败'));
    }

    // 下载文件
    const blob = await response.blob();
    const downloadUrl = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = downloadUrl;
    const langTag = lang === 'en' ? '_en' : '';
    link.download = candidateId
      ? `docking_report_${taskId}_${candidateId.slice(0, 12)}${langTag}.html`
      : `docking_report_${taskId}${langTag}.html`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(downloadUrl);
  } catch (error: any) {
    throw new Error(error.message || (lang === 'en' ? 'Failed to download HTML report' : '下载报告失败'));
  }
}

/**
 * 下载对接分析报告 (PDF)
 */
export async function downloadDockingPdf(
  taskId: string,
  candidateId?: string,
  lang: 'zh' | 'en' = 'zh',
): Promise<void> {
  const qs = new URLSearchParams();
  if (candidateId) qs.set('candidate_id', candidateId);
  if (lang) qs.set('lang', lang);
  const query = qs.toString() ? `?${qs.toString()}` : '';
  const url = `${API_BASE_URL}/tasks/${taskId}/report/pdf${query}`;
  try {
    const response = await fetch(url);
    if (!response.ok) {
      const error = await response.json().catch(() => ({ detail: '下载 PDF 失败' }));
      throw new Error(error.detail || '下载 PDF 失败');
    }

    const blob = await response.blob();
    const downloadUrl = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = downloadUrl;
    const langTag = lang === 'en' ? '_en' : '';
    link.download = candidateId
      ? `docking_report_${taskId}_${candidateId.slice(0, 12)}${langTag}.pdf`
      : `docking_report_${taskId}${langTag}.pdf`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(downloadUrl);
  } catch (error: any) {
    throw new Error(error.message || '下载 PDF 失败');
  }
}

/**
 * 下载对接结果 CSV
 */
export async function downloadDockingCsv(taskId: string): Promise<void> {
  const url = `${API_BASE_URL}/tasks/${taskId}/export/csv`;
  try {
    const response = await fetch(url);
    if (!response.ok) throw new Error('下载 CSV 失败');

    const blob = await response.blob();
    const downloadUrl = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = downloadUrl;
    link.download = `docking_results_${taskId}.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(downloadUrl);
  } catch (error: any) {
    throw new Error(error.message || '下载 CSV 失败');
  }
}

/**
 * 下载对接结果 JSON
 */
export async function downloadDockingJson(taskId: string): Promise<void> {
  const url = `${API_BASE_URL}/tasks/${taskId}/export/json`;
  try {
    const response = await fetch(url);
    if (!response.ok) throw new Error('下载 JSON 失败');

    const blob = await response.blob();
    const downloadUrl = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = downloadUrl;
    link.download = `docking_results_${taskId}.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(downloadUrl);
  } catch (error: any) {
    throw new Error(error.message || '下载 JSON 失败');
  }
}

/**
 * 在新窗口中打开 HTML 交互式报告
 */
export function openHtmlDockingReport(taskId: string, lang: 'zh' | 'en' = 'zh'): void {
  const qs = lang ? `?lang=${lang}` : '';
  const url = `${API_BASE_URL}/report/html/${taskId}${qs}`;
  window.open(url, '_blank');
}



// ==================== 配体库相关 API 函数 ====================

/**
 * 获取配体库记录列表
 */
export async function getLibraryRecords(): Promise<LibraryRecordsResponse> {
  const response = await fetch(`${API_BASE_URL}/library/records`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取配体库列表失败' }));
    throw new Error(error.detail || '获取配体库列表失败');
  }

  return response.json();
}

/**
 * 获取化合物列表
 */
export async function getCompounds(params?: {
  page?: number;
  page_size?: number;
  library_id?: string;
  search_name?: string;
  search_smiles?: string;
  scaffold_smiles?: string;
  substructure_smarts?: string;  // 子结构搜索
  similarity_smiles?: string;    // 相似性搜索参考 SMILES
  min_similarity?: number;       // 最小相似度阈值 (0-1)
  min_mw?: number;
  max_mw?: number;
  min_clogp?: number;
  max_clogp?: number;
  molecule_class?: string;
  np_likeness_level?: string;
  ring_system?: string;
  scaffold_type?: string;
  min_qed?: number;
  max_qed?: number;
  min_tpsa?: number;
  max_tpsa?: number;
  exclude_pains?: boolean;
  preset?: string;
  taxonomy_kingdom?: string;
  taxonomy_family?: string;
  activity_type?: string;
  activity_tag?: string;
  chemical_class?: string;
}): Promise<CompoundsResponse> {
  const urlParams = new URLSearchParams();

  if (params?.page) urlParams.set('page', params.page.toString());
  if (params?.page_size) urlParams.set('page_size', params.page_size.toString());
  if (params?.library_id) urlParams.set('library_id', params.library_id);
  if (params?.search_name) urlParams.set('search_name', params.search_name);
  if (params?.search_smiles) urlParams.set('search_smiles', params.search_smiles);
  if (params?.scaffold_smiles) urlParams.set('scaffold_smiles', params.scaffold_smiles);
  if (params?.substructure_smarts) urlParams.set('substructure_smarts', params.substructure_smarts);
  if (params?.similarity_smiles) urlParams.set('similarity_smiles', params.similarity_smiles);
  if (params?.min_similarity !== undefined) urlParams.set('min_similarity', params.min_similarity.toString());
  if (params?.min_mw !== undefined) urlParams.set('min_mw', params.min_mw.toString());
  if (params?.max_mw !== undefined) urlParams.set('max_mw', params.max_mw.toString());
  if (params?.min_clogp !== undefined) urlParams.set('min_clogp', params.min_clogp.toString());
  if (params?.max_clogp !== undefined) urlParams.set('max_clogp', params.max_clogp.toString());
  if (params?.molecule_class) urlParams.set('molecule_class', params.molecule_class);
  if (params?.np_likeness_level) urlParams.set('np_likeness_level', params.np_likeness_level);
  if (params?.ring_system) urlParams.set('ring_system', params.ring_system);
  if (params?.scaffold_type) urlParams.set('scaffold_type', params.scaffold_type);
  if (params?.min_qed !== undefined) urlParams.set('min_qed', params.min_qed.toString());
  if (params?.max_qed !== undefined) urlParams.set('max_qed', params.max_qed.toString());
  if (params?.min_tpsa !== undefined) urlParams.set('min_tpsa', params.min_tpsa.toString());
  if (params?.max_tpsa !== undefined) urlParams.set('max_tpsa', params.max_tpsa.toString());
  if (params?.exclude_pains !== undefined) urlParams.set('exclude_pains', params.exclude_pains.toString());
  if (params?.preset) urlParams.set('preset', params.preset);
  if (params?.taxonomy_kingdom) urlParams.set('taxonomy_kingdom', params.taxonomy_kingdom);
  if (params?.taxonomy_family) urlParams.set('taxonomy_family', params.taxonomy_family);
  if (params?.activity_type) urlParams.set('activity_type', params.activity_type);
  if (params?.activity_tag) urlParams.set('activity_tag', params.activity_tag);
  if (params?.chemical_class) urlParams.set('chemical_class', params.chemical_class);

  const url = `${API_BASE_URL}/library/compounds${urlParams.toString() ? '?' + urlParams.toString() : ''}`;

  const response = await fetch(url);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取化合物列表失败' }));
    throw new Error(error.detail || '获取化合物列表失败');
  }

  return response.json();
}

/**
 * 获取筛选预设
 */
export async function getFilterPresets(): Promise<FilterPresetsResponse> {
  const response = await fetch(`${API_BASE_URL}/library/filter-presets`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取筛选预设失败' }));
    throw new Error(error.detail || '获取筛选预设失败');
  }

  return response.json();
}

/**
 * 获取配体库统计信息
 */
export interface LibraryStatistics {
  total_compounds: number;
  mw_distribution: Array<{ range: string; min?: number; max?: number; count: number }>;
  clogp_distribution: Array<{ range: string; min?: number; max?: number; count: number }>;
  np_level_distribution: Array<{ name: string; value: number }>;

  // New Stats
  chemical_class_distribution: Array<{ name: string; value: number }>;
  taxonomy_distribution: Array<{ name: string; value: number }>;
  taxonomy_kingdom_distribution?: Array<{ name: string; value: number }>; // 多界分布
  activity_distribution: Array<{ name: string; value: number }>;

  // Precise metrics
  avg_mw?: number;
  scaffold_count?: number;
  antimicrobial_coverage?: number; // 抗菌覆盖
  elicitor_coverage?: number;      // 诱抗覆盖
}

export async function getLibraryStatistics(libraryId?: string): Promise<LibraryStatistics> {
  const url = libraryId
    ? `${API_BASE_URL}/library/statistics?library_id=${libraryId}`
    : `${API_BASE_URL}/library/statistics`;

  const response = await fetch(url);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取统计信息失败' }));
    throw new Error(error.detail || '获取统计信息失败');
  }

  return response.json();
}

/**
 * 触发全库活性预测
 */
export async function predictActivities(): Promise<{ message: string }> {
  const response = await fetch(`${API_BASE_URL}/library/predict-activities`, {
    method: 'POST',
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '启动活性预测任务失败' }));
    throw new Error(error.detail || '启动活性预测任务失败');
  }

  return response.json();
}

/**
 * Sync all library references (Background Task)
 */
export async function syncLibraryReferences(resume: boolean = false): Promise<{ task_id: string; status: string }> {
  const response = await fetch(`${API_BASE_URL}/library/sync-references?resume=${resume}`, {
    method: 'POST',
  });
  if (!response.ok) {
    throw new Error('启动文献同步任务失败');
  }
  return response.json();
}

export async function getReferenceSyncStatus(taskId: string): Promise<{
  status: string;
  progress: number;
  processed: number;
  total: number;
  message: string;
  task_id: string;
}> {
  const response = await fetch(`${API_BASE_URL}/library/reference-sync-status/${taskId}`);
  if (!response.ok) {
    throw new Error('获取同步状态失败');
  }
  return response.json();
}

export async function getLatestReferenceSyncStatus(): Promise<any> {
  const response = await fetch(`${API_BASE_URL}/library/reference-sync-status/latest`);
  if (!response.ok) {
    throw new Error('获取最新同步状态失败');
  }
  return response.json();
}

/**
 * 删除配体库（及关联化合物和文件）
 */
export async function deleteLibrary(libraryId: string): Promise<{
  success: boolean;
  message: string;
  deleted_compounds: number;
  sdf_deleted: boolean;
}> {
  const response = await fetch(`${API_BASE_URL}/library/${libraryId}`, {
    method: 'DELETE',
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '删除配体库失败' }));
    throw new Error(error.detail || '删除配体库失败');
  }

  return response.json();
}

// ========== NPASS 数据导入 API ==========

export interface NpassImportResult {
  success: boolean;
  mode: 'preview' | 'import';
  total_records?: number;
  total_npass_records?: number;
  estimated_matches?: number;
  matched?: number;
  updated?: number;
  unmatched?: number;
  match_rate?: number;
  message?: string;
  sample_matches?: Array<{ npass_id: string; compound_id: string; species?: string; chemical_class?: string }>;
  sample_unmatched?: Array<{ npass_id: string; inchi_key: string }>;
}

export interface NpassCoverageStats {
  total_compounds: number;
  npass_linked: number;
  has_taxonomy: number;
  has_chemical_class: number;
  has_activity_data: number;
  coverage_rates: {
    npass: number;
    taxonomy: number;
    chemical_class: number;
    activity: number;
  };
}

/**
 * 导入 NPASS 数据
 */
export async function importNpassData(file: File, previewOnly: boolean = false): Promise<NpassImportResult> {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('preview_only', previewOnly.toString());

  const response = await fetch(`${API_BASE_URL}/library/import-npass`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'NPASS 导入失败' }));
    throw new Error(error.detail || 'NPASS 导入失败');
  }

  return response.json();
}

/**
 * 获取 NPASS 数据覆盖统计
 */
export async function getNpassCoverageStats(): Promise<NpassCoverageStats> {
  const response = await fetch(`${API_BASE_URL}/library/npass-stats`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取 NPASS 统计失败' }));
    throw new Error(error.detail || '获取 NPASS 统计失败');
  }

  return response.json();
}

// ========== NPASS 物种数据同步 API ==========

export interface NpassSyncResult {
  task_id: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  started_at?: string;
  completed_at?: string;
  progress?: {
    stage: string;
    current: number;
    total: number;
    message: string;
  };
  total_pairs?: number;
  matched_compounds?: number;
  updated_compounds?: number;
  errors?: string[];
}

/**
 * 触发 NPASS 物种数据同步
 */
export async function syncNpassSpecies(): Promise<{ task_id: string; status: string; message: string }> {
  const response = await fetch(`${API_BASE_URL}/library/npass/sync-species`, {
    method: 'POST',
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'NPASS 同步启动失败' }));
    throw new Error(error.detail || 'NPASS 同步启动失败');
  }

  return response.json();
}

/**
 * 查询 NPASS 同步任务状态
 */
export async function getNpassSyncStatus(taskId: string): Promise<any> {
  const response = await fetch(`${API_BASE_URL}/library/npass/sync-status/${taskId}`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '查询同步状态失败' }));
    throw new Error(error.detail || '查询同步状态失败');
  }

  return response.json();
}

/**
 * 触发全库专利同步 (后台任务)
 */
export async function syncLibraryPatents(resume: boolean = false): Promise<{ task_id: string; message: string }> {
  const response = await fetch(`${API_BASE_URL}/library/sync-patents?resume=${resume}`, {
    method: 'POST',
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || 'Failed to start patent sync');
  }
  return response.json();
}

/**
 * 获取专利同步进度状态
 */
export async function getPatentSyncStatus(taskId: string): Promise<any> {
  const response = await fetch(`${API_BASE_URL}/library/patent-sync-status/${taskId}`);
  if (!response.ok) return null;
  return response.json();
}

/**
 * 获取最后一次专利同步任务的状态
 */
export async function getLatestPatentSyncStatus(): Promise<any> {
  const response = await fetch(`${API_BASE_URL}/library/patent-sync-status/latest`);
  if (!response.ok) return { status: 'none' };
  return response.json();
}

/**
 * 触发全库同义词同步 (后台任务)
 */
export async function syncLibrarySynonyms(resume: boolean = false): Promise<{ task_id: string; message: string }> {
  const response = await fetch(`${API_BASE_URL}/library/sync-synonyms?resume=${resume}`, {
    method: 'POST',
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || 'Failed to start synonym sync');
  }
  return response.json();
}

/**
 * 获取同义词同步进度状态
 */
export async function getSynonymSyncStatus(taskId: string): Promise<any> {
  const response = await fetch(`${API_BASE_URL}/library/synonym-sync-status/${taskId}`);
  if (!response.ok) return null;
  return response.json();
}

/**
 * 获取最后一次同义词同步任务的状态
 */
export async function getLatestSynonymSyncStatus(): Promise<any> {
  const response = await fetch(`${API_BASE_URL}/library/synonym-sync-status/latest`);
  if (!response.ok) return { status: 'none' };
  return response.json();
}

/**
 * 获取 NPASS 同步历史
 */
export async function getNpassSyncHistory(): Promise<{ history: NpassSyncResult[] }> {
  const response = await fetch(`${API_BASE_URL}/library/npass/sync-history`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取同步历史失败' }));
    throw new Error(error.detail || '获取同步历史失败');
  }

  return response.json();
}

// ========== MIC 数据管理 API ==========

export interface MICRecord {
  record_id: string;
  compound_id: string;
  pathogen_species: string;
  pathogen_strain: string;
  pathogen_type: 'fungus' | 'bacterium';
  mic_value: number;
  mic_unit: string;
  assay_method: string;
  reference: string;
  created_at: string;
}

export interface MICRecordCreate {
  pathogen_species: string;
  mic_value: number;
  mic_unit?: string;
  pathogen_strain?: string;
  pathogen_type?: 'fungus' | 'bacterium';
  assay_method?: string;
  reference?: string;
}

export interface CommonPathogen {
  species: string;
  common_name: string;
}

/**
 * 为化合物添加 MIC 记录
 */
export async function addMicRecord(compoundId: string, record: MICRecordCreate): Promise<{ success: boolean; message: string; record: MICRecord }> {
  const response = await fetch(`${API_BASE_URL}/library/compound/${compoundId}/mic`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ compound_id: compoundId, ...record }),
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '添加 MIC 记录失败' }));
    throw new Error(error.detail || '添加 MIC 记录失败');
  }

  return response.json();
}

/**
 * 获取化合物的 MIC 记录
 */
export async function getCompoundMicRecords(compoundId: string): Promise<{ compound_id: string; total: number; records: MICRecord[] }> {
  const response = await fetch(`${API_BASE_URL}/library/compound/${compoundId}/mic`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取 MIC 记录失败' }));
    throw new Error(error.detail || '获取 MIC 记录失败');
  }

  return response.json();
}

/**
 * 获取常见植物病原菌参考列表
 */
export async function getCommonPathogens(): Promise<{ fungi: CommonPathogen[]; bacteria: CommonPathogen[] }> {
  const response = await fetch(`${API_BASE_URL}/library/mic/common-pathogens`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取病原菌列表失败' }));
    throw new Error(error.detail || '获取病原菌列表失败');
  }

  return response.json();
}

/**
 * 获取 MIC 数据统计
 */
export async function getMicStatistics(): Promise<{ total_records: number; unique_compounds: number; unique_pathogens: number; fungi_records: number; bacteria_records: number }> {
  const response = await fetch(`${API_BASE_URL}/library/mic/stats`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取 MIC 统计失败' }));
    throw new Error(error.detail || '获取 MIC 统计失败');
  }

  return response.json();
}

/**
 * 删除 MIC 记录
 */
export async function deleteMicRecord(recordId: string): Promise<{ success: boolean; message: string }> {
  const response = await fetch(`${API_BASE_URL}/library/mic/${recordId}`, {
    method: 'DELETE',
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '删除 MIC 记录失败' }));
    throw new Error(error.detail || '删除 MIC 记录失败');
  }

  return response.json();
}

// ========== 靶点预测 API ==========

export interface TargetPrediction {
  target_id: string;
  target_name: string;
  target_name_cn: string;
  gene_name: string;
  organism: string;
  category: 'antifungal' | 'antibacterial' | 'plant_immunity';
  subcategory: string;
  pathway: string;
  description: string;
  confidence: number;
  confidence_level: 'high' | 'medium' | 'low';
}

export interface PathwaySummary {
  dominant_category: string | null;
  category_scores: { antifungal: number; antibacterial: number; plant_immunity: number };
  pathway_scores: Record<string, number>;
  total_predictions: number;
}

export interface TargetPredictionResult {
  smiles?: string;
  compound_id?: string;
  compound_name?: string;
  predictions: TargetPrediction[];
  pathway_summary: PathwaySummary;
}

/**
 * 预测化合物的潜在靶点
 */
export async function predictTargets(
  smiles: string,
  minSimilarity: number = 0.3,
  topN: number = 10,
  categories?: string[]
): Promise<TargetPredictionResult> {
  const response = await fetch(`${API_BASE_URL}/library/predict-targets`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      smiles,
      min_similarity: minSimilarity,
      top_n: topN,
      categories,
    }),
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '靶点预测失败' }));
    throw new Error(error.detail || '靶点预测失败');
  }

  return response.json();
}

/**
 * 获取化合物的靶点预测
 */
export async function getCompoundTargetPredictions(
  compoundId: string,
  minSimilarity: number = 0.3,
  topN: number = 10
): Promise<TargetPredictionResult> {
  const params = new URLSearchParams({
    min_similarity: minSimilarity.toString(),
    top_n: topN.toString(),
  });

  const response = await fetch(`${API_BASE_URL}/library/compound/${compoundId}/predict-targets?${params}`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取靶点预测失败' }));
    throw new Error(error.detail || '获取靶点预测失败');
  }

  return response.json();
}

/**
 * 列出所有靶点
 */
export async function listTargets(category?: string): Promise<{ total: number; category: string | null; targets: any[] }> {
  const url = category
    ? `${API_BASE_URL}/library/targets?category=${category}`
    : `${API_BASE_URL}/library/targets`;

  const response = await fetch(url);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取靶点列表失败' }));
    throw new Error(error.detail || '获取靶点列表失败');
  }

  return response.json();
}

/**
 * 删除化合物
 */
export async function deleteCompounds(compoundIds: string[]): Promise<{ message: string }> {
  const response = await fetch(`${API_BASE_URL}/library/delete-compounds`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ compound_ids: compoundIds }),
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '删除化合物失败' }));
    throw new Error(error.detail || '删除化合物失败');
  }

  return response.json();
}

/**
 * 获取化合物详情
 */
export async function getCompoundDetail(compoundId: string): Promise<CompoundRecord> {
  const response = await fetch(`${API_BASE_URL}/library/compound/${compoundId}`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取化合物详情失败' }));
    throw new Error(error.detail || '获取化合物详情失败');
  }

  return response.json();
}

/**
 * 从 PubChem 获取 CAS 号
 */
export async function fetchCasFromPubchem(compoundId: string): Promise<{ cas_number?: string }> {
  const response = await fetch(`${API_BASE_URL}/library/compound/${compoundId}/cas`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取 CAS 号失败' }));
    throw new Error(error.detail || '获取 CAS 号失败');
  }

  return response.json();
}

/**
 * 导入在线天然产物
 */
export async function importOnlineNp(params: {
  url: string;
  displayName: string;
  project?: string;
  sourceType?: string;
  sourceId?: string;
  enable_diversity_filter?: boolean;
  min_tanimoto_similarity?: number;
  max_compounds_per_scaffold?: number;
}): Promise<{
  library_id: string;
  display_name: string;
  num_molecules: number;
  failed_count: number;
  project?: string;
  source_url?: string;
  source_type?: string;
  source_id?: string;
  diversity_stats?: {
    total: number;
    passed: number;
    duplicate_smiles: number;
    high_similarity?: number;
    scaffold_overflow?: number;
  };
}> {
  const requestBody = {
    url: params.url,
    display_name: params.displayName,
    project: params.project,
    source_type: params.sourceType,
    source_id: params.sourceId,
    enable_diversity_filter: params.enable_diversity_filter,
    min_tanimoto_similarity: params.min_tanimoto_similarity,
    max_compounds_per_scaffold: params.max_compounds_per_scaffold,
  };

  const response = await fetch(`${API_BASE_URL}/library/import-online-np`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(requestBody),
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '导入在线天然产物失败' }));
    throw new Error(error.detail || '导入在线天然产物失败');
  }

  return response.json();
}

/**
 * 导入 SDF 库
 */
export async function importSdfLibrary(params: {
  sdf_file: File;
  library_name: string;
  project?: string;
  onProgress?: (percent: number, message: string) => void;
}): Promise<{
  library_id: string;
  display_name: string;
  num_molecules: number;
  failed_count: number;
  project?: string;
  source_url?: string;
  source_type?: string;
  source_id?: string;
  diversity_stats?: {
    total: number;
    passed: number;
    duplicate_smiles: number;
    high_similarity?: number;
    scaffold_overflow?: number;
  };
}> {
  const formData = new FormData();
  formData.append('file', params.sdf_file);
  formData.append('display_name', params.library_name);
  if (params.project) {
    formData.append('project', params.project);
  }

  // 大文件上传优先通过 NEXT_PUBLIC_BACKEND_URL 直连后端以绕过代理缓冲，否则回退到当前配置的 API_BASE_URL
  const uploadUrl = process.env.NEXT_PUBLIC_BACKEND_URL
    ? `${process.env.NEXT_PUBLIC_BACKEND_URL}/api/library/import-sdf-library`
    : `${API_BASE_URL}/library/import-sdf-library`;

  const response = await fetch(uploadUrl, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '导入 SDF 库失败' }));
    throw new Error(error.detail || '导入 SDF 库失败');
  }

  const initData = await response.json();

  // 检查是否返回任务ID (异步模式)
  if (initData.task_id) {
    const taskId = initData.task_id;
    let attempts = 0;

    // 轮询直到完成
    while (true) {
      // 延迟 1 秒
      await new Promise(resolve => setTimeout(resolve, 1000));

      const statusRes = await fetch(`${API_BASE_URL}/library/upload-status/${taskId}`);
      if (!statusRes.ok) throw new Error('查询进度失败');

      const statusData = await statusRes.json();

      if (params.onProgress) {
        params.onProgress(statusData.progress || 0, statusData.message || 'Processing...');
      }

      if (statusData.status === 'completed') {
        return statusData.result;
      } else if (statusData.status === 'failed') {
        throw new Error(statusData.message || '导入任务失败');
      }

      attempts++;
      // 可选：超时检查
      if (attempts > 3600) { // 1小时超时
        throw new Error('导入任务超时');
      }
    }
  }

  // 兼容旧的同步返回
  return initData;
}

/**
 * 上传单个 SDF 文件
 */
export async function uploadSingleSdf(sdfFile: File): Promise<{ uploaded_count: number }> {
  const formData = new FormData();
  formData.append('sdf_file', sdfFile);

  const response = await fetch(`${API_BASE_URL}/library/upload-single-sd`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '上传 SDF 文件失败' }));
    throw new Error(error.detail || '上传 SDF 文件失败');
  }

  return response.json();
}

/**
 * 从化合物创建库
 */
export async function createLibraryFromCompounds(
  compound_ids: string[],
  library_name: string
): Promise<{
  library_id: string;
  display_name: string;
  num_molecules: number;
  failed_count: number;
  project?: string;
}> {
  const response = await fetch(`${API_BASE_URL}/library/create-from-compounds`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      compound_ids: compound_ids,
      library_name: library_name,
    }),
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '创建库失败' }));
    throw new Error(error.detail || '创建库失败');
  }

  return response.json();
}

/**
 * 更新库名称
 */
export async function updateLibraryName(
  library_id: string,
  new_name: string
): Promise<{ message: string }> {
  const response = await fetch(`${API_BASE_URL}/library/update-name`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      library_id: library_id,
      new_name: new_name,
    }),
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '更新库名称失败' }));
    throw new Error(error.detail || '更新库名称失败');
  }

  return response.json();
}

/**
 * 下载库
 */
export async function downloadLibrary(libraryId: string): Promise<Blob> {
  const response = await fetch(`${API_BASE_URL}/library/download/${libraryId}`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '下载库失败' }));
    throw new Error(error.detail || '下载库失败');
  }

  return response.blob();
}

/**
 * 批量导出化合物
 * @param compoundIds 化合物ID数组
 * @param format 导出格式：'sdf' | 'csv'
 * @returns Blob对象，用于下载
 */
export async function batchExportCompounds(
  compoundIds: string[],
  format: 'sdf' | 'csv' = 'csv'
): Promise<Blob> {
  const response = await fetch(`${API_BASE_URL}/library/batch-export`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      compound_ids: compoundIds,
      format: format === 'sdf' ? 'sd' : 'csv', // 后端使用 'sd' 而不是 'sdf'
    }),
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '批量导出失败' }));
    throw new Error(error.detail || '批量导出失败');
  }

  return response.blob();
}

/**
 * 批量切换化合物收藏状态
 */
export async function toggleFavorite(compoundIds: string[], isFavorite: boolean): Promise<{ message: string; updated_count: number }> {
  const response = await fetch(`${API_BASE_URL}/library/compounds/toggle-favorite`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      compound_ids: compoundIds,
      is_favorite: isFavorite
    }),
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '切换收藏状态失败' }));
    throw new Error(error.detail || '切换收藏状态失败');
  }

  return response.json();
}

/**
 * 运行虚拟筛选
 */
export async function runScreening(params: {
  receptor_path: string;
  library_source: 'file' | 'library';
  library_file: File | null;
  library_id?: string;
  config: DockingConfig;
  taskName?: string;
  prefilter?: {
    enabled: boolean;
    mw_min?: number;
    mw_max?: number;
    logp_min?: number;
    logp_max?: number;
    hbd_max?: number;
    hba_max?: number;
    tpsa_max?: number;
    rotb_max?: number;
  };
  screening_engine?: 'auto' | 'stage1_vina' | 'gnina_precise';
  hits_affinity_cutoff?: number;
}): Promise<{ task_id: string; status: string; message: string }> {
  const formData = new FormData();
  formData.append('receptor_path', params.receptor_path);
  formData.append('library_source', params.library_source);

  if (params.library_source === 'file' && params.library_file) {
    formData.append('library_file', params.library_file);
  } else if (params.library_source === 'library' && params.library_id) {
    formData.append('library_id', params.library_id);
  } else {
    throw new Error('必须提供配体库文件或选择配体库');
  }

  // Grid Box 配置
  formData.append('center_x', params.config.center_x.toString());
  formData.append('center_y', params.config.center_y.toString());
  formData.append('center_z', params.config.center_z.toString());
  formData.append('size_x', params.config.size_x.toString());
  formData.append('size_y', params.config.size_y.toString());
  formData.append('size_z', params.config.size_z.toString());
  formData.append('exhaustiveness', params.config.exhaustiveness.toString());
  formData.append('num_modes', params.config.num_modes.toString());

  if (params.config.scoring_function) {
    formData.append('scoring_function', params.config.scoring_function);
  }
  if (params.config.cpu_threads !== undefined) {
    formData.append('cpu_threads', params.config.cpu_threads.toString());
  }

  // 阶段 0：前置过滤器参数
  const pf = params.prefilter;
  formData.append('prefilter_enabled', pf?.enabled ? 'true' : 'false');
  if (pf?.enabled) {
    formData.append('prefilter_mw_min',   (pf.mw_min   ?? 100).toString());
    formData.append('prefilter_mw_max',   (pf.mw_max   ?? 800).toString());
    formData.append('prefilter_logp_min', (pf.logp_min ?? -5).toString());
    formData.append('prefilter_logp_max', (pf.logp_max ?? 10).toString());
    formData.append('prefilter_hbd_max',  (pf.hbd_max  ?? 10).toString());
    formData.append('prefilter_hba_max',  (pf.hba_max  ?? 15).toString());
    formData.append('prefilter_tpsa_max', (pf.tpsa_max ?? 250).toString());
    formData.append('prefilter_rotb_max', (pf.rotb_max ?? 20).toString());
  }

  // 筛选引擎和命中阈值
  formData.append('screening_engine', params.screening_engine ?? 'auto');
  formData.append('hits_affinity_cutoff', (params.hits_affinity_cutoff ?? -7.0).toString());

  const response = await fetch(`${API_BASE_URL}/run-screening`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '启动虚拟筛选失败' }));
    throw new Error(error.detail || '启动虚拟筛选失败');
  }

  return response.json();
}

// ==================== 分子动力学模拟相关类型 ====================

export interface MDConfig {
  simulation_time_ns?: number;
  timestep_fs?: number;
  temperature_k?: number;
  pressure_bar?: number;
  forcefield?: string;
  solvent?: string;
  output_frequency_ps?: number;
  save_trajectory?: boolean;
  constraints?: string;
  anneal_equilibration?: boolean;
}

export interface MDTaskInfo {
  task_id: string;
  task_name?: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  created_at: string;
  completed_at?: string;
  success?: boolean;
  error_message?: string;
  simulation_time_ns?: number;
  progress?: number;
}

export interface MDResult {
  task_id: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  success?: boolean;
  error_message?: string;
  created_at: string;
  completed_at?: string;
  simulation_time_ns?: number;
  progress?: number;
  message?: string; // 当前状态描述
  estimated_remaining_minutes?: number; // 预计剩余时间
  trajectory_path?: string;
  energy_path?: string;
  log_path?: string;
  final_structure_path?: string;
  config?: MDConfig; // MD配置参数
  result?: MDResultData; // 分析结果数据
}

export interface MDResultData {
  rmsd_analysis?: {
    rmsd_values: number[];
    time_points?: number[];
    average_rmsd: number;
    mean_rmsd?: number; // 后端也可能提供此字段名
    max_rmsd?: number;
    std_rmsd?: number; // 标准差
    equilibrium_start?: number; // 平衡态起始时间 (ns)
    stability_level: string;
    stability_score?: number;
  };
  rmsf_analysis?: {
    rmsf_values: number[];
    residue_numbers?: number[];
    residue_names?: string[];
    mean_rmsf?: number;
    high_flexibility_regions?: [number, number][];
    low_flexibility_regions?: [number, number][];
    // 兼容旧数据格式
    high_flexibility_count?: number;
    low_flexibility_count?: number;
  };
  energy_analysis?: {
    time_points: number[]; // Backend uses time_points
    potential_energy: number[];
    kinetic_energy: number[];
    total_energy: number[];
    // Averages are NOT in backend dataclass, remove them from interface or make optional
    average_potential?: number;
    average_kinetic?: number;
    average_total?: number;
  };
  ligand_rmsd_analysis?: {
    rmsd_values: number[];
    average_rmsd?: number;
    max_rmsd?: number;
    binding_stability?: string;
  };
  hbond_analysis?: {
    time_points: number[];
    hbond_counts: number[];
    mean_count: number;
    max_count: number;
    most_frequent_bonds?: any[];
  };
  rg_analysis?: {
    time_points: number[];
    rg_values: number[];
    mean_rg: number;
    std_rg: number;
    min_rg: number;
    max_rg: number;
    unit: string;
  };
  clustering_results?: {
    num_clusters: number;
    structures: string[];
  };
  targetability_assessment?: {
    stability_score: number;
    binding_site_score: number;
    drugability_score: number;
    overall_score: number;
    recommendation: string;
  };
  // PCA 分析
  pca_analysis?: {
    variance_explained: number[];
    cumulative_variance: number[];
    pc1: number[];
    pc2: number[];
    pc3?: number[];
    time_points: number[];
    free_energy_landscape?: {
      x: number[];
      y: number[];
      z: number[][];
      unit: string;
      temperature_K: number;
    };
  };
  // 二级结构演化分析结果
  secondary_structure_analysis?: {
    time_points: number[];
    helix_fraction: number[];
    sheet_fraction: number[];
    coil_fraction: number[];
  };

  // 聚类分析结果
  clustering_analysis?: {
    n_clusters: number;
    labels: number[];
    cluster_ratios: number[];
    representative_frames: number[];
    representative_pdbs: string[]; // 代表性构象的 PDB 字符串
    silhouette_score?: number;
    davies_bouldin_index?: number;
    optimal_n_clusters?: number;
  };

  // 收敛性分析结果
  convergence_analysis?: {
    convergence_score: number;
    is_converged: boolean;
    summary: string;
    details: {
      block_averaging?: {
        overall_mean: number;
        block_std: number;
        coefficient_of_variation: number;
        block_means: number[];
      };
      autocorrelation?: {
        correlation_time_frames: number;
        data_length_frames: number;
        ratio: number;
        autocorrelation_values: number[];
      };
      rmsd_stability?: {
        first_half_mean: number;
        second_half_mean: number;
        second_half_std: number;
        relative_change: number;
      };
    };
    recommendations: string[];
  };

  // DCCM 分析结果
  dccm_analysis?: {
    correlation_matrix: number[][];
    residue_ids: number[];
    residue_names: string[];
  };

  // 动态口袋分析结果
  pocket_analysis?: {
    time: number[];
    values: number[];
    metric_name: string;
    mean?: number;
    std?: number;
  };

  pocket_plot?: string; // Base64 image
  dccm_plot?: string;   // Base64 image

  // 相互作用指纹图谱分析结果
  interaction_analysis?: {
    ligand_name: string;
    total_frames: number;
    analyzed_frames: number;
    interactions: {
      residue: string;
      hbond_frequency: number;
      hydrophobic_frequency: number;
    }[];
  };

  // 结合能分析结果
  binding_energy_analysis?: {
    binding_energy_avg: number;
    binding_energy_std: number;
    binding_energy_values: number[];
    unit: string;
  };

  // 盐桥分析结果
  salt_bridge_analysis?: {
    salt_bridges: Array<{
      positive_residue: string;
      negative_residue: string;
      frequency: number;
      frame_count: number;
    }>;
    average_per_frame: number;
    max_per_frame: number;
    distance_cutoff: number;
    total_frames_analyzed: number;
  };

  // SASA 分析结果
  sasa_analysis?: {
    time_points: number[];
    total_sasa: number[];
    mean_total_sasa: number;
    std_total_sasa: number;
    exposed_residues: Array<{
      residue: string;
      index: number;
      mean_sasa: number;
    }>;
    unit: string;
  };

  // Contact Map 分析结果
  contact_map_analysis?: {
    contact_frequency_matrix: number[][];
    residue_ids: number[];
    residue_names: string[];
    high_frequency_contacts: Array<{
      residue_i: string;
      residue_j: string;
      frequency: number;
      sequence_distance: number;
    }>;
    distance_cutoff: number;
    total_frames_analyzed: number;
  };



  // RMSD-Rg 相关性分析结果
  rmsd_rg_correlation?: {
    correlation: number;
    correlation_type: string;
    conformational_state: string;
    rmsd_change_percent: number;
    rg_change_percent: number;
    scatter_data: Array<{
      rmsd: number;
      rg: number;
      time: number;
    }>;
  };

  // RMSF 着色 PDB 路径
  rmsf_colored_pdb_path?: string;
  // 轨迹帧（用于动态播放）
  trajectory_frames?: string[];

  // 智能解读报告
  interpretation_report?: {
    rmsd?: InterpretationResult;
    rmsf?: InterpretationResult;
    pca?: InterpretationResult;
    secondary_structure?: InterpretationResult;
    clustering?: InterpretationResult;
    dccm?: InterpretationResult;
    interactions?: InterpretationResult;
    quality_assessment?: QualityAssessment;
  };
}

export interface InterpretationResult {
  summary: string;
  details: string[];
  recommendation: string;
}

export interface QualityAssessment {
  score: number;
  rating: string;
  publishable_status: string;
  issues: string[];
  good_points: string[];
}

// ==================== 分子动力学模拟相关 API 函数 ====================

/**
 * 启动 MD 模拟任务
 */
export async function startMDSimulation(params: {
  receptor_file: File;
  ligand_file?: File;
  task_name?: string;
  simulation_type?: 'apo' | 'complex';
  simulation_time_ns?: number;
  timestep_fs?: number;
  temperature_k?: number;
  pressure_bar?: number;
  forcefield?: string;
  solvent?: string;
  ensemble?: string;
  output_frequency_ps?: number;
  save_trajectory?: boolean;
  save_energy?: boolean;
  save_log?: boolean;
  constraints?: string;
  anneal_equilibration?: boolean;
}): Promise<{ task_id: string; status: string; message: string }> {
  const formData = new FormData();
  formData.append('receptor_file', params.receptor_file);

  if (params.task_name) {
    formData.append('task_name', params.task_name);
  }
  if (params.simulation_time_ns !== undefined) {
    formData.append('simulation_time_ns', params.simulation_time_ns.toString());
  }
  if (params.timestep_fs !== undefined) {
    formData.append('timestep_fs', params.timestep_fs.toString());
  }
  if (params.temperature_k !== undefined) {
    formData.append('temperature_k', params.temperature_k.toString());
  }
  if (params.pressure_bar !== undefined) {
    formData.append('pressure_bar', params.pressure_bar.toString());
  }
  if (params.forcefield) {
    formData.append('forcefield', params.forcefield);
  }
  if (params.solvent) {
    formData.append('solvent', params.solvent);
  }
  if (params.ensemble) {
    formData.append('ensemble', params.ensemble);
  }
  if (params.output_frequency_ps !== undefined) {
    formData.append('output_frequency_ps', params.output_frequency_ps.toString());
  }
  if (params.save_trajectory !== undefined) {
    formData.append('save_trajectory', params.save_trajectory.toString());
  }
  if (params.save_energy !== undefined) {
    formData.append('save_energy', params.save_energy.toString());
  }
  if (params.save_log !== undefined) {
    formData.append('save_log', params.save_log.toString());
  }
  if (params.anneal_equilibration !== undefined) {
    formData.append('anneal_equilibration', params.anneal_equilibration.toString());
  }
  if (params.constraints) {
    formData.append('constraints', params.constraints);
  }

  const response = await fetch(`${API_BASE_URL}/md/simulate`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '启动MD模拟失败' }));
    throw new Error(error.detail || '启动MD模拟失败');
  }

  return response.json();
}

/**
 * 获取 MD 任务状态
 */
export async function getMDStatus(taskId: string): Promise<MDTaskInfo> {
  const response = await fetch(`${API_BASE_URL}/md/status/${taskId}`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取MD任务状态失败' }));
    throw new Error(error.detail || '获取MD任务状态失败');
  }

  return response.json();
}

/**
 * 获取 MD 模拟结果
 */
export async function getMDResults(taskId: string): Promise<MDResult> {
  const response = await fetch(`${API_BASE_URL}/md/results/${taskId}`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取MD结果失败' }));
    throw new Error(error.detail || '获取MD结果失败');
  }

  return response.json();
}

/**
 * 获取所有 MD 任务列表
 */
export async function getMDTasks(): Promise<MDTaskInfo[]> {
  const response = await fetch(`${API_BASE_URL}/md/tasks`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取MD任务列表失败' }));
    throw new Error(error.detail || '获取MD任务列表失败');
  }

  return response.json();
}

/**
 * 删除 MD 任务
 */
export async function deleteMDTask(taskId: string): Promise<{ success: boolean; message: string; task_id: string }> {
  const response = await fetch(`${API_BASE_URL}/md/tasks/${taskId}`, {
    method: 'DELETE',
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '删除MD任务失败' }));
    throw new Error(error.detail || '删除MD任务失败');
  }

  return response.json();
}

/**
 * MD 模拟 + 抑制剂分析一体化
 */
export async function analyzeMDWithInhibitor(params: {
  receptor_file: File;
  inhibitor_files: File[];
  task_name?: string;
  inhibitor_names?: string[];
  simulation_time_ns?: number;
  timestep_fs?: number;
  temperature_k?: number;
  pressure_bar?: number;
  forcefield?: string;
  solvent?: string;
  output_frequency_ps?: number;
  save_trajectory?: boolean;
  constraints?: string;
}): Promise<{ task_id: string; status: string; message: string }> {
  const formData = new FormData();
  formData.append('receptor_file', params.receptor_file);

  // 添加抑制剂文件
  params.inhibitor_files.forEach((file, index) => {
    formData.append('inhibitor_files', file);
  });

  if (params.task_name) {
    formData.append('task_name', params.task_name);
  }
  if (params.inhibitor_names) {
    formData.append('inhibitor_names', JSON.stringify(params.inhibitor_names));
  }
  if (params.simulation_time_ns !== undefined) {
    formData.append('simulation_time_ns', params.simulation_time_ns.toString());
  }
  if (params.timestep_fs !== undefined) {
    formData.append('timestep_fs', params.timestep_fs.toString());
  }
  if (params.temperature_k !== undefined) {
    formData.append('temperature_k', params.temperature_k.toString());
  }
  if (params.pressure_bar !== undefined) {
    formData.append('pressure_bar', params.pressure_bar.toString());
  }
  if (params.forcefield) {
    formData.append('forcefield', params.forcefield);
  }
  if (params.solvent) {
    formData.append('solvent', params.solvent);
  }
  if (params.output_frequency_ps !== undefined) {
    formData.append('output_frequency_ps', params.output_frequency_ps.toString());
  }
  if (params.save_trajectory !== undefined) {
    formData.append('save_trajectory', params.save_trajectory.toString());
  }
  if (params.constraints) {
    formData.append('constraints', params.constraints);
  }

  const response = await fetch(`${API_BASE_URL}/md/analyze-with-inhibitor`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'MD抑制剂分析失败' }));
    throw new Error(error.detail || 'MD抑制剂分析失败');
  }

  return response.json();
}

/**
 * 分析抑制剂
 */
export async function analyzeInhibitor(params: {
  inhibitor_file: File;
  inhibitor_name?: string;
  receptor_path?: string;
  docking_task_id?: string;
}): Promise<any> {
  const formData = new FormData();
  formData.append('inhibitor_file', params.inhibitor_file);
  if (params.inhibitor_name) {
    formData.append('inhibitor_name', params.inhibitor_name);
  }
  if (params.receptor_path) {
    formData.append('receptor_path', params.receptor_path);
  }
  if (params.docking_task_id) {
    formData.append('docking_task_id', params.docking_task_id);
  }

  const response = await fetch(`${API_BASE_URL}/md/analyze-inhibitor`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '分析抑制剂失败' }));
    throw new Error(error.detail || '分析抑制剂失败');
  }

  return response.json();
}

/**
 * 生成虚拟筛选建议
 */
export async function generateScreeningSuggestions(params: {
  inhibitor_ids: string[];
  receptor_path?: string;
}): Promise<any> {
  const formData = new FormData();
  formData.append('inhibitor_ids', JSON.stringify(params.inhibitor_ids));
  if (params.receptor_path) {
    formData.append('receptor_path', params.receptor_path);
  }

  const response = await fetch(`${API_BASE_URL}/md/generate-suggestions`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '生成筛选建议失败' }));
    throw new Error(error.detail || '生成筛选建议失败');
  }

  return response.json();
}

/**
 * 基于MD结果优化对接配置
 */
export async function optimizeDockingConfigFromMD(params: {
  md_task_id: string;
  base_center_x?: number;
  base_center_y?: number;
  base_center_z?: number;
  base_size_x?: number;
  base_size_y?: number;
  base_size_z?: number;
}): Promise<any> {
  const formData = new FormData();
  formData.append('md_task_id', params.md_task_id);
  if (params.base_center_x !== undefined) {
    formData.append('base_center_x', params.base_center_x.toString());
  }
  if (params.base_center_y !== undefined) {
    formData.append('base_center_y', params.base_center_y.toString());
  }
  if (params.base_center_z !== undefined) {
    formData.append('base_center_z', params.base_center_z.toString());
  }
  if (params.base_size_x !== undefined) {
    formData.append('base_size_x', params.base_size_x.toString());
  }
  if (params.base_size_y !== undefined) {
    formData.append('base_size_y', params.base_size_y.toString());
  }
  if (params.base_size_z !== undefined) {
    formData.append('base_size_z', params.base_size_z.toString());
  }

  const response = await fetch(`${API_BASE_URL}/md/optimize-docking-config`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '优化对接配置失败' }));
    throw new Error(error.detail || '优化对接配置失败');
  }

  return response.json();
}

export async function reanalyzeMDTask(taskId: string): Promise<MDResult> {
  const response = await fetch(`${API_BASE_URL}/md/analyze/${taskId}`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || '重新分析失败');
  }

  return response.json();
}

/**
 * 获取 2D 配体-蛋白相互作用图
 * 返回 Base64 编码的 PNG 图像
 */
export async function get2DInteractionDiagram(
  taskId: string,
  poseMode: number
): Promise<{ diagram: string }> {
  const response = await fetch(`${API_BASE_URL}/interaction-2d/${taskId}/${poseMode}`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取 2D 相互作用图失败' }));
    throw new Error(error.detail || '获取 2D 相互作用图失败');
  }

  return response.json();
}


/**
 * 中止正在运行的对接任务
 */
export async function cancelDockingTask(taskId: string): Promise<{ task_id: string; status: string; message?: string }> {
  const response = await fetch(`${API_BASE_URL}/tasks/${encodeURIComponent(taskId)}/cancel`, {
    method: 'POST',
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '中止任务请求失败' }));
    throw new Error(error.detail || '中止任务请求失败');
  }
  return response.json();
}


/**
 * 导出对接结果
 * format: json, csv, excel, sdf, pdb, pml, zip
 */
export async function exportDockingResults(taskId: string, format: 'json' | 'csv' | 'excel' | 'sdf' | 'pdb' | 'pml' | 'zip') {
  const backendFormat = format === 'sdf' ? 'sd' : format; // Backend expects 'sd' or 'sdf', 'excel' returns csv

  const response = await fetch(`${API_BASE_URL}/export/${taskId}?format=${backendFormat}`, {
    method: 'GET',
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '导出失败' }));
    throw new Error(error.detail || '导出失败');
  }

  // 触发下载
  const blob = await response.blob();
  const url = window.URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;

  // 决定文件名后缀
  let ext = format;
  if (format === 'excel') ext = 'csv'; // Backend returns CSV for Excel currently
  if (format === 'sdf') ext = 'sdf';
  if (format === 'pml') ext = 'pml';
  if (format === 'zip') ext = 'zip';

  // 从 Content-Disposition 获取文件名，或使用默认
  const contentDisposition = response.headers.get('Content-Disposition');
  let filename = `docking_results_${taskId}.${ext}`;
  if (contentDisposition) {
    const match = contentDisposition.match(/filename="?([^"]+)"?/);
    if (match && match[1]) filename = match[1];
  }

  a.download = filename;
  document.body.appendChild(a);
  a.click();
  window.URL.revokeObjectURL(url);
  document.body.removeChild(a);
}


export interface PointMutationSpec {
  chain: string;
  residue_number: number;
  wild_type: string;
  mutant: string;
  insertion_code?: string;
}

export interface MutationValidationStatus {
  job_id: string;
  parent_task_id: string;
  status: 'pending' | 'processing' | 'redocking' | 'completed' | 'failed';
  success?: boolean | null;
  created_at?: string;
  started_at?: string;
  completed_at?: string;
  error_message?: string | null;
  mutations: Array<PointMutationSpec & { mutation_id?: string }>;
  mutation_manifest?: Record<string, unknown>;
  bundle_available?: boolean;
  result?: {
    comparison?: {
      wt_protocol_score: number;
      mutant_protocol_score: number;
      mutant_minus_wt_protocol_score: number;
      score_unit_label: string;
      score_difference_is_delta_delta_g: false;
      score_scale_comparable_within_matched_protocol: boolean;
      top_pose_receptor_frame_rmsd_angstrom?: number | null;
      interaction_comparison?: {
        source: 'static_top1_geometry_classification';
        preserved: string[];
        lost_from_wt: string[];
        gained_in_mutant: string[];
        wt_contact_count: number;
        mutant_contact_count: number;
        jaccard_similarity?: number | null;
        is_binding_energy_decomposition: false;
      };
      in_place_perturbation?: {
        schema_version: string;
        wt_target_min_dist_angstrom?: number | null;
        mutant_target_min_dist_angstrom?: number | null;
        wt_global_min_dist_angstrom?: number | null;
        mutant_global_min_dist_angstrom?: number | null;
        steric_clash_introduced: boolean;
        target_contacts_wt: string[];
        target_contacts_mutant: string[];
        preserved: string[];
        lost_from_wt: string[];
        gained_in_mutant: string[];
        wt_fixed_vinardo?: number | null;
        mutant_fixed_vinardo?: number | null;
        mutant_minus_wt_fixed_vinardo?: number | null;
        wt_fixed_cnnscore?: number | null;
        mutant_fixed_cnnscore?: number | null;
        mutant_minus_wt_fixed_cnnscore?: number | null;
        wt_fixed_cnnaffinity?: number | null;
        mutant_fixed_cnnaffinity?: number | null;
        mmgbsa_energy_decomposition?: {
          schema_version: string;
          method: string;
          wt_dg_mmgbsa_kcal: number;
          mutant_dg_mmgbsa_kcal: number;
          ddg_mmgbsa_kcal: number;
          wt_vdw_ele_kcal: number;
          mutant_vdw_ele_kcal: number;
          dd_vdw_ele_kcal: number;
          wt_gb_solvation_kcal: number;
          mutant_gb_solvation_kcal: number;
          dd_gb_solvation_kcal: number;
          is_computational_implicit_solvent_estimate: boolean;
        } | null;
        in_place_interpretation: string;
      };
      interpretation: string;
    };
    interpretation_boundary?: string;
  };
}

export async function startMutationValidation(
  taskId: string,
  mutations: PointMutationSpec[],
): Promise<MutationValidationStatus> {
  const response = await fetch(`${API_BASE_URL}/tasks/${taskId}/mutation-validation`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mutations }),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '无法启动虚拟突变验证' }));
    throw new Error(error.detail || '无法启动虚拟突变验证');
  }
  return response.json();
}

export async function getMutationValidation(jobId: string): Promise<MutationValidationStatus> {
  const response = await fetch(`${API_BASE_URL}/mutation-validations/${jobId}`);
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '无法读取虚拟突变验证任务' }));
    throw new Error(error.detail || '无法读取虚拟突变验证任务');
  }
  return response.json();
}

export async function listMutationValidations(taskId: string): Promise<MutationValidationStatus[]> {
  const response = await fetch(`${API_BASE_URL}/tasks/${taskId}/mutation-validations`);
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '无法读取虚拟突变验证历史' }));
    throw new Error(error.detail || '无法读取虚拟突变验证历史');
  }
  const payload = await response.json();
  return payload.jobs ?? [];
}

export async function downloadMutationValidation(jobId: string): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/mutation-validations/${jobId}/download`);
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '无法下载虚拟突变验证包' }));
    throw new Error(error.detail || '无法下载虚拟突变验证包');
  }
  const blob = await response.blob();
  const url = window.URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = `mutation_validation_${jobId}.zip`;
  document.body.appendChild(anchor);
  anchor.click();
  window.URL.revokeObjectURL(url);
  document.body.removeChild(anchor);
}

// ==================== COCONUT 同步 API ====================

export async function fetchCoconutData(compoundId: string): Promise<{
  found: boolean;
  coconut_id?: string;
  common_name?: string;
  synonyms?: string[];
  message: string;
}> {
  const response = await fetch(`${API_BASE_URL}/library/compound/${compoundId}/fetch-coconut`);
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || 'Fetch failed');
  }
  return response.json();
}

export async function syncCoconutBatch(limit: number = 100): Promise<{
  task_id: string;
  message: string;
}> {
  const response = await fetch(`${API_BASE_URL}/library/coconut/sync-batch?limit=${limit}`, {
    method: 'POST',
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || 'Sync start failed');
  }
  return response.json();
}

/**
 * Get the status of the latest running sync task (no ID required)
 */
export async function getLatestCoconutSyncStatus(): Promise<{
  task_id?: string;
  status: string;
  progress?: number;
  updated?: number;
  failed?: number;
  total?: number;
  message: string;
}> {
  const response = await fetch(`${API_BASE_URL}/library/coconut/sync-status?t=${new Date().getTime()}`, { cache: 'no-store' });
  if (!response.ok) throw new Error('Status check failed');
  return response.json();
}

export async function getCoconutSyncStatus(taskId: string): Promise<{
  status: string;
  progress: number;
  updated: number;
  failed: number;
  total: number;
  message: string;
}> {
  const response = await fetch(`${API_BASE_URL}/library/coconut/sync-status/${taskId}?t=${new Date().getTime()}`, { cache: 'no-store' });
  if (!response.ok) throw new Error('Status check failed');
  return response.json();
}

export interface CompoundCitation {
  title: string;
  doi?: string;
  year?: string;
  journal?: string;
  link?: string;
}

export interface CitationsResponse {
  citations: CompoundCitation[];
  source?: string;
  detail?: string;
}

export async function getCompoundCitations(compoundId: string, forceRefresh: boolean = false): Promise<CitationsResponse> {
  const url = `${API_BASE_URL}/library/compound/${compoundId}/citations${forceRefresh ? '?force_refresh=true' : ''}`;
  const response = await fetch(url);
  if (!response.ok) {
    return { citations: [] };
  }
  return response.json();
}

export async function getCompoundIUPACName(compoundId: string): Promise<{ iupac_name: string; source?: string }> {
  try {
    const response = await fetch(`${API_BASE_URL}/library/compound/${compoundId}/iupac-name`);
    if (!response.ok) {
      return { iupac_name: "" };
    }
    return await response.json();
  } catch (e) {
    console.warn('Failed to fetch IUPAC Name:', e);
    return { iupac_name: "" };
  }
}

export interface CompoundClassification {
  chemical_class?: string;
  chemical_sub_class?: string;
  chemical_super_class?: string;
  direct_parent_classification?: string;
  np_classifier_pathway?: string;
  np_classifier_superclass?: string;
  np_classifier_class?: string;
  np_classifier_is_glycoside?: boolean;
  np_likeness?: number;
  source?: string;
  detail?: string;
}

export async function getCompoundClassification(compoundId: string): Promise<CompoundClassification> {
  try {
    const response = await fetch(`${API_BASE_URL}/library/compound/${compoundId}/classification?t=${new Date().getTime()}`);
    if (!response.ok) {
      return { detail: "Failed" };
    }
    return await response.json();
  } catch (e) {
    console.warn('Failed to fetch Classification:', e);
    return { detail: "Network Error" };
  }
}

export interface FilterFacets {
  scaffolds: { name: string; count: number }[];
  taxonomies: { name: string; count: number }[];
  activities: { name: string; count: number }[];
}

export async function getFilterFacets(): Promise<FilterFacets> {
  try {
    const response = await fetch(`${API_BASE_URL}/library/facets`);
    if (!response.ok) return { scaffolds: [], taxonomies: [], activities: [] };
    return await response.json();
  } catch (e) {
    console.warn("Failed to load facets", e);
    return { scaffolds: [], taxonomies: [], activities: [] };
  }
}

/**
 * 同步化合物专利信息
 */
export async function syncCompoundPatents(compoundId: string): Promise<any> {
  const response = await fetch(`${API_BASE_URL}/library/sync-patents/${compoundId}`, {
    method: 'POST'
  });
  if (!response.ok) {
    throw new Error('专利同步请求失败');
  }
  return response.json();
}

/**
 * 懒加载端点：获取重量级分析字段（pharmacophore, propka, similar_compounds）
 * 仅在前端打开对应 Tab 时按需调用，不影响模态框首次打开速度
 */
export async function getResultDetails(taskId: string): Promise<{
  pharmacophore: any;
  propka_analysis: any;
  similar_compounds_analysis: any;
}> {
  const response = await fetch(`${API_BASE_URL}/results/${taskId}/details`);
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取详细分析失败' }));
    throw new Error(error.detail || '获取详细分析失败');
  }
  return response.json();
}

export interface RelaxedComplexResponse {
  available: boolean;
  task_id: string;
  rigid?: {
    receptor_pdb: string;
    receptor_sha256?: string | null;
    ligand_sdf: string;
    ligand_sha256?: string | null;
  };
  relaxed?: {
    receptor_pdb: string;
    receptor_sha256?: string | null;
    ligand_sdf: string;
    ligand_sha256?: string | null;
  };
  relaxation_report?: Record<string, any> | null;
}

export async function getRelaxedComplex(taskId: string): Promise<RelaxedComplexResponse> {
  const response = await fetch(`${API_BASE_URL}/relaxed-complex/${encodeURIComponent(taskId)}`);
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '获取弛豫复合物坐标失败' }));
    throw new Error(error.detail || '获取弛豫复合物坐标失败');
  }
  return response.json();
}

export interface ReceptorModeInspection {
  receptor_path: string;
  recommended_mode: 'holo_cofold_boltz2' | 'standard_docking';
  recommend_holo_cofold: boolean;
  recommendation_reason: string;
  recommendation_reason_en?: string;
  auto_cofactors: string[];
  advisory_cofactors: string[];
  present_heterogens: string[];
  is_predicted_like: boolean;
  mean_bfactor: number | null;
  signals: Array<{ ccd: string; count: number; mode: string; basis: string }>;
}

/**
 * 轻量化靶标微环境与缺失辅因子嗅探
 */
export async function inspectReceptorMode(receptorPath: string): Promise<ReceptorModeInspection> {
  const formData = new FormData();
  formData.append('receptor_path', receptorPath);
  const response = await fetch(`${API_BASE_URL}/inspect-receptor-mode`, {
    method: 'POST',
    body: formData,
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '靶标特征分析失败' }));
    throw new Error(error.detail || '靶标特征分析失败');
  }
  return response.json();
}

/**
 * Holo-First 全息共折叠 + 缺失辅因子自动补全与诱导契合精修
 */
export async function runCofoldDocking(params: {
  receptor_path: string;
  ligandFile: File | null;
  ligandSmiles?: string;
  ligandIsSmiles: boolean;
  cofactors?: string;
  useOpenmmIfd?: boolean;
  samples?: number;
  samplingSteps?: number;
  seed?: number;
  taskName?: string;
}): Promise<{ task_id: string; status: string; mode: string }> {
  const formData = new FormData();
  formData.append('receptor_path', params.receptor_path);
  if (params.taskName) formData.append('task_name', params.taskName);

  if (params.ligandIsSmiles && params.ligandSmiles) {
    formData.append('ligand_input', params.ligandSmiles);
    formData.append('ligand_is_smiles', 'true');
  } else if (params.ligandFile) {
    formData.append('ligand_file', params.ligandFile);
    formData.append('ligand_is_smiles', 'false');
  } else {
    throw new Error('必须提供配体 SDF 文件或 SMILES');
  }

  formData.append('cofactors', (params.cofactors && params.cofactors.trim()) ? params.cofactors.trim() : 'auto');
  formData.append('use_openmm_ifd', params.useOpenmmIfd === false ? 'false' : 'true');
  if (params.samples !== undefined) formData.append('samples', String(params.samples));
  if (params.samplingSteps !== undefined) formData.append('sampling_steps', String(params.samplingSteps));
  if (params.seed !== undefined) formData.append('seed', String(params.seed));

  const response = await fetch(`${API_BASE_URL}/run-cofold-docking`, {
    method: 'POST',
    body: formData,
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: '全息共折叠任务提交失败' }));
    throw new Error(error.detail || '全息共折叠任务提交失败');
  }
  return response.json();
}

// ==================== AgroDock 工作台 API（能力版本 / 示范案例 / 突变扫描 / 四大机制） ====================

export type AgroTierKey = 'fast' | 'standard' | 'pro';

export interface AgroProfileItem {
  key: AgroTierKey;
  name: string;
  label_zh: string;
  label_en?: string;
  short_desc_zh?: string;
  short_desc_en?: string;
  description: string;
  description_en?: string;
  highlights_zh: string[];
  highlights_en?: string[];
  estimated_wall_s: number | string;
  estimated_wall_en?: string;
  estimated_mut_wall_s?: number | string | null;
  estimated_mut_wall_en?: string | null;
  min_vram_gb: number;
  min_ram_gb: number;
  est_disk_gb: number;
  eligible: boolean;
  readiness_status?: 'ready' | 'borderline' | 'blocked';
  blockers: string[];
  blockers_en?: string[];
  borderline_warnings?: string[];
  borderline_warnings_en?: string[];
  missing_engines?: string[];
  install_hint?: string | null;
  docking?: Record<string, any> | null;
  cofold?: Record<string, any> | null;
  mutation?: Record<string, any> | null;
  mut_calibration_policy?: string | null;
  is_recommended: boolean;
  is_effective: boolean;
}

export interface AgroProfilesResponse {
  brand: string;
  schema_version: string;
  recommended_profile: AgroTierKey;
  recommended_name: string;
  effective_profile: AgroTierKey;
  effective_name: string;
  hardware_summary_zh?: string;
  hardware_summary_en?: string;
  degraded: boolean;
  degraded_reasons: string[];
  degraded_reasons_en?: string[];
  hardware: Record<string, any>;
  engines: Record<string, any>;
  profiles: AgroProfileItem[];
}

export interface AgroDemoCaseItem {
  case_id: string;
  category: 'docking' | 'mutation' | 'mechanism' | string;
  pillar?: string | null;
  title: string;
  subtitle: string;
  domain: string;
  recommended_tier: AgroTierKey | string;
  highlights: string[];
  defaults: Record<string, any>;
  files_ready?: boolean;
}

export interface AgroMutationScanResultItem {
  mutation_id: string;
  label: string;
  chain: string;
  residue_number: number;
  wild_type: string;
  mutant: string;
  wall_s: number;
  wt_target_min_dist_A?: number | null;
  mutant_target_min_dist_A?: number | null;
  steric_clash_introduced: boolean;
  binding_axis_ddg_kcal?: number | null;
  catalytic_risk_score?: number | null;
  esm2_neg_llr?: number | null;
  catalytic_geom_disrupted?: boolean;
  catalytic_axis_enabled?: boolean;
  integrated_disruption_score?: number | null;
  mechanism_classification?: string | null;
  delta_vinardo_kcal?: number | null;
  d_cnnaff_pk?: number | null;
  ddg_mmgbsa_kcal?: number | null;
  interpretation?: string | null;
  resistance_risk_level:
    | 'high_resistance_risk'
    | 'moderate_or_catalytic_risk'
    | 'susceptible_or_neutral'
    | 'out_of_binding_domain'
    | string;
  shell_tier?: string | null;
  spatial_zone?: string | null;
  spatial_zone_label_zh?: string | null;
  domain_status?: 'in_binding_pocket' | 'allosteric_boundary' | 'out_of_binding_domain' | string;
  priority_tier?: string | null;
  priority_tier_label_zh?: string | null;
  weak_signal_noise_zone?: boolean;
  flexible_ligand_ifd_warning?: boolean;
  ntsr_followup_recommended?: boolean;
  action_recommendation?: string | null;
  rotatable_bonds?: number | null;
}

export interface AgroMutationGuidanceSummary {
  schema_version?: string;
  counts: {
    total: number;
    tier1: number;
    tier2: number;
    tier3: number;
    out_of_domain: number;
    weak_noise_zone: number;
    flexible_ifd_warnings: number;
  };
  ligand_profile?: {
    rotatable_bonds?: number | null;
    heavy_atoms?: number | null;
    mw?: number | null;
  };
  headline_zh: string;
  triage_rules_zh: string[];
  applicability_boundaries_zh: string[];
  input_qc_checklist_zh?: string[];
  rotation_screening_note_zh?: string;
  tier_selection_note_zh?: string;
  recommended_next_actions: Array<{
    title: string;
    detail: string;
    link_href?: string;
    link_label?: string;
  }>;
}

export interface AgroMutationScanJob {
  job_id: string;
  brand: string;
  tier: AgroTierKey | string;
  tier_name: string;
  source: string;
  allow_local_ifd?: boolean;
  status: 'pending' | 'running' | 'completed' | 'failed' | string;
  created_at: string;
  started_at?: string;
  completed_at?: string;
  total_mutations: number;
  completed_count: number;
  mutations: string[];
  results: AgroMutationScanResultItem[];
  ligand_profile?: {
    rotatable_bonds?: number | null;
    heavy_atoms?: number | null;
    mw?: number | null;
  };
  guidance_summary?: AgroMutationGuidanceSummary;
  error?: string;
}

export type AgroMechPillar = 'selectivity' | 'microstate' | 'covalent' | 'metabolism';

export interface AgroMechAuditGuidance {
  headline_zh: string;
  verdict_zh: string;
  action_items: string[];
  boundaries_zh: string[];
  cross_links?: Array<{ label: string; href: string }>;
}

export interface AgroMechAuditResponse {
  brand: string;
  pillar: AgroMechPillar;
  tier: AgroTierKey | string;
  tier_name: string;
  demo_case_id?: string | null;
  auto_docked?: boolean;
  wall_s?: number;
  docked_pose_sdf?: string | null;
  summary: Record<string, any>;
  guidance?: AgroMechAuditGuidance;
  membrane_context?: Record<string, any>;
  selectivity?: Record<string, any>;
  active_state?: Record<string, any>;
  control_state?: Record<string, any>;
  covalent_applicability?: Record<string, any>;
  covalent_nac?: Record<string, any>;
  cyp_metabolism_som?: Record<string, any>;
  agro_trust_gate?: Record<string, any>;
}

export async function getAgroProfiles(tier?: AgroTierKey): Promise<AgroProfilesResponse> {
  const qs = tier ? `?tier=${encodeURIComponent(tier)}` : '';
  const response = await fetch(`${API_BASE_URL}/agro/profiles${qs}`);
  if (!response.ok) {
    throw new Error('获取 AgroDock 能力档位失败');
  }
  return response.json();
}

export async function listAgroDemoCases(category?: string): Promise<{ brand: string; count: number; cases: AgroDemoCaseItem[] }> {
  const qs = category ? `?category=${encodeURIComponent(category)}` : '';
  const response = await fetch(`${API_BASE_URL}/agro/demo-cases${qs}`);
  if (!response.ok) {
    throw new Error('获取 AgroDock 示范案例列表失败');
  }
  return response.json();
}

export async function getAgroDemoCaseFile(caseId: string, kind: string = 'receptor'): Promise<{
  case_id: string;
  kind: string;
  filename: string;
  content: string;
}> {
  const response = await fetch(`${API_BASE_URL}/agro/demo-cases/${encodeURIComponent(caseId)}/file?kind=${encodeURIComponent(kind)}`);
  if (!response.ok) {
    const err = await response.json().catch(() => ({ detail: '加载示范案例文件失败' }));
    throw new Error(err.detail || '加载示范案例文件失败');
  }
  return response.json();
}

export async function startAgroMutationScan(params: {
  mutations: string;
  tier: AgroTierKey;
  demoCaseId?: string;
  allowLocalIfd?: boolean;
  enableCatalyticAxis?: boolean;
  wtReceptorFile?: File | null;
  wtPoseFile?: File | null;
}): Promise<AgroMutationScanJob> {
  const formData = new FormData();
  formData.append('mutations', params.mutations);
  formData.append('tier', params.tier);
  if (params.demoCaseId) formData.append('demo_case_id', params.demoCaseId);
  formData.append('allow_local_ifd', params.allowLocalIfd ? 'true' : 'false');
  formData.append('enable_catalytic_axis', params.enableCatalyticAxis !== false ? 'true' : 'false');
  if (params.wtReceptorFile) formData.append('wt_receptor_file', params.wtReceptorFile);
  if (params.wtPoseFile) formData.append('wt_pose_file', params.wtPoseFile);

  const response = await fetch(`${API_BASE_URL}/agro/mutation-scan`, {
    method: 'POST',
    body: formData,
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({ detail: '提交突变扫描任务失败' }));
    throw new Error(err.detail || '提交突变扫描任务失败');
  }
  return response.json();
}

export async function getAgroMutationScan(jobId: string): Promise<AgroMutationScanJob> {
  const response = await fetch(`${API_BASE_URL}/agro/mutation-scan/${encodeURIComponent(jobId)}`);
  if (!response.ok) {
    const err = await response.json().catch(() => ({ detail: '查询突变扫描任务失败' }));
    throw new Error(err.detail || '查询突变扫描任务失败');
  }
  return response.json();
}

export async function listAgroMutationScans(): Promise<{ brand: string; scans: AgroMutationScanJob[] }> {
  const response = await fetch(`${API_BASE_URL}/agro/mutation-scans`);
  if (!response.ok) {
    throw new Error('获取历史突变扫描列表失败');
  }
  return response.json();
}

export async function downloadAgroMutationReport(
  jobId: string,
  format: 'html' | 'md' = 'html',
  lang: 'zh' | 'en' = 'zh',
): Promise<void> {
  const response = await fetch(
    `${API_BASE_URL}/agro/mutation-scan/${encodeURIComponent(jobId)}/report?format=${encodeURIComponent(format)}&lang=${encodeURIComponent(lang)}`,
  );
  if (!response.ok) {
    const err = await response.json().catch(() => ({ detail: '导出抗药性机制报告失败' }));
    throw new Error(err.detail || '导出抗药性机制报告失败');
  }
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `agrodock_mutation_report_${jobId}_${lang}.${format}`;
  a.click();
  URL.revokeObjectURL(url);
}

export async function runAgroMechAudit(params: {
  pillar: AgroMechPillar;
  tier: AgroTierKey;
  lang?: 'zh' | 'en';
  demoCaseId?: string;
  runMmgbsa?: boolean;
  receptorFile?: File | null;
  ligandFile?: File | null;
  nontargetReceptorFile?: File | null;
  controlLigandFile?: File | null;
}): Promise<AgroMechAuditResponse> {
  const formData = new FormData();
  formData.append('pillar', params.pillar);
  formData.append('tier', params.tier);
  if (params.lang) formData.append('lang', params.lang);
  if (params.demoCaseId) formData.append('demo_case_id', params.demoCaseId);
  formData.append('run_mmgbsa', params.runMmgbsa ? 'true' : 'false');
  if (params.receptorFile) formData.append('receptor_file', params.receptorFile);
  if (params.ligandFile) formData.append('ligand_file', params.ligandFile);
  if (params.nontargetReceptorFile) formData.append('nontarget_receptor_file', params.nontargetReceptorFile);
  if (params.controlLigandFile) formData.append('control_ligand_file', params.controlLigandFile);

  const response = await fetch(`${API_BASE_URL}/agro/mech-audit`, {
    method: 'POST',
    body: formData,
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({ detail: '四大机制物理审计失败' }));
    throw new Error(err.detail || '四大机制物理审计失败');
  }
  return response.json();
}

export interface ValidateSmilesResponse {
  valid: boolean;
  canonical_smiles?: string;
  formula?: string;
  mw?: number;
  logp?: number;
  hbd?: number;
  hba?: number;
  rotatable_bonds?: number;
  ring_count?: number;
  heavy_atoms?: number;
  svg?: string;
  error?: string;
}

export async function validateSmiles(smiles: string): Promise<ValidateSmilesResponse> {
  const response = await fetch(`${API_BASE_URL}/validate-smiles`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ smiles }),
  });
  if (!response.ok) {
    return { valid: false, error: `校验请求失败 (HTTP ${response.status})` };
  }
  return response.json();
}

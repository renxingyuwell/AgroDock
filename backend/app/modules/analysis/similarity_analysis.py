# -*- coding: utf-8 -*-
"""
天然产物相似化合物分析服务（v2 — 68万库版）

核心改进：
1. 数据源：compound_db.csv (7.3万) → compounds.db SQLite (68.9万 COCONUT+NPASS)
2. 结果维度：新增 NP分类、来源物种、已知活性、PAINS警报、骨架分析、Lipinski
3. 性能：pickle 磁盘缓存 + BulkTanimotoSimilarity 向量化（689k @ < 3s）
4. 缓存失效：通过 compounds 表 MAX(updated_at) + COUNT 双重校验

设计原则：进程内全局单例，pkl 跨重启持久化，异步后台预热。
"""

import json
import logging
import pickle
import sqlite3
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ── 路径配置 ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
COMPOUNDS_DB_PATH = BASE_DIR / "data" / "compounds.db"         # 68万天然产物 SQLite
FP_CACHE_PATH     = BASE_DIR / "np_fp_cache.pkl"               # 指纹磁盘缓存（全量）
CACHE_META_PATH   = BASE_DIR / "np_fp_cache_meta.json"         # 缓存元信息（过期校验）


# ── 数据结构 ──────────────────────────────────────────────────────────────

@dataclass
class SimilarCompound:
    """天然产物相似化合物完整数据结构"""
    compound_id: str
    name: str
    smiles: str
    similarity: float               # Tanimoto 相似度 (0~1)

    # 理化性质
    mw: Optional[float] = None
    clogp: Optional[float] = None
    hba: Optional[int]   = None
    hbd: Optional[int]   = None
    tpsa: Optional[float] = None
    rotatable_bonds: Optional[int] = None

    # 天然产物分类（NPClassifier）
    np_classifier_pathway:   Optional[str] = None   # 萜类 / 生物碱 / 聚酮 / …
    np_classifier_superclass: Optional[str] = None
    np_classifier_class:     Optional[str] = None

    # 来源物种（NPASS 物种信息）
    taxonomy_kingdom: Optional[str] = None   # Viridiplantae / Fungi / …
    taxonomy_family:  Optional[str] = None
    taxonomy_genus:   Optional[str] = None
    taxonomy_species: Optional[str] = None

    # 活性与安全性
    known_activities:  Optional[str] = None  # NPASS 活性数据（逗号分隔）
    pains_flag:        bool = False           # PAINS 结构警报
    np_likeness_score: Optional[float] = None

    # 数据溯源
    library_id:    Optional[str] = None
    coconut_url:   Optional[str] = None      # https://coconut.naturalproducts.net/compound/CNP…
    npass_id:      Optional[str] = None      # NPASS ID
    annotation_level: Optional[int] = None  # 注释质量 L1-L5

    # 骨架分析
    scaffold_smiles: Optional[str] = None
    scaffold_match:  bool = False            # 是否与查询分子共享 Bemis-Murcko 骨架

    # 成药性快速评估
    lipinski_ok: bool = True                 # MW<500, LogP<5, HBD≤5, HBA≤10
    lipinski_violations: int = 0

    # 保留字段（前端兼容旧版本）
    qed_score:          Optional[float] = None
    binding_prediction: Optional[str]   = None   # 不再使用，保留向后兼容
    prediction_rationale: Optional[str] = None
    source_file:          Optional[str] = None

    # 2D 结构 SVG（RDKit 生成，前端可直接渲染）
    svg_2d: Optional[str] = None


@dataclass
class SimilarityAnalysisResult:
    """相似性分析汇总结果"""
    query_smiles:              str
    total_compounds_searched:  int
    similar_compounds:         List[SimilarCompound] = field(default_factory=list)
    analysis_summary:          Optional[str] = None
    top_recommendation:        Optional[str] = None
    elapsed_time_ms:           Optional[float] = None
    # 统计摘要
    np_pathway_distribution:   Dict[str, int] = field(default_factory=dict)
    kingdom_distribution:      Dict[str, int] = field(default_factory=dict)
    scaffold_match_count:      int = 0
    with_known_activity_count: int = 0


# ── 缓存元信息 ─────────────────────────────────────────────────────────────

def _get_db_fingerprint() -> Optional[Dict]:
    """
    获取 compounds.db 的快速指纹（行数 + MAX updated_at）。
    用于判断缓存是否失效。
    """
    if not COMPOUNDS_DB_PATH.exists():
        return None
    try:
        conn = sqlite3.connect(str(COMPOUNDS_DB_PATH), timeout=10)
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*), MAX(updated_at) FROM compounds WHERE smiles IS NOT NULL AND smiles != ''")
        row = cur.fetchone()
        conn.close()
        return {"count": row[0], "max_updated": row[1]}
    except Exception as e:
        logger.warning(f"[NP相似] 读取DB指纹失败: {e}")
        return None


def _is_cache_valid() -> bool:
    """校验 pkl 缓存是否仍与数据库一致"""
    if not FP_CACHE_PATH.exists() or not CACHE_META_PATH.exists():
        return False
    try:
        with open(CACHE_META_PATH, "r") as f:
            saved_meta = json.load(f)
        current = _get_db_fingerprint()
        return (
            current is not None
            and saved_meta.get("count") == current["count"]
            and saved_meta.get("max_updated") == current["max_updated"]
        )
    except Exception:
        return False


def _save_cache_meta(meta: Dict):
    try:
        with open(CACHE_META_PATH, "w") as f:
            json.dump(meta, f)
    except Exception as e:
        logger.warning(f"[NP相似] 写入缓存元信息失败: {e}")


# ── 核心分析器 ─────────────────────────────────────────────────────────────

class NaturalProductSimilarityAnalyzer:
    """
    天然产物相似化合物分析器 — 进程内单例

    数据源: compounds.db SQLite（689,701 化合物，COCONUT + NPASS）
    缓存:   np_fp_cache.pkl（Morgan ECFP4 2048位指纹 + 元数据）
    搜索:   DataStructs.BulkTanimotoSimilarity（向量化，689k @ ~1-2s）
    """

    def __init__(self):
        self._fingerprints: Optional[List] = None
        self._compounds:    Optional[List[Dict]] = None
        self._smiles_list:  Optional[List[str]]  = None
        self._loaded:       bool = False

    # ── 加载/缓存 ───────────────────────────────────────────────────────────

    def _try_load_pkl(self) -> bool:
        if not _is_cache_valid():
            return False
        try:
            t0 = time.time()
            with open(FP_CACHE_PATH, "rb") as f:
                data = pickle.load(f)
            self._fingerprints = data["fingerprints"]
            self._compounds    = data["compounds"]
            self._smiles_list  = data["smiles_list"]
            n = len(self._fingerprints)
            logger.info(f"[NP相似] pkl 缓存加载完成: {n:,} 个化合物，耗时 {(time.time()-t0)*1000:.0f}ms")
            return True
        except Exception as e:
            logger.warning(f"[NP相似] pkl 缓存读取失败: {e}，将重建")
            return False

    def _build_cache_from_db(self) -> None:
        """从 compounds.db 全量读取并计算 ECFP4 指纹，保存 pkl 缓存"""
        if not COMPOUNDS_DB_PATH.exists():
            logger.debug(f"[NP相似] 可选天然产物库未配置: {COMPOUNDS_DB_PATH}")
            return

        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
        except ImportError:
            logger.error("[NP相似] RDKit 不可用")
            return

        logger.info("[NP相似] 开始重建天然产物指纹缓存（首次约需 2-8 分钟）…")
        t0 = time.time()

        fingerprints: List = []
        compounds:    List[Dict] = []
        smiles_list:  List[str]  = []

        # 批量从 SQLite 读取（避免一次性全量加载 ~1.3GB 内存）
        BATCH = 5000
        conn = sqlite3.connect(str(COMPOUNDS_DB_PATH), timeout=30)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()

        # 只拉取需要的列，减少传输量
        COLS = """id, library_id, name, smiles, mw, clogp, hba, hbd, tpsa,
                  rotatable_bonds, np_likeness_score, np_likeness_level,
                  taxonomy_kingdom, taxonomy_family, taxonomy_genus, taxonomy_species,
                  pains_flag, annotation_level, scaffold_smiles, data"""
        cur.execute(f"SELECT {COLS} FROM compounds WHERE smiles IS NOT NULL AND smiles != ''")

        processed = 0
        skipped   = 0

        while True:
            rows = cur.fetchmany(BATCH)
            if not rows:
                break

            for row in rows:
                smiles = (row["smiles"] or "").strip()
                if not smiles:
                    continue

                try:
                    mol = Chem.MolFromSmiles(smiles)
                    if mol is None:
                        skipped += 1
                        continue
                    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
                except Exception:
                    skipped += 1
                    continue

                # 解析 data JSON 字段
                data_field: Dict = {}
                try:
                    raw = row["data"]
                    if raw:
                        data_field = json.loads(raw) if isinstance(raw, str) else dict(raw)
                except Exception:
                    pass

                # 构建元数据记录（只保留搜索需要的字段，控制内存）
                rec = {
                    "id":               row["id"],
                    "library_id":       row["library_id"] or "",
                    "name":             row["name"] or "",
                    "mw":               _f(row["mw"]),
                    "clogp":            _f(row["clogp"]),
                    "hba":              _i(row["hba"]),
                    "hbd":              _i(row["hbd"]),
                    "tpsa":             _f(row["tpsa"]),
                    "rotatable_bonds":  _i(row["rotatable_bonds"]),
                    "np_likeness_score": _f(row["np_likeness_score"]),
                    "taxonomy_kingdom": row["taxonomy_kingdom"] or "",
                    "taxonomy_family":  row["taxonomy_family"]  or "",
                    "taxonomy_genus":   row["taxonomy_genus"]   or "",
                    "taxonomy_species": row["taxonomy_species"] or "",
                    "pains_flag":       bool(row["pains_flag"]),
                    "annotation_level": _i(row["annotation_level"]),
                    "scaffold_smiles":  row["scaffold_smiles"]  or "",
                    # 从 data JSON 提取常用字段
                    "np_classifier_pathway":    data_field.get("np_classifier_pathway", "") or data_field.get("classification", {}).get("pathway", "") if isinstance(data_field.get("classification"), dict) else data_field.get("np_classifier_pathway", ""),
                    "np_classifier_superclass": data_field.get("np_classifier_superclass", ""),
                    "np_classifier_class":      data_field.get("np_classifier_class", ""),
                    "known_activities":         data_field.get("known_activities", "") or data_field.get("npass_activities", ""),
                    "npass_id":                 data_field.get("npass_id", ""),
                    "coconut_id":               data_field.get("coconut_id", ""),
                }

                fingerprints.append(fp)
                compounds.append(rec)
                smiles_list.append(smiles)
                processed += 1

            if processed % 50000 == 0 and processed > 0:
                elapsed = time.time() - t0
                rate = processed / elapsed
                logger.info(
                    f"[NP相似] 已处理 {processed:,} 个化合物，"
                    f"耗时 {elapsed:.1f}s，速率 {rate:.0f} 个/s"
                )

            # 每 5000 条休眠 30ms，避免 CPU 长期满负荷影响其他服务
            if processed % 5000 == 0 and processed > 0:
                time.sleep(0.03)

        conn.close()

        if not fingerprints:
            logger.error("[NP相似] 未能从 compounds.db 加载任何化合物")
            return

        # 保存 pkl
        logger.info(f"[NP相似] 正在序列化 {len(fingerprints):,} 个指纹到磁盘…")
        try:
            with open(FP_CACHE_PATH, "wb") as f:
                pickle.dump(
                    {"fingerprints": fingerprints, "compounds": compounds, "smiles_list": smiles_list},
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
        except Exception as e:
            logger.error(f"[NP相似] pkl 写入失败: {e}")
            return

        # 更新元信息
        db_meta = _get_db_fingerprint() or {}
        _save_cache_meta(db_meta)

        self._fingerprints = fingerprints
        self._compounds    = compounds
        self._smiles_list  = smiles_list

        total_s = time.time() - t0
        logger.info(
            f"[NP相似] 指纹缓存重建完成: {len(fingerprints):,} 个化合物，"
            f"跳过 {skipped:,}，总耗时 {total_s:.1f}s，写入 {FP_CACHE_PATH}"
        )

    def ensure_loaded(self) -> bool:
        """确保指纹数据已加载（内存缓存 → pkl → 重建）"""
        if self._loaded and self._fingerprints:
            return True
        if self._try_load_pkl():
            self._loaded = True
            return True
        self._build_cache_from_db()
        self._loaded = bool(self._fingerprints)
        return self._loaded

    def warmup(self) -> None:
        """FastAPI 启动时后台预热。若缓存已有效则几乎零开销（< 10s 反序列化）。"""
        # 快速判断：若 pkl 有效则直接加载，跳过重建通知
        if _is_cache_valid() and FP_CACHE_PATH.exists():
            cache_mb = FP_CACHE_PATH.stat().st_size / 1_048_576
            logger.info(
                f"[NP相似] 检测到有效指纹缓存 ({cache_mb:.0f} MB)，后台加载中…"
            )
        else:
            logger.info(
                "[NP相似] 首次启动或缓存失效，将在后台重建天然产物指纹缓存 "
                "（69万分子，约需 5-10 分钟，期间 CPU 占用较高）…"
            )

        import threading
        def _do():
            try:
                ok = self.ensure_loaded()
                n = len(self._fingerprints) if self._fingerprints else 0
                logger.info(f"[NP相似] 预热{'成功' if ok else '失败'}，共 {n:,} 个化合物")
            except Exception as e:
                logger.warning(f"[NP相似] 预热失败（不影响对接）: {e}")
        threading.Thread(target=_do, daemon=True, name="np_sim_warmup").start()

    # ── 搜索核心 ─────────────────────────────────────────────────────────────

    def _bulk_tanimoto(self, query_smiles: str, threshold: float, top_n: int) -> List[Tuple[int, float]]:
        """BulkTanimotoSimilarity 向量化搜索"""
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem, DataStructs
        except ImportError:
            return []

        mol = Chem.MolFromSmiles(query_smiles)
        if mol is None:
            logger.warning(f"[NP相似] 无法解析查询 SMILES: {query_smiles[:60]}")
            return []

        qfp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        sims = DataStructs.BulkTanimotoSimilarity(qfp, self._fingerprints)

        results = [(i, s) for i, s in enumerate(sims) if s >= threshold]
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_n]

    def _get_query_scaffold(self, smiles: str) -> Optional[str]:
        """提取查询分子的 Bemis-Murcko 骨架 SMILES"""
        try:
            from rdkit import Chem
            from rdkit.Chem.Scaffolds import MurckoScaffold
            mol = Chem.MolFromSmiles(smiles)
            if mol:
                scaffold = MurckoScaffold.GetScaffoldForMol(mol)
                return Chem.MolToSmiles(scaffold) if scaffold else None
        except Exception:
            pass
        return None

    def _check_lipinski(self, rec: Dict) -> Tuple[bool, int]:
        """快速 Lipinski 规则检查"""
        violations = 0
        mw   = rec.get("mw")   or 0
        logp = rec.get("clogp") or 0
        hbd  = rec.get("hbd")   or 0
        hba  = rec.get("hba")   or 0
        if mw   > 500: violations += 1
        if logp > 5:   violations += 1
        if hbd  > 5:   violations += 1
        if hba  > 10:  violations += 1
        return violations == 0, violations

    def _build_coconut_url(self, rec: Dict) -> Optional[str]:
        cid = rec.get("coconut_id") or ""
        if cid and cid.startswith("CNP"):
            return f"https://coconut.naturalproducts.net/compound/{cid}"
        return None

    # ── 高性能纯净检索接口 (用于 API 分页预过滤) ───────────────────────────

    def search_similarity_ids(self, query_smiles: str, threshold: float = 0.4, top_n: int = 2000) -> List[Tuple[str, float]]:
        """
        纯净接口：仅返回满足相似度阈值的 (compound_id, similarity) 列表。
        性能极高，用于 API 路由先查 ID 再过 SQL 的模式。
        """
        if not self.ensure_loaded():
            return []
        
        hits = self._bulk_tanimoto(query_smiles, threshold, top_n)
        return [(self._compounds[idx]["id"], score) for idx, score in hits]
        
    def search_substructure_ids(self, substructure_smarts: str, top_n: int = 2000) -> List[Tuple[str, float]]:
        """
        纯净接口：仅返回满足子结构匹配的 (compound_id, dummy_score) 列表。
        使用内存字符串遍历进行加速，避免拖拽完整数据库。
        """
        if not self.ensure_loaded():
            return []
            
        try:
            from rdkit import Chem
            query = Chem.MolFromSmarts(substructure_smarts)
            if not query:
                return []
        except:
            return []
            
        results = []
        # 直接遍历内存中的 SMILES，这虽然是单线程但没有任何数据库 I/O 开销
        for idx, smi in enumerate(self._smiles_list):
            if not smi: continue
            mol = Chem.MolFromSmiles(smi)
            if mol and mol.HasSubstructMatch(query):
                results.append((self._compounds[idx]["id"], 1.0))
                if len(results) >= top_n:
                    break
        return results

    # ── 公共接口 ─────────────────────────────────────────────────────────────

    def find_similar_compounds(
        self,
        query_smiles: str,
        top_n:        int   = 15,
        threshold:    float = 0.4,
        query_properties: Optional[Dict] = None,
    ) -> SimilarityAnalysisResult:
        """
        在天然产物库（68万）中搜索与查询配体相似的化合物。

        Args:
            query_smiles: 查询配体 SMILES
            top_n:        最多返回结果数（默认15）
            threshold:    Tanimoto 阈值（默认0.4，降低以利用大库优势）
            query_properties: 查询配体理化性质（可选）

        Returns:
            SimilarityAnalysisResult（包含高科学价值的命中信息）
        """
        t0 = time.time()

        if not self.ensure_loaded():
            return SimilarityAnalysisResult(
                query_smiles=query_smiles,
                total_compounds_searched=0,
                analysis_summary="天然产物库未能加载，请检查 compounds.db 是否存在"
            )

        n_total = len(self._fingerprints)
        logger.info(f"[NP相似] 开始搜索: SMILES={query_smiles[:50]}…, 库={n_total:,}, 阈值={threshold}")

        # 查询分子骨架（Bemis-Murcko）
        query_scaffold = self._get_query_scaffold(query_smiles)

        # 向量化 Tanimoto 搜索
        t_search = time.time()
        hits = self._bulk_tanimoto(query_smiles, threshold, top_n * 3)  # 过采样后筛选
        logger.info(
            f"[NP相似] BulkTanimoto 完成: {len(hits)} 个候选，"
            f"耗时 {(time.time()-t_search)*1000:.0f}ms"
        )

        # 构建结果
        result_list: List[SimilarCompound] = []
        np_pathway_dist: Dict[str, int] = {}
        kingdom_dist:    Dict[str, int] = {}
        scaffold_match_count = 0
        with_activity_count  = 0

        for idx, sim in hits[:top_n]:
            rec = self._compounds[idx]
            smi = self._smiles_list[idx]

            lipinski_ok, violations = self._check_lipinski(rec)
            scaffold = rec.get("scaffold_smiles") or ""
            scaffold_match = bool(
                query_scaffold and scaffold and scaffold == query_scaffold
            )
            if scaffold_match:
                scaffold_match_count += 1

            coconut_url = self._build_coconut_url(rec)
            known_activities = rec.get("known_activities") or ""

            if known_activities:
                with_activity_count += 1

            pathway = rec.get("np_classifier_pathway") or ""
            kingdom = rec.get("taxonomy_kingdom") or "未知"

            if pathway:
                np_pathway_dist[pathway] = np_pathway_dist.get(pathway, 0) + 1
            if kingdom:
                kingdom_dist[kingdom] = kingdom_dist.get(kingdom, 0) + 1

            # 生成 2D SVG（仅对前 8 个化合物生成以控制性能）
            svg_2d = _smiles_to_svg(smi) if len(result_list) < 8 else None

            result_list.append(SimilarCompound(
                compound_id=rec.get("id", ""),
                name=rec.get("name", ""),
                smiles=smi,
                similarity=round(sim, 4),
                mw=rec.get("mw"),
                clogp=rec.get("clogp"),
                hba=rec.get("hba"),
                hbd=rec.get("hbd"),
                tpsa=rec.get("tpsa"),
                rotatable_bonds=rec.get("rotatable_bonds"),
                np_classifier_pathway=pathway or None,
                np_classifier_superclass=rec.get("np_classifier_superclass") or None,
                np_classifier_class=rec.get("np_classifier_class") or None,
                taxonomy_kingdom=rec.get("taxonomy_kingdom") or None,
                taxonomy_family=rec.get("taxonomy_family") or None,
                taxonomy_genus=rec.get("taxonomy_genus") or None,
                taxonomy_species=rec.get("taxonomy_species") or None,
                known_activities=known_activities or None,
                pains_flag=bool(rec.get("pains_flag")),
                np_likeness_score=rec.get("np_likeness_score"),
                library_id=rec.get("library_id"),
                coconut_url=coconut_url,
                npass_id=rec.get("npass_id") or None,
                annotation_level=rec.get("annotation_level"),
                scaffold_smiles=scaffold or None,
                scaffold_match=scaffold_match,
                lipinski_ok=lipinski_ok,
                lipinski_violations=violations,
                # 向后兼容字段
                qed_score=None,
                binding_prediction="高" if sim >= 0.7 else ("中" if sim >= 0.5 else "低"),
                prediction_rationale=_build_rationale(sim, scaffold_match, known_activities, pathway),
                source_file=rec.get("library_id"),
                svg_2d=svg_2d,
            ))

        elapsed_ms = (time.time() - t0) * 1000

        # 生成汇总文案
        summary = _build_summary(
            n_total=n_total,
            n_hits=len(hits),
            n_shown=len(result_list),
            threshold=threshold,
            scaffold_match_count=scaffold_match_count,
            with_activity_count=with_activity_count,
            elapsed_ms=elapsed_ms,
        )

        top_rec = None
        if result_list:
            best = result_list[0]
            top_rec = (
                f"最相似: {best.name or best.compound_id} "
                f"(Tanimoto {best.similarity:.0%})"
                + (f"，类别: {best.np_classifier_pathway}" if best.np_classifier_pathway else "")
                + (f"，已知活性: {best.known_activities[:60]}" if best.known_activities else "")
            )

        logger.info(f"[NP相似] 分析完成: {summary}")

        return SimilarityAnalysisResult(
            query_smiles=query_smiles,
            total_compounds_searched=n_total,
            similar_compounds=result_list,
            analysis_summary=summary,
            top_recommendation=top_rec,
            elapsed_time_ms=elapsed_ms,
            np_pathway_distribution=np_pathway_dist,
            kingdom_distribution=kingdom_dist,
            scaffold_match_count=scaffold_match_count,
            with_known_activity_count=with_activity_count,
        )


# ── 辅助函数 ──────────────────────────────────────────────────────────────

def _smiles_to_svg(smiles: str, width: int = 200, height: int = 160) -> Optional[str]:
    """
    将 SMILES 转换为 SVG 字符串（RDKit MolDraw2DSVG）。
    返回紧凑的 SVG 字符串（去掉 XML 头），前端可直接 dangerouslySetInnerHTML 渲染。
    """
    try:
        from rdkit import Chem
        from rdkit.Chem.Draw import rdMolDraw2D

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        # 生成 2D 坐标
        from rdkit.Chem import AllChem
        from rdkit.Chem import rdDepictor
        rdDepictor.SetPreferCoordGen(True)
        rdDepictor.Compute2DCoords(mol)

        drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
        opts = drawer.drawOptions()
        # 透明背景
        opts.clearBackground = True
        # 强制细化键线宽度，防止复杂分子双键糊在一起
        opts.bondLineWidth = 1
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()
        # 去掉 XML 声明头，只保留 <svg> 标签
        svg = svg[svg.find('<svg'):] if '<svg' in svg else svg
        return svg
    except Exception:
        return None


def _f(v) -> Optional[float]:
    try:
        return float(v) if v is not None else None
    except Exception:
        return None

def _i(v) -> Optional[int]:
    try:
        return int(float(v)) if v is not None else None
    except Exception:
        return None

def _build_rationale(sim: float, scaffold_match: bool, known_activities: str, pathway: str) -> str:
    parts = []
    if sim >= 0.8:
        parts.append(f"高结构相似度 ({sim:.0%})")
    elif sim >= 0.6:
        parts.append(f"中等结构相似度 ({sim:.0%})")
    else:
        parts.append(f"结构相似度 ({sim:.0%})")
    if scaffold_match:
        parts.append("共享骨架")
    if pathway:
        parts.append(pathway)
    if known_activities:
        acts = known_activities.split(",")
        parts.append(f"已知活性: {acts[0].strip()}")
    return "；".join(parts) if parts else "基于结构相似性"

def _build_summary(
    n_total: int, n_hits: int, n_shown: int,
    threshold: float, scaffold_match_count: int,
    with_activity_count: int, elapsed_ms: float
) -> str:
    s = f"在 {n_total:,} 个天然产物（COCONUT+NPASS 联合库）中搜索，"
    s += f"找到 {n_hits} 个 Tanimoto ≥ {threshold:.0%} 的相似化合物"
    if n_shown < n_hits:
        s += f"，展示前 {n_shown} 个"
    extras = []
    if scaffold_match_count > 0:
        extras.append(f"{scaffold_match_count} 个共享骨架")
    if with_activity_count > 0:
        extras.append(f"{with_activity_count} 个有已知活性记录")
    if extras:
        s += f"（其中 {'、'.join(extras)}）"
    s += f" [搜索耗时 {elapsed_ms:.0f}ms]"
    return s


# ── 全局单例 ──────────────────────────────────────────────────────────────

_GLOBAL_ANALYZER = NaturalProductSimilarityAnalyzer()


def get_analyzer() -> NaturalProductSimilarityAnalyzer:
    return _GLOBAL_ANALYZER


def warmup_cache() -> None:
    """FastAPI lifespan 启动时调用"""
    _GLOBAL_ANALYZER.warmup()


def analyze_similar_compounds(
    query_smiles:      str,
    top_n:             int   = 15,
    threshold:         float = 0.4,
    query_properties:  Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    便捷接口：返回可直接 JSON 序列化的字典。

    对接 docking.py 中的调用 (signature 向后兼容)：
        r = analyze_similar_compounds(query_smiles=smiles, top_n=15, threshold=0.4)
    """
    result = _GLOBAL_ANALYZER.find_similar_compounds(
        query_smiles=query_smiles,
        top_n=top_n,
        threshold=threshold,
        query_properties=query_properties,
    )
    compounds_dicts = []
    for c in result.similar_compounds:
        d = asdict(c)
        # 清理 None 以减少 JSON 体积
        compounds_dicts.append({k: v for k, v in d.items() if v is not None or k in (
            "pains_flag", "scaffold_match", "lipinski_ok", "lipinski_violations",
            "similarity", "compound_id", "name", "smiles",
        )})
    return {
        "query_smiles":               result.query_smiles,
        "total_compounds_searched":   result.total_compounds_searched,
        "similar_compounds":          compounds_dicts,
        "analysis_summary":           result.analysis_summary,
        "top_recommendation":         result.top_recommendation,
        "elapsed_time_ms":            result.elapsed_time_ms,
        "np_pathway_distribution":    result.np_pathway_distribution,
        "kingdom_distribution":       result.kingdom_distribution,
        "scaffold_match_count":       result.scaffold_match_count,
        "with_known_activity_count":  result.with_known_activity_count,
    }

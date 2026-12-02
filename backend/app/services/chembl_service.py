# -*- coding: utf-8 -*-
"""
ChEMBL REST API 服务
用于查询靶点的已知活性配体数据

API 文档: https://www.ebi.ac.uk/chembl/api/data/
"""
import requests
import logging
import time
from typing import Optional, Dict, Any, List
from functools import lru_cache

logger = logging.getLogger(__name__)

CHEMBL_BASE_URL = "https://www.ebi.ac.uk/chembl/api/data"
DEFAULT_TIMEOUT = 15
DEFAULT_HEADERS = {"User-Agent": "AgroDock-Platform/1.0", "Accept": "application/json"}


class ChEMBLService:
    """ChEMBL REST API 服务类，提供靶点配体活性数据查询"""

    def get_target_info(self, chembl_target_id: str) -> Optional[Dict[str, Any]]:
        """
        获取 ChEMBL 靶点详细信息
        Args:
            chembl_target_id: e.g. "CHEMBL2047"
        """
        try:
            url = f"{CHEMBL_BASE_URL}/target/{chembl_target_id}.json"
            resp = requests.get(url, timeout=DEFAULT_TIMEOUT, headers=DEFAULT_HEADERS)
            if resp.status_code == 200:
                return resp.json()
            logger.warning(f"ChEMBL target info failed: {resp.status_code} for {chembl_target_id}")
        except Exception as e:
            logger.error(f"ChEMBL get_target_info error: {e}")
        return None

    def get_ligand_activities(
        self,
        chembl_target_id: str,
        max_results: int = 20,
        min_pchembl: float = 5.0,
        standard_type: str = "IC50"
    ) -> Dict[str, Any]:
        """
        查询靶点的配体活性数据（真实 ChEMBL 数据）

        Args:
            chembl_target_id: ChEMBL 靶点 ID，如 "CHEMBL2047"
            max_results: 返回最大配体数量
            min_pchembl: 最低 pChEMBL 值（过滤弱活性）
            standard_type: 活性测定类型（IC50/Ki/Kd/EC50）

        Returns:
            {
                "median_pchembl": float,
                "avg_mw": float,
                "ligand_count": int,
                "ligands": [...],
                "error": None
            }
        """
        result = {
            "median_pchembl": None,
            "avg_mw": None,
            "ligand_count": 0,
            "ligands": [],
            "error": None
        }

        try:
            # 查询该靶点的活性数据
            url = f"{CHEMBL_BASE_URL}/activity.json"
            params = {
                "target_chembl_id": chembl_target_id,
                "standard_type": standard_type,
                "pchembl_value__gte": min_pchembl,  # 只查有效活性
                "assay_type": "B",                   # 仅结合实验
                "limit": max_results,
                "offset": 0,
                "order_by": "-pchembl_value",        # 按活性降序
                "format": "json"
            }

            logger.info(f"Querying ChEMBL activities for {chembl_target_id} (type={standard_type})...")
            resp = requests.get(url, params=params, timeout=DEFAULT_TIMEOUT, headers=DEFAULT_HEADERS)

            if resp.status_code != 200:
                result["error"] = f"ChEMBL API 返回 {resp.status_code}"
                logger.warning(result["error"])
                return result

            data = resp.json()
            activities = data.get("activities", [])
            total_count = data.get("page_meta", {}).get("total_count", 0)

            logger.info(f"ChEMBL returned {len(activities)} activities (total={total_count}) for {chembl_target_id}")

            if not activities:
                # 尝试更宽松的查询（不限定 standard_type）
                return self._fallback_activity_query(chembl_target_id, max_results, result)

            # 去重（按 molecule_chembl_id）
            seen_mols = set()
            ligands = []
            pchembl_values = []
            mw_values = []

            for act in activities:
                mol_id = act.get("molecule_chembl_id")
                if not mol_id or mol_id in seen_mols:
                    continue
                seen_mols.add(mol_id)

                pchembl = act.get("pchembl_value")
                if pchembl is not None:
                    try:
                        pchembl_values.append(float(pchembl))
                    except (ValueError, TypeError):
                        pass

                # 获取分子属性
                mol_props = act.get("molecule_properties") or {}
                mw = mol_props.get("full_mw") or mol_props.get("mw_freebase")
                logp = mol_props.get("alogp")
                smiles = act.get("canonical_smiles") or mol_props.get("canonical_smiles")

                if mw:
                    try:
                        mw_values.append(float(mw))
                    except (ValueError, TypeError):
                        pass

                ligands.append({
                    "chembl_id": mol_id,
                    "max_value": pchembl,
                    "standard_type": act.get("standard_type"),
                    "mw": round(float(mw), 2) if mw else None,
                    "logp": round(float(logp), 2) if logp else None,
                    "smiles": smiles,
                    "assay_chembl_id": act.get("assay_chembl_id"),
                })

            # 统计
            result["ligand_count"] = total_count
            result["ligands"] = ligands[:max_results]

            # 批量补充分子属性（MW、logP）
            if result["ligands"]:
                mol_ids = [l["chembl_id"] for l in result["ligands"] if l["chembl_id"]]
                props_map = self._fetch_molecule_properties(mol_ids)
                for lig in result["ligands"]:
                    p = props_map.get(lig["chembl_id"], {})
                    if lig["mw"] is None and p.get("mw"):
                        lig["mw"] = p["mw"]
                        mw_values.append(p["mw"])
                    if lig["logp"] is None:
                        lig["logp"] = p.get("logp")
                    if lig["smiles"] is None:
                        lig["smiles"] = p.get("smiles")

            if pchembl_values:
                sorted_vals = sorted(pchembl_values)
                n = len(sorted_vals)
                result["median_pchembl"] = round(
                    sorted_vals[n // 2] if n % 2 == 1
                    else (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2,
                    2
                )

            if mw_values:
                result["avg_mw"] = round(sum(mw_values) / len(mw_values), 2)

            logger.info(
                f"ChEMBL processed {len(ligands)} unique ligands, "
                f"median_pChEMBL={result['median_pchembl']}, "
                f"total_count={total_count}"
            )

        except requests.exceptions.Timeout:
            result["error"] = "ChEMBL API 请求超时"
            logger.warning(f"ChEMBL timeout for {chembl_target_id}")
        except Exception as e:
            result["error"] = str(e)
            logger.error(f"ChEMBL get_ligand_activities error: {e}", exc_info=True)

        return result

    def _fallback_activity_query(
        self,
        chembl_target_id: str,
        max_results: int,
        result: Dict
    ) -> Dict:
        """
        当 IC50 没有结果时，尝试不限定 standard_type 的宽松查询
        """
        try:
            url = f"{CHEMBL_BASE_URL}/activity.json"
            params = {
                "target_chembl_id": chembl_target_id,
                "pchembl_value__isnull": False,
                "limit": max_results,
                "order_by": "-pchembl_value",
                "format": "json"
            }
            logger.info(f"Fallback: querying ChEMBL without standard_type filter for {chembl_target_id}...")
            resp = requests.get(url, params=params, timeout=DEFAULT_TIMEOUT, headers=DEFAULT_HEADERS)

            if resp.status_code != 200:
                result["error"] = f"ChEMBL fallback 查询失败: {resp.status_code}"
                return result

            data = resp.json()
            activities = data.get("activities", [])
            total_count = data.get("page_meta", {}).get("total_count", 0)

            seen_mols = set()
            ligands = []
            pchembl_values = []
            mw_values = []

            for act in activities:
                mol_id = act.get("molecule_chembl_id")
                if not mol_id or mol_id in seen_mols:
                    continue
                seen_mols.add(mol_id)

                pchembl = act.get("pchembl_value")
                if pchembl is not None:
                    try:
                        pchembl_values.append(float(pchembl))
                    except (ValueError, TypeError):
                        pass

                mol_props = act.get("molecule_properties") or {}
                mw = mol_props.get("full_mw") or mol_props.get("mw_freebase")
                logp = mol_props.get("alogp")
                smiles = act.get("canonical_smiles") or mol_props.get("canonical_smiles")

                if mw:
                    try:
                        mw_values.append(float(mw))
                    except (ValueError, TypeError):
                        pass

                ligands.append({
                    "chembl_id": mol_id,
                    "max_value": pchembl,
                    "standard_type": act.get("standard_type"),
                    "mw": round(float(mw), 2) if mw else None,
                    "logp": round(float(logp), 2) if logp else None,
                    "smiles": smiles,
                    "assay_chembl_id": act.get("assay_chembl_id"),
                })

            result["ligand_count"] = total_count
            result["ligands"] = ligands[:max_results]

            # 批量补充分子属性（MW、logP）
            if result["ligands"]:
                mol_ids = [l["chembl_id"] for l in result["ligands"] if l["chembl_id"]]
                props_map = self._fetch_molecule_properties(mol_ids)
                for lig in result["ligands"]:
                    p = props_map.get(lig["chembl_id"], {})
                    if lig["mw"] is None and p.get("mw"):
                        lig["mw"] = p["mw"]
                        mw_values.append(p["mw"])
                    if lig["logp"] is None:
                        lig["logp"] = p.get("logp")
                    if lig["smiles"] is None:
                        lig["smiles"] = p.get("smiles")

            if pchembl_values:
                sorted_vals = sorted(pchembl_values)
                n = len(sorted_vals)
                result["median_pchembl"] = round(
                    sorted_vals[n // 2] if n % 2 == 1
                    else (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2,
                    2
                )
            if mw_values:
                result["avg_mw"] = round(sum(mw_values) / len(mw_values), 2)

            logger.info(f"Fallback query got {len(ligands)} ligands (total={total_count})")

        except Exception as e:
            result["error"] = str(e)
            logger.error(f"ChEMBL fallback error: {e}")

        return result

    def _fetch_molecule_properties(self, molecule_ids: List[str]) -> Dict[str, Dict]:
        """
        批量查询分子属性（MW、logP、SMILES）
        使用 ChEMBL Molecule API 批量获取
        """
        props_map = {}
        if not molecule_ids:
            return props_map
        try:
            # ChEMBL molecule API 支持逗号分隔的 ID 列表（__in 格式）
            ids_str = ",".join(molecule_ids[:20])  # 最多 20 个
            url = f"{CHEMBL_BASE_URL}/molecule.json"
            params = {
                "molecule_chembl_id__in": ids_str,
                "limit": len(molecule_ids),
                "format": "json"
            }
            resp = requests.get(url, params=params, timeout=DEFAULT_TIMEOUT, headers=DEFAULT_HEADERS)
            if resp.status_code != 200:
                logger.warning(f"Batch molecule query failed: {resp.status_code}")
                return props_map

            molecules = resp.json().get("molecules", [])
            for mol in molecules:
                mol_id = mol.get("molecule_chembl_id")
                if not mol_id:
                    continue
                p = mol.get("molecule_properties") or {}
                structs = mol.get("molecule_structures") or {}
                # ChEMBL 字段名：full_mwt（含盐的分子量），mw_freebase（游离碱分子量）
                mw = p.get("full_mwt") or p.get("mw_freebase")
                logp = p.get("alogp")
                smiles = structs.get("canonical_smiles")
                props_map[mol_id] = {
                    "mw": round(float(mw), 2) if mw else None,
                    "logp": round(float(logp), 2) if logp else None,
                    "smiles": smiles,
                }
            logger.info(f"Batch molecule props: fetched {len(props_map)}/{len(molecule_ids)} molecules")
        except Exception as e:
            logger.warning(f"Batch molecule properties fetch error: {e}")
        return props_map

    def get_molecule_info(self, molecule_chembl_id: str) -> Optional[Dict[str, Any]]:
        """
        获取单个分子的详细信息（结构、属性）
        """
        try:
            url = f"{CHEMBL_BASE_URL}/molecule/{molecule_chembl_id}.json"
            resp = requests.get(url, timeout=DEFAULT_TIMEOUT, headers=DEFAULT_HEADERS)
            if resp.status_code == 200:
                return resp.json()
        except Exception as e:
            logger.error(f"ChEMBL get_molecule_info error: {e}")
        return None

    def search_molecule_by_smiles(
        self,
        smiles: str,
        similarity_threshold: float = 0.7,
        max_results: int = 5
    ) -> List[Dict[str, Any]]:
        """
        基于相似度搜索 ChEMBL 分子（Tanimoto）
        """
        try:
            url = f"{CHEMBL_BASE_URL}/similarity/{requests.utils.quote(smiles)}/{int(similarity_threshold * 100)}.json"
            params = {"limit": max_results, "format": "json"}
            resp = requests.get(url, params=params, timeout=DEFAULT_TIMEOUT, headers=DEFAULT_HEADERS)
            if resp.status_code == 200:
                return resp.json().get("molecules", [])
        except Exception as e:
            logger.error(f"ChEMBL similarity search error: {e}")
        return []


# 服务单例
chembl_service = ChEMBLService()

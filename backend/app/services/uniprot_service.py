"""
UniProt REST API 集成服务 - 序列比对与 ID 映射
"""
import requests
import time
from typing import Optional, Dict, List, Any
import logging
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)


def _make_robust_session() -> requests.Session:
    """带指数退避重试的 Session（处理国内网络 SSL EOF 问题）"""
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.5,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "AgroDock-Platform/1.0"})
    return session


class UniProtService:
    """UniProt REST API 服务"""
    
    BASE_URL = "https://rest.uniprot.org"
    SEARCH_URL = f"{BASE_URL}/uniprotkb/search"
    ID_MAPPING_URL = f"{BASE_URL}/idmapping"
    
    @staticmethod
    def search_by_sequence(
        sequence: str,
        min_identity: float = 0.5,
        max_hits: int = 5
    ) -> List[Dict[str, Any]]:
        """
        通过序列搜索 UniProt (使用 EBI BLAST API)
        
        Args:
            sequence: 蛋白质序列（单字母码）
            min_identity: 最小序列一致性 (0-1)，注意此处是0-1范围
            max_hits: 最大返回结果数
            
        Returns:
            匹配结果列表，每个结果包含 uniprot_id, protein_name, organism, identity
        """
        from app.services.blast_service import blast_service
        
        logger.info(f"Starting BLAST search for sequence ({len(sequence)} aa)...")
        
        # 使用 BLAST 进行准确的序列比对
        blast_results = blast_service.search_uniprot(sequence, max_hits=max_hits * 2)
        
        if not blast_results:
            logger.warning("BLAST returned no results, falling back to length-based search...")
            return UniProtService._fallback_length_search(sequence, min_identity, max_hits)
        
        # 过滤低于阈值的结果
        min_identity_pct = min_identity * 100  # 转换为百分比
        filtered = [r for r in blast_results if r["sequence_identity"] >= min_identity_pct]
        
        logger.info(f"BLAST found {len(blast_results)} hits, {len(filtered)} above {min_identity_pct}% threshold")
        
        return filtered[:max_hits]

    @staticmethod
    def _fallback_length_search(
        sequence: str,
        min_identity: float = 0.5,
        max_hits: int = 5
    ) -> List[Dict[str, Any]]:
        """备用方案：基于长度的搜索（当BLAST不可用时），内置 SSL 容错"""
        try:
            seq_len = len(sequence)
            params = {
                "query": f"length:[{seq_len} TO {seq_len}]",
                "format": "json",
                "size": 50
            }
            logger.info(f"[Fallback] Searching for proteins with length: {seq_len}")

            # 使用 robust session，SSL 容错双轨
            session = _make_robust_session()
            response = None
            for verify_ssl in (True, False):
                try:
                    response = session.get(
                        UniProtService.SEARCH_URL,
                        params=params,
                        timeout=(8, 25),
                        verify=verify_ssl,
                    )
                    response.raise_for_status()
                    break
                except requests.exceptions.SSLError:
                    if verify_ssl:
                        logger.warning("UniProt SSL 失败，降级为不验证 SSL")
                        continue
                    raise
                except requests.exceptions.RequestException as e:
                    logger.error(f"UniProt search request failed: {e}")
                    return []

            if response is None:
                return []

            try:
                data = response.json()
            except Exception as e:
                logger.error(f"UniProt response parse failed: {e}")
                return []

            if not data.get("results"):
                logger.warning("No results from UniProt")
                return []

            candidate_count = len(data.get("results", []))
            logger.info(f"UniProt returned {candidate_count} candidates")

            all_ids = [entry.get("primaryAccession", "?") for entry in data.get("results", [])]
            logger.info("All candidate IDs: " + ", ".join(all_ids))

            results = []
            exact_matches = []

            for idx, entry in enumerate(data.get("results", [])):
                entry_sequence = entry.get("sequence", {}).get("value", "")
                if not entry_sequence:
                    continue

                uniprot_id = entry.get("primaryAccession", "")

                if entry_sequence == sequence:
                    identity = 1.0
                    exact_matches.append(uniprot_id)
                    logger.info(f"  EXACT MATCH (100%): {uniprot_id}")
                else:
                    identity = UniProtService._calculate_identity(sequence, entry_sequence)

                if idx < 5 or identity >= 0.9:
                    logger.info(f"  Candidate {idx+1}: {uniprot_id}, identity={identity:.2%}")

                if identity < min_identity:
                    continue

                protein_desc = entry.get("proteinDescription", {})
                rec_name = protein_desc.get("recommendedName", {})
                full_name = rec_name.get("fullName", {})
                protein_name = (
                    full_name.get("value", "Unknown") if isinstance(full_name, dict) else str(full_name)
                )
                if protein_name == "Unknown":
                    sub_names = protein_desc.get("submittedName", [])
                    if sub_names:
                        sub_full = sub_names[0].get("fullName", {})
                        protein_name = (
                            sub_full.get("value", "Unknown") if isinstance(sub_full, dict) else str(sub_full)
                        )

                result = {
                    "uniprot_id": uniprot_id,
                    "protein_name": protein_name,
                    "organism": entry.get("organism", {}).get("scientificName", "Unknown"),
                    "sequence_identity": round(identity * 100, 2),
                    "length": entry.get("sequence", {}).get("length", 0)
                }
                results.append(result)

            results.sort(key=lambda x: x["sequence_identity"], reverse=True)
            logger.info(f"Matches above threshold: {len(results)}, exact: {exact_matches}")
            return results[:max_hits]

        except requests.exceptions.RequestException as e:
            logger.error(f"UniProt search failed: {e}")
            return []

    @staticmethod
    def _calculate_identity(seq1: str, seq2: str) -> float:
        """
        改进的序列一致性计算 - 使用全局对齐策略
        """
        if not seq1 or not seq2:
            return 0.0
        
        # 如果序列完全相同，直接返回100%
        if seq1 == seq2:
            return 1.0
        
        len1, len2 = len(seq1), len(seq2)
        len_ratio = min(len1, len2) / max(len1, len2)
        
        # 长度差异过大，基本判定为不同蛋白
        if len_ratio < 0.7:
            return len_ratio * 0.3
        
        # 对于长度接近的序列，使用Needleman-Wunsch简化版
        # 这里使用动态规划计算最长公共子序列(LCS)
        if abs(len1 - len2) <= max(len1, len2) * 0.1:  # 长度差异<10%
            # 直接计算匹配数
            matches = sum(1 for i in range(min(len1, len2)) if seq1[i] == seq2[i])
            return matches / max(len1, len2)
        
        # 对于有插入/删除的情况，使用LCS算法
        # 创建DP表 (简化版，只用两行来节省内存)
        prev_row = [0] * (len2 + 1)
        curr_row = [0] * (len2 + 1)
        
        for i in range(1, len1 + 1):
            for j in range(1, len2 + 1):
                if seq1[i-1] == seq2[j-1]:
                    curr_row[j] = prev_row[j-1] + 1
                else:
                    curr_row[j] = max(curr_row[j-1], prev_row[j])
            prev_row, curr_row = curr_row, prev_row
        
        lcs_length = prev_row[len2]
        
        # 计算一致性：LCS长度 / 平均序列长度
        avg_len = (len1 + len2) / 2
        identity = lcs_length / avg_len
        
        return identity
    
    @staticmethod
    def map_to_chembl(uniprot_id: str) -> Optional[str]:
        """
        将 UniProt ID 映射到 ChEMBL Target ID。
        内置 8s 连接超时＋SSL 容错，避免陷入长时间阻塞。
        """
        try:
            logger.info(f"Mapping {uniprot_id} to ChEMBL...")
            chembl_url = (
                f"https://www.ebi.ac.uk/chembl/api/data/target/search"
                f"?q={uniprot_id}&format=json"
            )
            session = _make_robust_session()
            response = None
            for verify_ssl in (True, False):
                try:
                    response = session.get(
                        chembl_url,
                        timeout=(8, 15),   # 连接 8s，读取 15s
                        verify=verify_ssl,
                    )
                    break
                except requests.exceptions.SSLError:
                    if verify_ssl:
                        logger.warning(f"ChEMBL SSL 失败，降级为不验证 SSL ({uniprot_id})")
                        continue
                    raise

            if response is None or response.status_code != 200:
                logger.warning(f"No ChEMBL target found for {uniprot_id}")
                return None

            data = response.json()
            targets = data.get("targets", [])
            if targets:
                # 优先精确匹配 UniProt accession
                for target in targets:
                    for comp in target.get("target_components", []):
                        if comp.get("accession") == uniprot_id:
                            chembl_id = target.get("target_chembl_id")
                            logger.info(f"Found ChEMBL ID: {chembl_id}")
                            return chembl_id
                # 无精确匹配时取第一个
                chembl_id = targets[0].get("target_chembl_id")
                logger.info(f"Using first ChEMBL match: {chembl_id}")
                return chembl_id

            logger.warning(f"No ChEMBL target found for {uniprot_id}")
            return None

        except Exception as e:
            logger.error(f"ChEMBL mapping failed for {uniprot_id}: {e}")
            return None


# 创建单例实例
uniprot_service = UniProtService()

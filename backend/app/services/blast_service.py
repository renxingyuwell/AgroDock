"""
EBI BLAST REST API 集成服务
使用 EMBL-EBI 的 NCBI BLAST+ 服务进行准确的蛋白序列比对
"""
import requests
import time
from typing import Optional, Dict, List, Any
import logging
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)


def _make_robust_session() -> requests.Session:
    """创建带指数退避重试策略的 HTTP Session，用于应对国内网络环境下的 SSL EOF 问题"""
    session = requests.Session()
    # 最多重试 3 次，状态码 [500, 502, 503, 504] 也自动重试
    retry_strategy = Retry(
        total=3,
        backoff_factor=1.0,           # 指数退避: 1s, 2s, 4s
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


class BlastService:
    """EBI BLAST REST API 服务"""
    
    # EBI NCBI BLAST+ API endpoints
    BASE_URL = "https://www.ebi.ac.uk/Tools/services/rest/ncbiblast"
    RUN_URL = f"{BASE_URL}/run"
    STATUS_URL = f"{BASE_URL}/status"
    RESULT_URL = f"{BASE_URL}/result"
    
    # 配置参数：EBI BLAST 在排队和执行时往往耗时很久
    MAX_POLL_TIME = 180  # 最大等待时间由 60 秒上调至 180 秒
    POLL_INTERVAL = 5    # 轮询间隔由 3 秒上调至 5 秒（规避 API 限流）
    
    @staticmethod
    def search_uniprot(
        sequence: str,
        email: str = "agrodock-user@example.org",
        max_hits: int = 10
    ) -> List[Dict[str, Any]]:
        """
        使用 BLAST 在 UniProt/SwissProt 数据库中搜索蛋白序列

        Args:
            sequence: 蛋白质序列（单字母码）
            email: 联系邮箱（EBI API 要求）
            max_hits: 最大返回结果数

        Returns:
            匹配结果列表，包含 uniprot_id, identity, e_value 等
        """
        try:
            # 步骤 1: 提交 BLAST 任务
            logger.info(f"Submitting BLAST job for sequence ({len(sequence)} aa)...")

            valid_values = [5, 10, 20, 50, 100, 150, 200, 250, 500, 750, 1000]
            num_results = next((v for v in valid_values if v >= max_hits), 50)

            job_data = {
                "email": email,
                "program": "blastp",
                "database": "uniprotkb_swissprot",
                "stype": "protein",
                "sequence": sequence,
                "alignments": num_results,
                "scores": num_results,
                "exp": "10",
            }

            session = _make_robust_session()
            headers = {"User-Agent": "AgroDock-Platform/1.0"}

            # SSL 容错: 先尝试正常验证，失败时降级为不验证（本地网络 SSL EOF 问题）
            submit_response = None
            for verify_ssl in (True, False):
                try:
                    submit_response = session.post(
                        BlastService.RUN_URL,
                        data=job_data,
                        timeout=(10, 30),       # (连接超时, 读取超时)
                        headers=headers,
                        verify=verify_ssl,
                    )
                    break
                except requests.exceptions.SSLError as ssl_err:
                    if verify_ssl:
                        logger.warning(f"BLAST SSL 验证失败，降级为不验证 SSL: {ssl_err}")
                        continue
                    else:
                        raise

            if submit_response is None or submit_response.status_code != 200:
                status = submit_response.status_code if submit_response else 'N/A'
                logger.error(f"BLAST submit failed: {status}")
                return []

            job_id = submit_response.text.strip()
            logger.info(f"BLAST job submitted: {job_id}")

            # 步骤 2: 轮询任务状态
            status = BlastService._poll_status(job_id, session=session)
            if status != "FINISHED":
                logger.error(f"BLAST job did not complete: {status}")
                return []

            # 步骤 3: 获取结果
            results = BlastService._get_results(job_id, session=session)
            return results

        except Exception as e:
            logger.error(f"BLAST search failed: {e}", exc_info=True)
            return []

    @staticmethod
    def _poll_status(job_id: str, session: Optional[requests.Session] = None) -> str:
        """轮询任务状态直到完成或超时"""
        status_url = f"{BlastService.STATUS_URL}/{job_id}"
        start_time = time.time()
        _session = session or _make_robust_session()

        while True:
            elapsed = time.time() - start_time
            if elapsed > BlastService.MAX_POLL_TIME:
                logger.warning(f"BLAST job timed out after {elapsed:.0f}s")
                return "TIMEOUT"

            try:
                response = _session.get(status_url, timeout=(5, 10))
                status = response.text.strip()
                logger.debug(f"BLAST status: {status} ({elapsed:.0f}s)")

                if status == "FINISHED":
                    logger.info(f"BLAST completed in {elapsed:.1f}s")
                    return status
                elif status in ["FAILURE", "ERROR", "NOT_FOUND"]:
                    logger.error(f"BLAST job failed: {status}")
                    return status
                elif status in ["RUNNING", "PENDING", "QUEUED"]:
                    time.sleep(BlastService.POLL_INTERVAL)
                else:
                    logger.warning(f"Unknown BLAST status: {status}")
                    time.sleep(BlastService.POLL_INTERVAL)

            except Exception as e:
                logger.warning(f"Status poll failed: {e}")
                time.sleep(BlastService.POLL_INTERVAL)

        return "UNKNOWN"

    @staticmethod
    def _get_results(job_id: str, session: Optional[requests.Session] = None) -> List[Dict[str, Any]]:
        """获取并解析 BLAST 结果（使用TSV格式，更易解析）"""
        result_url = f"{BlastService.RESULT_URL}/{job_id}/tsv"
        _session = session or _make_robust_session()

        try:
            response = _session.get(result_url, timeout=(5, 30))
            if response.status_code != 200:
                logger.error(f"Failed to get BLAST results: {response.status_code}")
                debug_url = f"{BlastService.RESULT_URL}/{job_id}/out"
                debug_response = _session.get(debug_url, timeout=(5, 10))
                if debug_response.status_code == 200:
                    logger.info(f"BLAST raw output (first 500 chars): {debug_response.text[:500]}")
                return []

            return BlastService._parse_tsv_results(response.text)

        except Exception as e:
            logger.error(f"Failed to retrieve BLAST results: {e}")
            return []

    @staticmethod
    def _parse_tsv_results(tsv_content: str) -> List[Dict[str, Any]]:
        """解析 BLAST TSV 结果"""
        results = []
        
        try:
            lines = tsv_content.strip().split('\n')
            logger.info(f"TSV has {len(lines)} lines")
            
            # 调试：显示前3行内容
            for i, line in enumerate(lines[:3]):
                logger.info(f"  Line {i}: {line[:100]}...")
            
            for line in lines:
                if not line.strip() or line.startswith('#'):
                    continue
                
                # 跳过标题行
                if line.startswith('Hit') and 'Accession' in line:
                    continue
                
                parts = line.split('\t')
                if len(parts) < 8:
                    continue
                
                # EBI BLAST TSV格式:
                # 0: Hit (序号)
                # 1: DB (数据库, 如 SP)
                # 2: Accession (UniProt ID)
                # 3: Description (描述)
                # 4: Organism (物种, 可能缺失)
                # 5: Length (长度)
                # 6: Score(Bits)
                # 7: Identities(%) 
                # 8: Positives(%)
                # 9: E() (E-value)
                try:
                    accession = parts[2].strip() if len(parts) > 2 else ""
                    description = parts[3].strip() if len(parts) > 3 else "Unknown"
                    organism = parts[4].strip() if len(parts) > 4 else "Unknown"
                    identity = float(parts[7].strip()) if len(parts) > 7 else 0
                    evalue = float(parts[9].strip()) if len(parts) > 9 else 999
                    
                    # 从描述中提取蛋白名（去除物种信息）
                    protein_name = description.split(" OS=")[0] if " OS=" in description else description
                    
                    result = {
                        "uniprot_id": accession,
                        "protein_name": protein_name,
                        "organism": organism,
                        "sequence_identity": round(identity, 2),
                        "e_value": evalue
                    }
                    results.append(result)
                    logger.debug(f"Parsed hit: {accession} ({identity}%)")
                    
                except (ValueError, IndexError) as e:
                    logger.debug(f"Skipping line: {line[:50]}... Error: {e}")
                    continue

            
            results.sort(key=lambda x: x["sequence_identity"], reverse=True)
            logger.info(f"Parsed {len(results)} BLAST hits from TSV")
            
            return results
            
        except Exception as e:
            logger.error(f"Failed to parse BLAST TSV: {e}")
            return []
    
    @staticmethod
    def _parse_xml_results(xml_content: str) -> List[Dict[str, Any]]:
        """解析 BLAST XML 结果"""
        import re
        
        results = []
        
        try:
            # 使用正则表达式解析（避免引入 xml.etree 依赖问题）
            # 查找所有 Hit 块
            hit_pattern = r'<Hit>(.*?)</Hit>'
            hits = re.findall(hit_pattern, xml_content, re.DOTALL)
            
            for hit in hits:
                # 提取 accession（UniProt ID）
                acc_match = re.search(r'<Hit_accession>([^<]+)</Hit_accession>', hit)
                if not acc_match:
                    continue
                accession = acc_match.group(1)
                
                # 如果是 sp|P32340|FRDA_HUMAN 格式，提取中间的ID
                if '|' in accession:
                    parts = accession.split('|')
                    if len(parts) >= 2:
                        accession = parts[1]
                
                # 提取描述
                def_match = re.search(r'<Hit_def>([^<]+)</Hit_def>', hit)
                description = def_match.group(1) if def_match else "Unknown"
                
                # 提取第一个 Hsp (High-scoring Segment Pair) 的信息
                hsp_match = re.search(r'<Hsp>(.*?)</Hsp>', hit, re.DOTALL)
                if hsp_match:
                    hsp = hsp_match.group(1)
                    
                    # 提取 identity
                    identity_match = re.search(r'<Hsp_identity>(\d+)</Hsp_identity>', hsp)
                    align_len_match = re.search(r'<Hsp_align-len>(\d+)</Hsp_align-len>', hsp)
                    evalue_match = re.search(r'<Hsp_evalue>([^<]+)</Hsp_evalue>', hsp)
                    
                    identity_count = int(identity_match.group(1)) if identity_match else 0
                    align_len = int(align_len_match.group(1)) if align_len_match else 1
                    evalue = float(evalue_match.group(1)) if evalue_match else 999
                    
                    # 计算百分比
                    identity_pct = (identity_count / align_len * 100) if align_len > 0 else 0
                    
                    result = {
                        "uniprot_id": accession,
                        "protein_name": description.split(" OS=")[0] if " OS=" in description else description,
                        "organism": BlastService._extract_organism(description),
                        "sequence_identity": round(identity_pct, 2),
                        "e_value": evalue,
                        "align_length": align_len
                    }
                    results.append(result)
            
            # 按 identity 降序排序
            results.sort(key=lambda x: x["sequence_identity"], reverse=True)
            logger.info(f"Parsed {len(results)} BLAST hits")
            
            return results
            
        except Exception as e:
            logger.error(f"Failed to parse BLAST XML: {e}")
            return []
    
    @staticmethod
    def _extract_organism(description: str) -> str:
        """从描述中提取物种名"""
        import re
        match = re.search(r'OS=([^=]+?)(?:\s+OX=|\s+GN=|\s+PE=|$)', description)
        if match:
            return match.group(1).strip()
        return "Unknown"


# 单例实例
blast_service = BlastService()

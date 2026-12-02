"""零泄露共折叠/扩散受体 PDB 规范化预处理模块。

面向野生 PDB（含 altloc 多构象重复原子、残基插入码如 222A、多 MODEL、非标准修饰残基或
缺 CA 残片）构建严格零泄露的格式规范化器：
1. 严禁修改任何原子真实三维 XYZ 坐标（保留与源受体的绝对刚体坐标一致）；
2. 仅保留第一条 MODEL 与主构象 altloc（空格/'A'/'1'），消除原子键名冲突；
3. 剔除缺失 CA 的蛋白残片及小于 3 个残基的碎片链，连续整数重编号蛋白残基与 HETATM，
   彻底消除如 '222A' 等插入码引发的下游解析崩溃，同时最多保留最长 25 条有效蛋白链；
4. 自动将 MSE/SEP/TPO/PTR/CSO 等修饰残基映射至标准母体氨基酸，确保序列图构建零失配；
5. 移除水分子与 UNX/UNK/UNL 占位符原子，保留生理金属、血红素及辅因子 HETATM。
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_STD_AA3 = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HID", "HIE", "HIP", "CYX", "ASH", "GLH", "LYN",
})
_MOD_AA_TO_STD = {
    "MSE": "MET",
    "CSO": "CYS",
    "CSD": "CYS",
    "CME": "CYS",
    "SEP": "SER",
    "TPO": "THR",
    "PTR": "TYR",
    "KCX": "LYS",
    "LLP": "LYS",
    "MLY": "LYS",
    "ALY": "LYS",
    "HYP": "PRO",
}
_SKIP_HET_RESNAMES = frozenset({"HOH", "WAT", "DOD", "SOL", "UNX", "UNK", "UNL"})


def _normalize_atom_line(
    line: str,
    *,
    serial: int,
    chain: str,
    resseq: int,
    record_name: Optional[str] = None,
    resname_override: Optional[str] = None,
) -> str:
    """按严格 PDB 固定列宽格式化坐标行，保留第 27 列之后原始坐标与属性不变。"""
    rec = (record_name or line[:6]).ljust(6)[:6]
    rname = (resname_override or line[17:20]).strip().upper()[:3].rjust(3)
    tail = line[27:] if len(line) > 27 else ""
    return f"{rec}{serial:5d}{line[11:16]} {rname} {chain[:1]}{resseq:4d} {tail}"


def sanitize_pdb_for_cofold(
    src_pdb: str | Path,
    dst_pdb: str | Path,
    *,
    max_chains: int = 25,
) -> Dict[str, Any]:
    """对输入受体 PDB 执行零泄露规范化并写出目标文件。

    若源文件不存在任何有效的含 CA 蛋白链（如空桩测试文件），安全复制源文件并返回
    ``sanitized=False``，避免干扰依赖极简测试桩的单元测试。
    """
    src = Path(src_pdb)
    dst = Path(dst_pdb)
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw_lines = src.read_text(encoding="utf-8", errors="replace").splitlines()

    single_model_lines: List[str] = []
    in_model = False
    for ln in raw_lines:
        if ln.startswith("MODEL "):
            if in_model:
                break
            in_model = True
            continue
        if ln.startswith("ENDMDL"):
            if in_model:
                break
            continue
        single_model_lines.append(ln)

    protein_res: "OrderedDict[Tuple[str, str], List[str]]" = OrderedDict()
    protein_seen_atoms: set[Tuple[str, str, str]] = set()
    het_res: "OrderedDict[Tuple[str, str], List[str]]" = OrderedDict()
    het_seen_atoms: set[Tuple[str, str, str]] = set()
    altloc_dropped = 0
    insertion_codes_fixed = 0
    seen_icode_res: set[Tuple[str, str]] = set()

    for ln in single_model_lines:
        if len(ln) < 54:
            continue
        rec = ln[:6]
        if rec not in ("ATOM  ", "HETATM"):
            continue
        alt = ln[16]
        if alt not in (" ", "A", "1", ""):
            altloc_dropped += 1
            continue
        rname = ln[17:20].strip().upper()
        ch = ln[21].strip() or ("A" if rec == "ATOM  " else "Z")
        rkey = ln[22:27]
        aname = ln[12:16].strip()
        if len(rkey) >= 5 and rkey[4].strip():
            if (ch, rkey) not in seen_icode_res:
                seen_icode_res.add((ch, rkey))
                insertion_codes_fixed += 1

        if rec == "ATOM  ":
            rname_norm = _MOD_AA_TO_STD.get(rname, rname)
            if rname_norm not in _STD_AA3:
                continue
            key = (ch, rkey, aname)
            if key in protein_seen_atoms:
                continue
            protein_seen_atoms.add(key)
            clean_ln = ln[:16] + " " + f"{rname_norm:>3}" + ln[20:]
            protein_res.setdefault((ch, rkey), []).append(clean_ln)
        else:
            if rname in _SKIP_HET_RESNAMES:
                continue
            if rname in _MOD_AA_TO_STD:
                rname_norm = _MOD_AA_TO_STD[rname]
                key = (ch, rkey, aname)
                if key not in protein_seen_atoms:
                    protein_seen_atoms.add(key)
                    clean_ln = "ATOM  " + ln[6:16] + " " + f"{rname_norm:>3}" + ln[20:]
                    protein_res.setdefault((ch, rkey), []).append(clean_ln)
                continue
            hkey = (ch, rkey, aname)
            if hkey in het_seen_atoms:
                continue
            het_seen_atoms.add(hkey)
            clean_ln = ln[:16] + " " + ln[17:]
            het_res.setdefault((ch, rkey), []).append(clean_ln)

    chains_prot: "OrderedDict[str, List[List[str]]]" = OrderedDict()
    for (ch, _), atom_lns in protein_res.items():
        if not any(a[12:16].strip() == "CA" for a in atom_lns):
            continue
        chains_prot.setdefault(ch, []).append(atom_lns)

    valid_chains: "OrderedDict[str, List[List[str]]]" = OrderedDict(
        (ch, rlist) for ch, rlist in chains_prot.items() if len(rlist) >= 3
    )
    if not valid_chains:
        dst.write_text("\n".join(raw_lines) + ("\n" if raw_lines else ""), encoding="utf-8")
        return {
            "sanitized": False,
            "sanitized_pdb": str(dst),
            "chains": [],
            "total_ca": 0,
            "n_hets": 0,
            "altloc_dropped": altloc_dropped,
            "insertion_codes_fixed": insertion_codes_fixed,
        }

    truncated_chains = False
    if len(valid_chains) > int(max_chains):
        truncated_chains = True
        top_chains = sorted(valid_chains.items(), key=lambda kv: len(kv[1]), reverse=True)[: int(max_chains)]
        valid_chains = OrderedDict(top_chains)

    out_lines: List[str] = []
    serial = 1
    total_ca = 0
    for ch, rlist in valid_chains.items():
        for new_resseq, atom_lns in enumerate(rlist, 1):
            total_ca += 1
            for a in atom_lns:
                out_lines.append(
                    _normalize_atom_line(a, serial=serial, chain=ch, resseq=new_resseq)
                )
                serial += 1
        out_lines.append(f"TER   {serial:5d}")
        serial += 1

    het_counter: Dict[str, int] = {}
    for (ch, _), atom_lns in het_res.items():
        het_counter[ch] = het_counter.get(ch, 5000) + 1
        new_hseq = het_counter[ch]
        for a in atom_lns:
            out_lines.append(
                _normalize_atom_line(a, serial=serial, chain=ch, resseq=new_hseq, record_name="HETATM")
            )
            serial += 1

    out_lines.append("END")
    dst.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return {
        "sanitized": True,
        "sanitized_pdb": str(dst),
        "chains": list(valid_chains.keys()),
        "total_ca": total_ca,
        "n_hets": len(het_res),
        "altloc_dropped": altloc_dropped,
        "insertion_codes_fixed": insertion_codes_fixed,
        "truncated_chains": truncated_chains,
    }


def sanitize_single_chain_lines_if_needed(
    src_pdb: str | Path,
    dst_pdb: str | Path,
    *,
    max_chains: int = 25,
) -> Dict[str, Any]:
    """`sanitize_pdb_for_cofold` 的语义别名，方便适配器统一接入与审计追踪。"""
    return sanitize_pdb_for_cofold(src_pdb, dst_pdb, max_chains=max_chains)

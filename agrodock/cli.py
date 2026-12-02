# -*- coding: utf-8 -*-
"""AgroDock 独立命令行工具（doctor / profiles / fetch-models / dock / mutate / audit / serve）。"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from agrodock.profiles import doctor_text, resolve_profiles
from agrodock.runtime import AGRODOCK_ROOT, ensure_runtime_paths, verify_freeze_integrity


def _run_server_dock(args: argparse.Namespace) -> int:
    from fastapi.testclient import TestClient
    from agrodock.server import app

    out_p = Path(args.out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    rec_p = Path(args.receptor).resolve()
    if not rec_p.is_file():
        raise FileNotFoundError(f"Receptor PDB not found: {rec_p}")

    client = TestClient(app)
    lig_p = Path(args.ligand)

    # 先通过 /api/upload 落盘受体并自动定位 P2Rank 口袋（未指定 --center 时使用）
    up_files = {"receptor_file": (rec_p.name, rec_p.read_bytes(), "chemical/x-pdb")}
    if lig_p.is_file():
        up_files["ligand_file"] = (lig_p.name, lig_p.read_bytes(), "chemical/x-mdl-sdfile")
    up_resp = client.post("/api/upload", files=up_files)
    if up_resp.status_code != 200:
        print(up_resp.text, file=sys.stderr)
        return 1
    up_data = up_resp.json()
    server_rec_path = str(up_data.get("receptor_path") or rec_p)
    best_pk = up_data.get("best_pocket") or (up_data.get("pockets") or [{}])[0] or {}

    if args.center:
        cx, cy, cz = float(args.center[0]), float(args.center[1]), float(args.center[2])
        binding_evidence = "manual"
        site_policy = "user_selected"
    else:
        cx = float(best_pk.get("center_x") or 0.0)
        cy = float(best_pk.get("center_y") or 0.0)
        cz = float(best_pk.get("center_z") or 0.0)
        binding_evidence = "unknown"
        site_policy = "auto"

    data = {
        "receptor_path": server_rec_path,
        "task_name": f"agrodock_cli_{args.tier}",
        "tier": args.tier,
        "docking_mode": "research",
        "seed": str(int(args.seed)),
        "center_x": str(cx),
        "center_y": str(cy),
        "center_z": str(cz),
        "size_x": str(float(args.size[0])),
        "size_y": str(float(args.size[1])),
        "size_z": str(float(args.size[2])),
        "binding_evidence": binding_evidence,
        "site_policy": site_policy,
        "enable_protenix": "true" if args.tier == "pro" else "false",
    }

    req_files = None
    if lig_p.is_file():
        data["ligand_is_smiles"] = "false"
        req_files = {"ligand_file": (lig_p.name, lig_p.read_bytes(), "chemical/x-mdl-sdfile")}
    else:
        data["ligand_input"] = str(args.ligand)
        data["ligand_is_smiles"] = "true"

    resp = client.post("/api/run-docking", data=data, files=req_files)
    if resp.status_code != 200:
        print(resp.text, file=sys.stderr)
        return 1
    tid = resp.json()["task_id"]
    while True:
        st = client.get(f"/api/results/{tid}").json()
        if st.get("status") in ("completed", "failed", "cancelled"):
            break
        time.sleep(1.0)

    json_p = out_p / f"agrodock_{args.tier}_result.json"
    json_p.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")

    report_paths: dict[str, str] = {}
    if st.get("status") == "completed":
        for fmt, ext in (("html", "html"), ("pdf", "pdf")):
            try:
                rr = client.get(f"/api/tasks/{tid}/report/{fmt}")
                if rr.status_code == 200 and rr.content:
                    rp = out_p / f"agrodock_{args.tier}_report.{ext}"
                    rp.write_bytes(rr.content)
                    report_paths[f"report_{ext}_path"] = str(rp)
            except Exception:
                pass

    print(json.dumps({
        "task_id": tid,
        "tier": args.tier,
        "status": st.get("status"),
        "out_dir": str(out_p),
        "result_json_path": str(json_p),
        **report_paths,
    }, indent=2, ensure_ascii=False))
    return 0 if st.get("status") == "completed" else 1


def main() -> int:
    parser = argparse.ArgumentParser(prog="agrodock", description="AgroDock 独立命令行工具")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="检测当前软硬件并推荐适用档位 (Fast/Standard/Pro)")
    p_doc.add_argument("--profile", default="auto", choices=["auto", "fast", "standard", "pro"])
    p_doc.add_argument("--json", action="store_true")

    p_prof = sub.add_parser("profiles", help="输出 AgroDock 三档能力规格与冻结核心校验")
    p_prof.add_argument("--json", action="store_true")

    p_fetch = sub.add_parser("fetch-models", help="按档位拉取最小必需第三方外部工具与模型权重")
    p_fetch.add_argument("--tier", default="fast", choices=["fast", "standard", "pro"])
    p_fetch.add_argument("--target-dir", default="~/.agrodock")
    p_fetch.add_argument("--dry-run", action="store_true")
    p_fetch.add_argument("--mirror-prefix", default="", help="可选 GitHub 镜像前缀")
    p_fetch.add_argument("--skip-gnina", action="store_true", help="跳过 GNINA 二进制（纯 Vina 轻量模式）")

    p_dock = sub.add_parser("dock", help="运行 AgroDock 单分子对接（默认使用纯 CPU 友好的 Fast 档位）")
    p_dock.add_argument("-r", "--receptor", required=True, help="受体 PDB 文件路径")
    p_dock.add_argument("-l", "--ligand", required=True, help="配体 SDF 文件路径或 SMILES 字符串")
    p_dock.add_argument("-o", "--out-dir", default="./agrodock_out", help="输出目录")
    p_dock.add_argument("--tier", default="fast", choices=["fast", "standard", "pro"])
    p_dock.add_argument("--cpu", action="store_true", help="强制纯 CPU 两阶段执行")
    p_dock.add_argument("--center", nargs=3, type=float, metavar=("X", "Y", "Z"))
    p_dock.add_argument("--size", nargs=3, type=float, default=[26.0, 26.0, 26.0], metavar=("SX", "SY", "SZ"))
    p_dock.add_argument("--seed", type=int, default=42)
    p_dock.add_argument("--report", action="store_true", help="通过规范服务链路同步生成与 Web 端同源的交互 HTML 与 PDF 科研报告")

    p_mut = sub.add_parser("mutate", help="运行抗药性点突变扫描")
    p_mut.add_argument("-r", "--receptor", required=True, help="野生型受体 PDB")
    p_mut.add_argument("-p", "--pose", required=True, help="野生型结合构象 SDF")
    p_mut.add_argument("-m", "--mutations", required=True, help="突变列表（例如 A:G143A,A:F129L）")
    p_mut.add_argument("--tier", default="fast", choices=["fast", "standard", "pro"])
    p_mut.add_argument("--allow-local-ifd", action="store_true", help="强制开启局部侧链 IFD（推荐长柔性配体）")
    p_mut.add_argument("--disable-catalytic-axis", action="store_true", help="关闭催化几何与 ESM-2 辅助轴")
    p_mut.add_argument("-o", "--out-json", default="", help="可选结果保存 JSON 路径")
    p_mut.add_argument("--lang", default="zh", choices=["zh", "en"], help="报告导出语言 (zh / en)")
    p_mut.add_argument("--report-html", default="", help="可选科研机制报告 HTML 保存路径")
    p_mut.add_argument("--report-md", default="", help="可选科研机制报告 Markdown 保存路径")

    p_aud = sub.add_parser("audit", help="运行四大农林机制专项物理审计")
    p_aud.add_argument("--pillar", required=True, choices=["selectivity", "microstate", "covalent", "metabolism"])
    p_aud.add_argument("-r", "--receptor", required=True, help="受体 PDB")
    p_aud.add_argument("-l", "--ligand", required=True, help="配体 SDF")
    p_aud.add_argument("--nontarget-receptor", default="", help="支柱 1 对照非靶标受体 PDB")
    p_aud.add_argument("--control-ligand", default="", help="支柱 2 对照微态 SDF")
    p_aud.add_argument("--tier", default="fast", choices=["fast", "standard", "pro"])
    p_aud.add_argument("-o", "--out-json", default="", help="可选完整结果保存 JSON 路径")
    p_aud.add_argument("--lang", default="zh", choices=["zh", "en"], help="报告导出语言 (zh / en)")
    p_aud.add_argument("--report-html", default="", help="可选机制审计报告 HTML 保存路径")
    p_aud.add_argument("--report-md", default="", help="可选机制审计报告 Markdown 保存路径")

    p_srv = sub.add_parser("serve", help="启动独立的 AgroDock FastAPI 服务")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8196)

    args = parser.parse_args()
    ensure_runtime_paths()

    if args.cmd == "doctor":
        if args.json:
            rep = resolve_profiles(args.profile)
            rep["freeze"] = verify_freeze_integrity()
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            print(doctor_text(args.profile))
            fr = verify_freeze_integrity()
            print(f"\n[核心模块 SHA-256 冻结校验] {'PASS' if fr['ok'] else 'MISMATCH'}")
        return 0

    if args.cmd == "profiles":
        rep = {
            "profiles": resolve_profiles("auto"),
            "freeze": verify_freeze_integrity(),
        }
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "fetch-models":
        sys.path.insert(0, str(AGRODOCK_ROOT / "scripts"))
        from fetch_models import fetch_tier_assets
        res = fetch_tier_assets(
            args.tier,
            Path(args.target_dir),
            dry_run=args.dry_run,
            mirror_prefix=args.mirror_prefix or None,
            skip_gnina=args.skip_gnina,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "dock":
        if args.tier == "fast" and not args.report:
            from agrodock.fast_engine import run_fast_docking
            res = run_fast_docking(
                args.receptor,
                args.ligand,
                args.out_dir,
                center=tuple(args.center) if args.center else None,
                box_size=tuple(args.size),
                force_cpu=args.cpu,
                seed=args.seed,
            )
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0
        return _run_server_dock(args)

    if args.cmd == "mutate":
        from fastapi.testclient import TestClient
        from agrodock.server import app

        client = TestClient(app)
        with open(args.receptor, "rb") as rf, open(args.pose, "rb") as pf:
            r = client.post(
                "/api/agro/mutation-scan",
                data={
                    "mutations": args.mutations,
                    "tier": args.tier,
                    "allow_local_ifd": "true" if args.allow_local_ifd else "false",
                    "enable_catalytic_axis": "false" if args.disable_catalytic_axis else "true",
                },
                files={
                    "wt_receptor_file": ("receptor.pdb", rf, "chemical/x-pdb"),
                    "wt_pose_file": ("pose.sdf", pf, "chemical/x-mdl-sdfile"),
                },
            )
        if r.status_code != 200:
            print(r.text, file=sys.stderr)
            return 1
        jid = r.json()["job_id"]
        while True:
            st = client.get(f"/api/agro/mutation-scan/{jid}").json()
            if st["status"] in ("completed", "failed"):
                break
            time.sleep(0.5)
        if args.out_json:
            jp = Path(args.out_json)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
        if st.get("status") == "completed":
            if args.report_html:
                rh = client.get(f"/api/agro/mutation-scan/{jid}/report", params={"format": "html", "lang": args.lang})
                if rh.status_code == 200:
                    hp = Path(args.report_html)
                    hp.parent.mkdir(parents=True, exist_ok=True)
                    hp.write_text(rh.text, encoding="utf-8")
            if args.report_md:
                rm = client.get(f"/api/agro/mutation-scan/{jid}/report", params={"format": "md", "lang": args.lang})
                if rm.status_code == 200:
                    mp = Path(args.report_md)
                    mp.parent.mkdir(parents=True, exist_ok=True)
                    mp.write_text(rm.text, encoding="utf-8")
        print(json.dumps(st, indent=2, ensure_ascii=False))
        return 0 if st["status"] == "completed" else 1

    if args.cmd == "audit":
        from fastapi.testclient import TestClient
        from agrodock.server import app
        from app.modules.reports.agro_guidance_builder import (
            render_mech_audit_report_html,
            render_mech_audit_report_markdown,
        )

        client = TestClient(app)
        files = {
            "receptor_file": ("receptor.pdb", Path(args.receptor).read_bytes(), "chemical/x-pdb"),
            "ligand_file": ("ligand.sdf", Path(args.ligand).read_bytes(), "chemical/x-mdl-sdfile"),
        }
        if args.nontarget_receptor:
            files["nontarget_receptor_file"] = (
                "nontarget.pdb",
                Path(args.nontarget_receptor).read_bytes(),
                "chemical/x-pdb",
            )
        if args.control_ligand:
            files["control_ligand_file"] = (
                "control.sdf",
                Path(args.control_ligand).read_bytes(),
                "chemical/x-mdl-sdfile",
            )
        r = client.post("/api/agro/mech-audit", data={"pillar": args.pillar, "tier": args.tier, "lang": args.lang}, files=files)
        if r.status_code != 200:
            print(r.text, file=sys.stderr)
            return 1
        res_payload = r.json()
        if args.out_json:
            jp = Path(args.out_json)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(res_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.report_html:
            hp = Path(args.report_html)
            hp.parent.mkdir(parents=True, exist_ok=True)
            hp.write_text(render_mech_audit_report_html(res_payload, lang=args.lang), encoding="utf-8")
        if args.report_md:
            mp = Path(args.report_md)
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text(render_mech_audit_report_markdown(res_payload, lang=args.lang), encoding="utf-8")
        printable = dict(res_payload)
        if "docked_pose_sdf" in printable:
            printable["docked_pose_sdf_present"] = bool(printable.pop("docked_pose_sdf"))
        print(json.dumps(printable, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "serve":
        import uvicorn
        uvicorn.run("agrodock.server:app", host=args.host, port=args.port, log_level="info")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

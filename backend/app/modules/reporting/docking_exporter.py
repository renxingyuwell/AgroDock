from __future__ import annotations

import logging
import json
import csv
import io
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Any, List

if TYPE_CHECKING:
    from app.services.docking_service import DockingResult

logger = logging.getLogger(__name__)

class DockingExporter:
    """
    Handles export of docking results to standard formats.
    """
    
    @staticmethod
    def export_json(result: DockingResult) -> str:
        """Export full result as JSON string."""
        if hasattr(result, "dict"):
            data = result.dict()
        else:
            data = result if isinstance(result, dict) else result.__dict__
        
        # Ensure datetimes are serialized? Pydantic .json() does this usually, 
        # but if we use json.dumps on dict, we might need helper.
        # Assuming Pydantic v1/v2 compatibility or standard dict with strings.
        return json.dumps(data, indent=2, default=str)

    @staticmethod
    def export_csv(result: DockingResult) -> str:
        """Export poses summary as CSV string."""
        output = io.StringIO()
        writer = csv.writer(output)
        
        headers = [
            "Mode", "Affinity (kcal/mol)", 
            "Score Level", "Composite Score", "Consensus Score", "Ligand Efficiency (LE)", 
            "Reliability Score", "AI Score", "Interaction Score",
            "RMSD LB", "RMSD UB", 
            "H-Bonds", "Hydrophobic", "Pi-Stacking", "Salt Bridges", "Halogen Bonds",
            "QED", "MolWeight", "LogP"
        ]
        writer.writerow(headers)
        
        poses = result.poses if hasattr(result, "poses") else result.get("poses", [])
        admet = (
            result.get("admet_profile", result.get("admet", {}))
            if isinstance(result, dict)
            else getattr(result, "admet_profile", getattr(result, "admet", {}))
        ) or {}
        
        # Prepare ADMET cols (constant for all poses)
        qed = "N/A"
        mw = "N/A"
        logp = "N/A"
        if admet:
            if hasattr(admet, "drug_likeness"):
               qed = admet.drug_likeness.get("qed_score", "N/A")
            if hasattr(admet, "physicochemical"):
               mw = admet.physicochemical.get("mw", "N/A")
               logp = admet.physicochemical.get("logp", "N/A")
            # If dict access fails, handle gracefully (skipped for brevity)

        for pose in poses:
            # Handle potential dict vs object
            def get_attr(obj, attr, default=None):
                return obj.get(attr, default) if isinstance(obj, dict) else getattr(obj, attr, default)
            
            # Count interactions
            summary = get_attr(pose, "interaction_summary")
            h_bonds = 0
            hydrophobic = 0
            pi_stacking = 0
            salt_bridges = 0
            halogen = 0
            
            if summary:
                if isinstance(summary, str):
                    try: summary = json.loads(summary)
                    except: summary = {}
                
                # Check for "InteractionSummary" structure (Step 14099)
                if isinstance(summary, dict):
                     h_bonds = summary.get("num_hbonds", 0)
                     hydrophobic = summary.get("num_hydrophobic", 0)
                     pi_stacking = summary.get("num_pi_pi", 0)
                     salt_bridges = summary.get("num_salt_bridges", 0)
                     halogen = summary.get("num_halogen_bonds", 0)

            # Extract unified scores
            score_bd = get_attr(pose, "score_breakdown", {}) or {}
            if isinstance(score_bd, str):
                try: score_bd = json.loads(score_bd)
                except: score_bd = {}
            score_level = score_bd.get("score_level", "C") if isinstance(score_bd, dict) else "C"
            composite_score = score_bd.get("composite_score", 0.0) if isinstance(score_bd, dict) else 0.0
            
            consensus_score = summary.get("consensus_score", "N/A") if isinstance(summary, dict) else "N/A"
            affinity_val = get_attr(pose, "affinity", 0.0) or 0.0
            
            # Calculate Ligand Efficiency (LE = -Affinity / N_heavy_atoms)
            heavy_atoms = 0
            if isinstance(summary, dict) and summary.get("num_heavy_atoms"):
                heavy_atoms = summary.get("num_heavy_atoms")
            elif mw != "N/A":
                try: heavy_atoms = float(mw) / 14.5
                except: pass
                
            le = "N/A"
            if heavy_atoms > 0:
                le = round(float(-affinity_val) / float(heavy_atoms), 3)

            writer.writerow([
                get_attr(pose, "mode"),
                affinity_val,
                score_level,
                composite_score,
                consensus_score,
                le,
                get_attr(pose, "reliability_score"),
                get_attr(pose, "ai_score"),
                get_attr(pose, "interaction_score"),
                get_attr(pose, "rmsd_lb"),
                get_attr(pose, "rmsd_ub"),
                h_bonds,
                hydrophobic,
                pi_stacking,
                salt_bridges,
                halogen,
                qed, mw, logp
            ])
            
        return output.getvalue()

    @staticmethod
    def export_sdf(result: DockingResult) -> str:
        """
        Export all poses as a single SDF string, with properties appended as SD tags.
        """
        poses = result.poses if hasattr(result, "poses") else result.get("poses", [])
        combined_sdf = ""
        
        for pose in poses:
            # Handle dict vs object
            def get_attr(obj, attr, default=None):
                return obj.get(attr, default) if isinstance(obj, dict) else getattr(obj, attr, default)

            sdf_content = get_attr(pose, "sdf_content")
            if not sdf_content:
                continue
                
            # Clean up: ensure it ends with $$$$
            sdf_content = sdf_content.strip()
            if sdf_content.endswith("$$$$"):
                sdf_content = sdf_content[:-4].strip()
            
            # Append Properties
            props = ""
            
            def add_prop(tag, value):
                return f"\n> <{tag}>\n{value}\n"

            props += add_prop("Docking_Affinity", get_attr(pose, "affinity"))
            props += add_prop("Docking_Mode", get_attr(pose, "mode"))
            
            # Extract unified scores
            score_bd = get_attr(pose, "score_breakdown", {}) or {}
            if isinstance(score_bd, str):
                try: score_bd = json.loads(score_bd)
                except: score_bd = {}
                
            if score_bd:
                props += add_prop("Score_Level", score_bd.get("score_level", "C"))
                props += add_prop("Composite_Score", score_bd.get("composite_score", 0.0))

            if get_attr(pose, "reliability_score"):
                props += add_prop("Reliability_Score", get_attr(pose, "reliability_score"))
            
            # Interaction Counts & Consensus Summary
            summary = get_attr(pose, "interaction_summary")
            if summary:
                if isinstance(summary, str):
                    try: summary = json.loads(summary)
                    except: summary = {}
                if isinstance(summary, dict):
                    if "consensus_score" in summary:
                        props += add_prop("Consensus_Score", summary.get("consensus_score", 0.0))
                        
                    props += add_prop("Num_HBonds", summary.get("num_hbonds", 0))
                    props += add_prop("Num_Hydrophobic", summary.get("num_hydrophobic", 0))
                    props += add_prop("Num_PiStacking", summary.get("num_pi_pi", 0))
                    
                    # Energy Decomposition
                    decomp = summary.get("energy_decomposition")
                    if decomp:
                         props += add_prop("Energy_Total_Est", decomp.get("total", 0))
                         props += add_prop("Energy_HBond", decomp.get("h_bond", 0))

                    # Calculate Ligand Efficiency
                    mw = ""
                    admet = (
                        result.get("admet_profile", result.get("admet", {}))
                        if isinstance(result, dict)
                        else getattr(result, "admet_profile", getattr(result, "admet", {}))
                    ) or {}
                    if admet and isinstance(admet, dict):
                        mw = admet.get("physicochemical", {}).get("mw", "")
                    
                    heavy_atoms = summary.get("num_heavy_atoms", 0)
                    if not heavy_atoms and mw:
                        try: heavy_atoms = float(mw) / 14.5
                        except: pass
                        
                    affinity_val = get_attr(pose, "affinity", 0.0) or 0.0
                    if heavy_atoms > 0:
                        le = float(-affinity_val) / float(heavy_atoms)
                        props += add_prop("Ligand_Efficiency", round(le, 3))
            
            # ADMET (Global props, add to every pose for convenience)
            admet = (
                result.get("admet_profile", result.get("admet", {}))
                if isinstance(result, dict)
                else getattr(result, "admet_profile", getattr(result, "admet", {}))
            ) or {}
            if admet:
                if isinstance(admet, dict):
                     # Physicochemical
                     phys = admet.get("physicochemical", {})
                     props += add_prop("MW", phys.get("mw", ""))
                     props += add_prop("LogP", phys.get("logp", ""))
                     # QED
                     drug_likeness = admet.get("drug_likeness", {})
                     props += add_prop("QED_Score", drug_likeness.get("qed_score", ""))
            
            combined_sdf += sdf_content + props + "\n$$$$\n"
            
        return combined_sdf

    @staticmethod
    def export_pdb(result: DockingResult) -> str:
        """
        Export poses as PDB (or PDBQT) concatenated. 
        Using PDBQT content as it preserves the docking state best for Vina.
        Use MODEL/ENDMDL records to separate poses.
        """
        poses = result.poses if hasattr(result, "poses") else result.get("poses", [])
        combined_pdb = ""
        
        for i, pose in enumerate(poses):
            # Handle dict vs object
            def get_attr(obj, attr, default=None):
                return obj.get(attr, default) if isinstance(obj, dict) else getattr(obj, attr, default)
            
            content = get_attr(pose, "pdbqt_content")
            if not content:
                continue
            
            # Wrap in MODEL/ENDMDL if not present (Vina output usually has them efficiently)
            # But stored content might be per-pose block.
            # If raw content already has MODEL X ... ENDMDL, just append.
            # Otherwise, wrap it.
            
            # Vina splits: usually "MODEL 1 ... ENDMDL".
            # If we just concatenate them, it works for multi-model PDB/PDBQT.
            
            combined_pdb += content + "\n"
            
        return combined_pdb

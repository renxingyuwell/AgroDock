import logging
import math
import os
import re
from typing import List, Dict, Optional, Tuple

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem.Draw import rdMolDraw2D
    from rdkit.Geometry import Point3D
except ImportError:
    Chem = None

logger = logging.getLogger(__name__)

class InteractionMapGenerator:
    """
    Maestro-style 2D Interaction Diagram (Fixed & Stable Version).
    
    Restores the 'Stable Ring Layout' which places residues in a clean orbit.
    Implements robust 3-Pass 3D Tube rendering for the ligand.
    """
    
    # Maestro Color Palette
    COLORS = {
        'HYDROPHOBIC': '#66BB6A',  # Green
        'NEGATIVE': '#EF5350',     # Red
        'POSITIVE': '#42A5F5',     # Blue
        'POLAR': '#26C6DA',        # Cyan
        'OTHER': '#9E9E9E'         # Grey
    }

    RES_TYPES = {
        'ALA': 'HYDROPHOBIC', 'VAL': 'HYDROPHOBIC', 'ILE': 'HYDROPHOBIC', 
        'LEU': 'HYDROPHOBIC', 'MET': 'HYDROPHOBIC', 'PHE': 'HYDROPHOBIC', 
        'TYR': 'HYDROPHOBIC', 'TRP': 'HYDROPHOBIC', 'PRO': 'HYDROPHOBIC',
        'ASP': 'NEGATIVE', 'GLU': 'NEGATIVE',
        'LYS': 'POSITIVE', 'ARG': 'POSITIVE', 'HIS': 'POSITIVE',
        'SER': 'POLAR', 'THR': 'POLAR', 'ASN': 'POLAR', 'GLN': 'POLAR', 
        'CYS': 'POLAR', 'GLY': 'OTHER'
    }

    def __init__(self):
        if not Chem:
            logger.error("RDKit is not installed.")

    def generate_interaction_map(self, receptor_path: str, ligand_path: str, output_file: str = None) -> Optional[str]:
        # 1. Load Ligand
        mol = self._load_ligand(ligand_path)
        if not mol:
            logger.error("Failed to load ligand")
            return None

        # 2. Analyze Interactions
        interactions = self._analyze_interactions(receptor_path, ligand_path)
        
        # 3. Generate Layout & SVG
        svg_content = self._visualize_stable_ring(mol, interactions)

        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(svg_content)
        
        return svg_content

    def _visualize_stable_ring(self, mol, interactions: List[Dict]) -> str:
        W, H = 1000, 800
        
        # --- Step 1: Prepare Molecule ---
        try:
            mc = rdMolDraw2D.PrepareMolForDrawing(mol)
        except:
            mc = mol
        try:
            AllChem.Compute2DCoords(mc)
        except: pass

        # Get atom coords
        drawer = rdMolDraw2D.MolDraw2DSVG(W, H)
        drawer.drawOptions().padding = 0.2
        drawer.DrawMolecule(mc)
        drawer.FinishDrawing()
        
        atom_coords = {}
        for i in range(mc.GetNumAtoms()):
            p = drawer.GetDrawCoords(i)
            atom_coords[i] = (p.x, p.y)

        # --- Step 2: Convex Hull Perimeter Layout ---
        bubbles = self._calculate_ring_layout(interactions, atom_coords)
        
        # --- Step 3: PAINTER'S ALGORITHM (Strict Z-Order) ---
        defs = self._generate_defs()
        
        # Layer 1 (Bottom): Contour ribbon
        contour_svg = self._draw_contour(bubbles)
        
        # Layer 2 (Middle): Interaction lines
        lines_svg = self._draw_interaction_lines(bubbles)
        
        # Layer 3 (Upper Middle): Residue bubbles
        bubbles_svg = self._draw_bubbles(bubbles)
        
        # Layer 4 (TOP): Ligand stack - MUST BE LAST
        ligand_svg = self._render_ligand_4pass(mc, W, H)
        
        # Layer 5 (UI): Legend
        legend_svg = self._draw_legend(W, H)

        return f"""<svg version='1.1' baseProfile='full' width='{W}' height='{H}' xmlns='http://www.w3.org/2000/svg'>
{defs}
<rect width='100%' height='100%' fill='white'/>
{contour_svg}
{lines_svg}
{bubbles_svg}
{ligand_svg}
{legend_svg}
</svg>"""

    def _calculate_ring_layout(self, interactions, atom_coords):
        """
        ADAPTIVE ELLIPTICAL LAYOUT (STABLE - NO KNOTTING):
        Places bubbles on ellipse, sorts by polar angle.
        Mathematically guaranteed clean loop.
        """
        if not atom_coords:
            return []
        
        # Calculate ligand bounding box
        coords = list(atom_coords.values())
        min_x = min(p[0] for p in coords)
        max_x = max(p[0] for p in coords)
        min_y = min(p[1] for p in coords)
        max_y = max(p[1] for p in coords)
        
        cx = (min_x + max_x) / 2
        cy = (min_y + max_y) / 2
        w = max_x - min_x
        h = max_y - min_y
        
        # Ellipse radii (GOLDEN STANDARD: w/2 + 75, h/2 + 75)
        BUFFER = 75.0
        rx = max(120.0, w / 2 + BUFFER)
        ry = max(120.0, h / 2 + BUFFER)
        
        # Group Interactions by Residue
        res_map = {}
        for inter in interactions:
            key = f"{inter['residue_name']} {inter['residue_number']}"
            if key not in res_map:
                res_map[key] = inter.copy()
                res_map[key]['atoms'] = [inter['ligand_atom_idx']]
            else:
                res_map[key]['atoms'].append(inter['ligand_atom_idx'])
        
        bubbles = []
        
        for key, data in res_map.items():
            anchor_idx = data['atoms'][0]
            if anchor_idx not in atom_coords: continue
            
            ax, ay = atom_coords[anchor_idx]
            
            # Calculate angle from centroid
            dx = ax - cx
            dy = ay - cy
            angle = math.atan2(dy, dx)
            
            # Place on ellipse
            bx = cx + rx * math.cos(angle)
            by = cy + ry * math.sin(angle)
            
            bubbles.append({
                'label': key,
                'res_name': data['residue_name'],
                'res_num': data['residue_number'],
                'type': data['type'],
                'bx': bx, 'by': by,
                'ax': ax, 'ay': ay,
                'angle': angle,
                'cx': cx, 'cy': cy
            })
        
        # POLAR ANGLE SORTING (Guaranteed no knots)
        bubbles.sort(key=lambda x: x['angle'])
        
        # Bubble-Bubble Repulsion
        MIN_BUBBLE_DIST = 50.0
        
        for _ in range(150):
            adjusted = False
            for i in range(len(bubbles)):
                for j in range(i + 1, len(bubbles)):
                    bi, bj = bubbles[i], bubbles[j]
                    
                    dx = bi['bx'] - bj['bx']
                    dy = bi['by'] - bj['by']
                    d = math.sqrt(dx*dx + dy*dy)
                    
                    if d < MIN_BUBBLE_DIST and d > 0.1:
                        # Push apart
                        overlap = MIN_BUBBLE_DIST - d
                        push_x = (dx / d) * (overlap / 2 + 2)
                        push_y = (dy / d) * (overlap / 2 + 2)
                        
                        bi['bx'] += push_x
                        bi['by'] += push_y
                        bj['bx'] -= push_x
                        bj['by'] -= push_y
                        
                        # Update angles
                        bi['angle'] = math.atan2(bi['by'] - cy, bi['bx'] - cx)
                        bj['angle'] = math.atan2(bj['by'] - cy, bj['bx'] - cx)
                        
                        adjusted = True
            if not adjusted:
                break
        
        bubbles.sort(key=lambda x: x['angle'])
        return bubbles

    def _render_ligand_4pass(self, mol, W, H):
        """
        Black Plastic 4-Pass Rendering (Maestro Style).
        """
        def get_svg(bond_w, color_mode, opacity, blur=False, offset=(0,0)):
            d = rdMolDraw2D.MolDraw2DSVG(W, H)
            opts = d.drawOptions()
            opts.clearBackground = False
            opts.padding = 0.2
            opts.bondLineWidth = bond_w
            
            if color_mode == 'white':
                opts.useBWAtomPalette()
            elif color_mode == 'black':
                opts.useBWAtomPalette()
            
            d.DrawMolecule(mol)
            d.FinishDrawing()
            svg = d.GetDrawingText()
            
            try:
                idx_svg = svg.find('<svg')
                if idx_svg == -1: return ""
                idx_start = svg.find('>', idx_svg)
                if idx_start == -1: return ""
                idx_end = svg.rfind('</svg>')
                if idx_end == -1: return ""
                body = svg[idx_start+1 : idx_end]
            except:
                return ""
            
            if color_mode == 'white':
                body = body.replace('stroke:#000000', 'stroke:#FFFFFF').replace('fill:#000000', 'fill:#FFFFFF')
            elif color_mode == 'black':
                # Force pure black
                body = body.replace('stroke:#', 'stroke:#000000; original-stroke:#').replace('fill:#', 'fill:#000000; original-fill:#')
            
            style = f"opacity:{opacity};"
            if blur: style += "filter:url(#shadowBlur);"
            
            transform = ""
            if offset != (0,0):
                transform = f" transform='translate({offset[0]},{offset[1]})'"
            
            return f"<g style='{style}'{transform}>{body}</g>"

        # GOLDEN STANDARD: BLACK GLOSSY TUBE
        # Layer 1: Halo (White, 10px, Opacity 1.0) - Cuts it out
        l1 = get_svg(10, 'white', 1.0)
        # Layer 2: Body (Almost Black #101010, 5px)
        l2_svg = get_svg(5, 'color', 1.0)
        # Force #101010
        l2 = l2_svg.replace('stroke:#', 'stroke:#101010; orig:#').replace('fill:#', 'fill:#101010; orig:#')
        # Layer 3: Highlight (White, 1.5px, Opacity 0.4)
        l3 = get_svg(1.5, 'white', 0.4)
        
        return f"<g id='ligand_stack'>{l1}{l2}{l3}</g>"

    def _draw_contour(self, bubbles):
        """
        GRADIENT FLOW SPLINE (Catmull-Rom through bubble centers).
        Each segment blends from Bubble[i] color to Bubble[i+1] color.
        """
        if not bubbles or len(bubbles) < 3:
            return ""
        
        # Use bubble positions for Catmull-Rom spline
        pts = [(b['bx'], b['by']) for b in bubbles]
        n = len(pts)
        
        svg_parts = []
        
        for i in range(n):
            p0 = pts[(i - 1) % n]
            p1 = pts[i]
            p2 = pts[(i + 1) % n]
            p3 = pts[(i + 2) % n]
            
            # Get colors for gradient
            res_cls1 = self.RES_TYPES.get(bubbles[i]['res_name'], 'OTHER')
            res_cls2 = self.RES_TYPES.get(bubbles[(i + 1) % n]['res_name'], 'OTHER')
            col1 = self.COLORS.get(res_cls1, '#66BB6A')
            col2 = self.COLORS.get(res_cls2, '#66BB6A')
            
            # Catmull-Rom to Cubic Bezier
            tension = 0.5
            t1x = (p2[0] - p0[0]) * tension
            t1y = (p2[1] - p0[1]) * tension
            t2x = (p3[0] - p1[0]) * tension
            t2y = (p3[1] - p1[1]) * tension
            
            c1x = p1[0] + t1x / 3.0
            c1y = p1[1] + t1y / 3.0
            c2x = p2[0] - t2x / 3.0
            c2y = p2[1] - t2y / 3.0
            
            # Create gradient for this segment
            grad_id = f"contour_grad_{i}"
            seg_path = f"M {p1[0]:.1f} {p1[1]:.1f} C {c1x:.1f} {c1y:.1f}, {c2x:.1f} {c2y:.1f}, {p2[0]:.1f} {p2[1]:.1f}"
            
            svg_parts.append(f"""
            <defs>
              <linearGradient id='{grad_id}' x1='0%' y1='0%' x2='100%' y2='0%'>
                <stop offset='0%' stop-color='{col1}' stop-opacity='0.5'/>
                <stop offset='100%' stop-color='{col2}' stop-opacity='0.5'/>
              </linearGradient>
            </defs>
            <path d='{seg_path}' stroke='url(#{grad_id})' stroke-width='6' fill='none' stroke-linecap='round' filter='url(#contourBlur)'/>
            """)
        
        return "".join(svg_parts)

    def _draw_interaction_lines(self, bubbles):
        """Maestro-style interaction lines with semantic colors and arrowheads."""
        lines = []
        for b in bubbles:
            if b['type'] not in ['H-Bond', 'Salt Bridge', 'Metal Complex', 'Pi-Stacking']:
                continue
            
            # GOLDEN STANDARD STYLING
            color = '#FF4081'  # H-Bond: Magenta
            dash = '4,4'
            width = '1.5'
            use_arrow = True
            
            if b['type'] == 'Salt Bridge':
                color = '#F44336'  # Vibrant Red
                width = '2'
                dash = '4,4'
                use_arrow = False
            elif b['type'] == 'Pi-Stacking':
                color = '#4CAF50'  # Green
                dash = '4,4'
                use_arrow = False
            
            # Calculate curved path (quadratic bezier)
            bx, by = b['bx'], b['by']
            ax, ay = b['ax'], b['ay']
            
            # Control point: offset perpendicular
            mx = (bx + ax) / 2
            my = (by + ay) / 2
            dx = ax - bx
            dy = ay - by
            length = math.sqrt(dx*dx + dy*dy)
            if length > 0:
                nx = -dy / length * 15
                ny = dx / length * 15
            else:
                nx, ny = 0, 0
            
            cx = mx + nx
            cy = my + ny
            
            path = f"M {bx:.1f} {by:.1f} Q {cx:.1f} {cy:.1f} {ax:.1f} {ay:.1f}"
            
            # Add arrowhead marker for H-bonds
            marker_attr = " marker-end='url(#arrowhead)'" if use_arrow else ""
            
            lines.append(f"""
            <path d='{path}' stroke='{color}' stroke-width='{width}' stroke-dasharray='{dash}' fill='none' opacity='0.8'{marker_attr}/>
            """)
        return "".join(lines)

    def _draw_bubbles(self, bubbles):
        """Polished spherical bubbles with off-center gradient and text outlines."""
        svg = []
        R = 20
        for b in bubbles:
            res_cls = self.RES_TYPES.get(b['res_name'], 'OTHER')
            fill_col = self.COLORS.get(res_cls, '#9E9E9E')
            gid = f"g_{b['res_name']}_{b['res_num']}"
            svg.append(f"""
            <defs>
              <radialGradient id='{gid}' cx='30%' cy='30%'>
                <stop offset='0%' stop-color='white' stop-opacity='0.9'/>
                <stop offset='100%' stop-color='{fill_col}'/>
              </radialGradient>
            </defs>
            <circle cx='{b['bx']+2}' cy='{b['by']+2}' r='{R}' fill='rgba(0,0,0,0.15)'/>
            <circle cx='{b['bx']}' cy='{b['by']}' r='{R}' fill='url(#{gid})' stroke='white' stroke-width='1'/>
            <text x='{b['bx']}' y='{b['by']-2}' text-anchor='middle' font-family='Arial' font-weight='bold' font-size='10' fill='#333' stroke='white' stroke-width='2' paint-order='stroke'>{b['res_name']}</text>
            <text x='{b['bx']}' y='{b['by']+9}' text-anchor='middle' font-family='Arial' font-size='8' fill='#555' stroke='white' stroke-width='1.5' paint-order='stroke'>{b['res_num']}</text>
            """)
        return "".join(svg)

    def _generate_defs(self):
        return """
        <defs>
          <filter id='shadowBlur' x='-50%' y='-50%' width='200%' height='200%'>
            <feGaussianBlur stdDeviation='4'/>
          </filter>
          <filter id='contourBlur' x='-50%' y='-50%' width='200%' height='200%'>
            <feGaussianBlur stdDeviation='0.8'/>
          </filter>
          <marker id='arrowhead' markerWidth='10' markerHeight='10' refX='8' refY='3' orient='auto'>
            <polygon points='0 0, 10 3, 0 6' fill='#FF4081'/>
          </marker>
        </defs>
        """
    
    def _draw_legend(self, W, H):
        """Draw legend in top-right corner showing residue colors and interaction types."""
        x_start = W - 160
        y_start = 20
        
        items = [
            ('circle', '#66BB6A', 'Hydrophobic'),
            ('circle', '#2196F3', 'Positive'),
            ('circle', '#F44336', 'Negative'),
            ('circle', '#00BCD4', 'Polar'),
            ('line', '#FF4081', 'H-Bond'),
            ('line', '#F44336', 'Salt Bridge'),
        ]
        
        svg = ["<g id='legend'>"]
        
        for i, (shape, color, label) in enumerate(items):
            y = y_start + i * 22
            
            if shape == 'circle':
                svg.append(f"<circle cx='{x_start}' cy='{y}' r='7' fill='{color}' stroke='white' stroke-width='1'/>")
            else:  # line
                svg.append(f"<line x1='{x_start - 10}' y1='{y}' x2='{x_start + 10}' y2='{y}' stroke='{color}' stroke-width='2' stroke-dasharray='3,3'/>")
            
            svg.append(f"<text x='{x_start + 15}' y='{y + 4}' font-family='Arial' font-size='11' fill='#333'>{label}</text>")
        
        svg.append("</g>")
        return "".join(svg)

    # --- Loading Logic ---
    def _load_ligand(self, path):
        if not os.path.exists(path): return None
        try:
            if path.endswith('.sdf'): return Chem.SDMolSupplier(path)[0]
            if path.endswith('.pdb'): return Chem.MolFromPDBFile(path, removeHs=False)
            if path.endswith('.pdbqt'): return self._pdbqt_to_mol(path)
        except: return None
        return None

    def _pdbqt_to_mol(self, path):
        # Robust PDBQT parser with geometry-based bonding
        atom_map = {'A':'C','C':'C','N':'N','O':'O','S':'S','H':'H','F':'F','Cl':'Cl','Br':'Br','I':'I','P':'P','MG':'Mg','CA':'Ca','MN':'Mn','ZN':'Zn','FE':'Fe'}
        
        atoms_data = []
        try:
            with open(path, 'r') as f:
                for line in f:
                    if line.startswith(('ATOM', 'HETATM')):
                        # Parse coordinates and element
                        try:
                            x = float(line[30:38])
                            y = float(line[38:46])
                            z = float(line[46:54])
                            
                            # Parse atom type for element
                            atom_type = line[77:79].strip() if len(line) >= 79 else ''
                            if not atom_type:
                                # Fallback to name
                                atom_name = line[12:16].strip()
                                atom_type = atom_name[0]
                            
                            element = atom_map.get(atom_type.upper(), 'C')
                            if len(element) > 1: element = element.capitalize() # e.g. Mg
                            
                            atoms_data.append({
                                'x': x, 'y': y, 'z': z,
                                'element': element
                            })
                        except:
                            continue
        except Exception as e:
            logger.error(f"PDBQT read error: {e}")
            return None

        if not atoms_data:
            return None

        # Build RWMol
        mol = Chem.RWMol()
        conf = Chem.Conformer(len(atoms_data))
        
        # Add Atoms
        for i, data in enumerate(atoms_data):
            a = Chem.Atom(data['element'])
            mol.AddAtom(a)
            conf.SetAtomPosition(i, Point3D(data['x'], data['y'], data['z']))
            
        mol.AddConformer(conf)
        
        # Add Bonds based on distance (simple heuristic)
        # C-C bond is ~1.54, C-H ~1.09. Threshold ~1.7 is reasonable, but generous 1.9 covers most.
        # Avoid H-H bonds usually.
        # Complexity O(N^2), N~50 is fine.
        
        num_atoms = mol.GetNumAtoms()
        for i in range(num_atoms):
            p1 = conf.GetAtomPosition(i)
            e1 = mol.GetAtomWithIdx(i).GetSymbol()
            
            for j in range(i + 1, num_atoms):
                p2 = conf.GetAtomPosition(j)
                e2 = mol.GetAtomWithIdx(j).GetSymbol()
                
                dist_sq = (p1.x-p2.x)**2 + (p1.y-p2.y)**2 + (p1.z-p2.z)**2
                
                # Thresholds squared
                # Generous bonding: < 1.85 Angstrom (covers most covalent)
                # S-S is 2.05, so maybe 2.1
                thresh = 1.9
                if e1 == 'S' or e2 == 'S' or e1 == 'P' or e2 == 'P' or \
                   e1 == 'Cl' or e2 == 'Cl' or e1 == 'I' or e2 == 'I':
                   thresh = 2.4
                
                if dist_sq < (thresh * thresh):
                    # Check if bond already exists (unlikely in new RWMol)
                    mol.AddBond(i, j, Chem.BondType.SINGLE)
        
        # Sanitize to fix valences
        mol = mol.GetMol()
        try:
            Chem.SanitizeMol(mol)
        except:
            # If sanitization fails (often due to bad valences from single bonds), 
            # we try to partial sanitize or just ignore.
            # Visuals are more important than chemistry correctness here.
            pass
            
        return mol

    def _analyze_interactions(self, r_path, l_path):
        # Simplified Geometric Analysis
        mol = self._load_ligand(l_path)
        if not mol: return []
        rec_atoms = self._parse_receptor(r_path)
        if not rec_atoms: return []
        
        conf = mol.GetConformer()
        inter = []
        seen = set()
        
        for i in range(mol.GetNumAtoms()):
            lp = conf.GetAtomPosition(i)
            for ra in rec_atoms:
                dx, dy, dz = lp.x-ra['x'], lp.y-ra['y'], lp.z-ra['z']
                dist = math.sqrt(dx*dx+dy*dy+dz*dz)
                
                if dist < 4.5:
                    key = f"{ra['res_name']}{ra['res_num']}"
                    if key in seen: continue
                    
                    itype = 'Hydrophobic'
                    if dist < 3.8 and ra['element'] in ['N','O']: itype = 'H-Bond'
                    if ra['res_name'] in ['ARG','LYS','ASP','GLU'] and dist < 4.2:
                        itype = 'Salt Bridge' # Broad classification
                    
                    inter.append({
                        'residue_name': ra['res_name'],
                        'residue_number': ra['res_num'],
                        'type': itype,
                        'ligand_atom_idx': i
                    })
                    seen.add(key)
        return inter

    def _parse_receptor(self, path):
        atoms = []
        if not os.path.exists(path): return []
        with open(path,'r') as f:
            for line in f:
                if line.startswith(('ATOM','HETATM')):
                    try:
                        atoms.append({
                            'x': float(line[30:38]), 'y': float(line[38:46]), 'z': float(line[46:54]),
                            'res_name': line[17:20].strip(), 'res_num': line[22:26].strip(),
                            'element': line[76:78].strip() if len(line)>76 else line[13:14].strip()
                        })
                    except: pass
        return atoms
# Singleton
generator = InteractionMapGenerator()

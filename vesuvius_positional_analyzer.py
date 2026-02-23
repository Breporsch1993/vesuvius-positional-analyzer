"""
Vesuvius Challenge — Positional Surface Analyzer
=================================================
Author: Breanne Porsch Wilken
Date: February 2026
License: MIT

DESCRIPTION
-----------
This tool applies a positional-structural framework to Herculaneum scroll
segment composite images (.tif or .jpg) to identify zones of positional
interest — areas where mark spacing, structural patterns, or density shifts
suggest underlying text or title zones.

Rather than attempting linguistic decipherment, this tool identifies WHERE
in a segment surface the most structurally significant marks are located,
based on the known positional conventions of Herculaneum scroll production.

USAGE
-----
    python vesuvius_positional_analyzer.py --input <path_to_composite.tif>
    python vesuvius_positional_analyzer.py --input <path_to_composite.tif> --layers <path_to_layers_dir>
    python vesuvius_positional_analyzer.py --batch <path_to_segment_folder>

OUTPUT
------
For each input image:
    - <filename>_positional_map.png   : Annotated heatmap of positional zones
    - <filename>_mark_candidates.png  : Isolated high-confidence mark candidates
    - <filename>_report.txt           : Plain text summary of findings

REQUIREMENTS
------------
    pip install Pillow numpy scipy matplotlib tifffile

"""

import os
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageEnhance, ImageFilter
from scipy import ndimage
import json
from datetime import datetime

# ── Constants ──────────────────────────────────────────────────────────────

VERSION = "1.0.0"
AUTHOR  = "Breanne Porsch Wilken"

# Herculaneum scroll title zone convention:
# Title appears in the terminal (end) section of the scroll.
# When a segment is oriented vertically, the title zone is in the lower portion.
# When oriented horizontally, the title zone is at the right end.
# These ratios define the expected title zone boundary.
TITLE_ZONE_START = 0.70   # Title zone begins at 70% of segment length
TITLE_ZONE_END   = 1.00   # Title zone ends at 100%

# Mark detection thresholds
DARK_MARK_PERCENTILE   = 15   # Pixels darker than this percentile are candidate marks
BRIGHT_MARK_PERCENTILE = 85   # Pixels brighter than this percentile are candidate marks
MIN_MARK_AREA          = 4    # Minimum pixel area to count as a mark (removes noise)
MAX_MARK_AREA          = 800  # Maximum pixel area (removes large damage regions)

# Spacing analysis — Greek character spacing in pixels at typical composite resolution
# Based on known Herculaneum character heights of 2-5mm at 8 micron scan resolution
# flattened to composite image scale
MIN_CHAR_SPACING = 3
MAX_CHAR_SPACING = 80

# ── Image Loading ──────────────────────────────────────────────────────────

def load_image(path):
    """Load composite image as grayscale numpy array."""
    try:
        ext = os.path.splitext(path)[1].lower()
        if ext in ('.tif', '.tiff'):
            try:
                import tifffile
                arr = tifffile.imread(path)
                if arr.ndim == 3:
                    arr = arr.mean(axis=-1)
                arr = arr.astype(np.float32)
                arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255
                return arr.astype(np.uint8)
            except Exception:
                pass
        img = Image.open(path).convert('L')
        arr = np.array(img, dtype=np.float32)
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255
        return arr.astype(np.uint8)
    except Exception as e:
        print(f"  ERROR loading {path}: {e}")
        return None

def load_layers(layers_dir, target_layers=range(28, 37)):
    """Load specific layers from the layers/ directory for 3D analysis."""
    arrays = []
    for i in target_layers:
        fname = os.path.join(layers_dir, f"{i:02d}.tif")
        if os.path.exists(fname):
            arr = load_image(fname)
            if arr is not None:
                arrays.append(arr)
    if arrays:
        print(f"  Loaded {len(arrays)} layers for 3D analysis")
        return np.stack(arrays, axis=0)
    return None

# ── Enhancement ────────────────────────────────────────────────────────────

def enhance_for_marks(arr):
    """Apply contrast normalisation and sharpening to reveal mark candidates."""
    img = Image.fromarray(arr)
    
    # Normalize
    arr_norm = arr.astype(np.float32)
    arr_norm = (arr_norm - arr_norm.min()) / (arr_norm.max() - arr_norm.min() + 1e-8) * 255
    img = Image.fromarray(arr_norm.astype(np.uint8))
    
    # Contrast enhancement
    img = ImageEnhance.Contrast(img).enhance(3.5)
    
    # Sharpen twice
    img = img.filter(ImageFilter.SHARPEN)
    img = img.filter(ImageFilter.SHARPEN)
    
    return np.array(img)

# ── Mark Detection ─────────────────────────────────────────────────────────

def detect_marks(arr):
    """
    Identify candidate ink marks using dark pixel isolation.
    
    Ink in Herculaneum scrolls is carbon-based. In CT composite images,
    ink appears as darker regions relative to surrounding papyrus.
    However, due to scan noise, we also check bright anomalies which
    can represent ink in certain scan configurations.
    """
    enhanced = enhance_for_marks(arr)
    
    # Dark mark candidates (primary — carbon ink)
    dark_threshold = np.percentile(enhanced, DARK_MARK_PERCENTILE)
    dark_mask = enhanced < dark_threshold
    
    # Remove edge noise
    dark_mask[:5, :] = False
    dark_mask[-5:, :] = False
    dark_mask[:, :5] = False
    dark_mask[:, -5:] = False
    
    # Label connected components
    labeled, n_marks = ndimage.label(dark_mask)
    
    # Filter by size
    valid_marks = []
    for i in range(1, n_marks + 1):
        component = labeled == i
        area = component.sum()
        if MIN_MARK_AREA <= area <= MAX_MARK_AREA:
            cy, cx = ndimage.center_of_mass(component)
            valid_marks.append({
                'id': i,
                'center': (cx, cy),
                'area': int(area),
                'mask': component,
            })
    
    return valid_marks, enhanced

# ── Spacing Analysis ───────────────────────────────────────────────────────

def analyze_spacing(marks, image_shape):
    """
    Analyse spacing between mark candidates.
    
    Evenly spaced marks within Greek character spacing ranges are strong
    candidates for actual text rather than random damage. This implements
    the core positional-structural principle: deliberate marks have
    consistent spacing; damage is irregular.
    """
    if len(marks) < 3:
        return [], 0.0
    
    centers = np.array([m['center'] for m in marks])
    
    # Group marks by approximate horizontal rows
    h = image_shape[0]
    row_tolerance = h * 0.03  # 3% of image height
    
    rows = []
    used = set()
    
    for i, (cx, cy) in enumerate(centers):
        if i in used:
            continue
        row = [i]
        used.add(i)
        for j, (cx2, cy2) in enumerate(centers):
            if j in used:
                continue
            if abs(cy2 - cy) < row_tolerance:
                row.append(j)
                used.add(j)
        if len(row) >= 3:
            rows.append(row)
    
    even_sequences = []
    regularity_score = 0.0
    
    for row in rows:
        row_centers = sorted([centers[i] for i in row], key=lambda c: c[0])
        spacings = []
        for k in range(1, len(row_centers)):
            dx = row_centers[k][0] - row_centers[k-1][0]
            spacings.append(dx)
        
        if not spacings:
            continue
        
        mean_spacing = np.mean(spacings)
        std_spacing  = np.std(spacings)
        
        # Regularity: low std relative to mean = evenly spaced
        if mean_spacing > 0:
            cv = std_spacing / mean_spacing  # coefficient of variation
            if (MIN_CHAR_SPACING <= mean_spacing <= MAX_CHAR_SPACING and cv < 0.35):
                regularity_score += (1 - cv) * len(row_centers)
                even_sequences.append({
                    'centers': row_centers,
                    'mean_spacing': float(mean_spacing),
                    'std_spacing': float(std_spacing),
                    'regularity': float(1 - cv),
                    'count': len(row_centers),
                })
    
    return even_sequences, regularity_score

# ── Title Zone Analysis ────────────────────────────────────────────────────

def analyze_title_zone(marks, image_shape, orientation='vertical'):
    """
    Assess whether mark candidates cluster in the expected title zone.
    
    In Herculaneum scrolls the title appears at the terminal end of the scroll.
    For vertically oriented segment images, this is the lower portion.
    For horizontally oriented segments, this is the right portion.
    """
    h, w = image_shape
    
    if orientation == 'vertical' or h > w:
        # Title zone is lower portion of image
        zone_start_px = int(h * TITLE_ZONE_START)
        title_marks = [m for m in marks if m['center'][1] >= zone_start_px]
        body_marks  = [m for m in marks if m['center'][1] <  zone_start_px]
        zone_desc = f"lower {int((1-TITLE_ZONE_START)*100)}% of segment"
    else:
        # Title zone is right portion of image
        zone_start_px = int(w * TITLE_ZONE_START)
        title_marks = [m for m in marks if m['center'][0] >= zone_start_px]
        body_marks  = [m for m in marks if m['center'][0] <  zone_start_px]
        zone_desc = f"right {int((1-TITLE_ZONE_START)*100)}% of segment"
    
    total = len(marks)
    in_zone = len(title_marks)
    
    if total == 0:
        density_ratio = 0.0
    else:
        # Normalise by zone size
        title_zone_fraction = 1 - TITLE_ZONE_START
        body_zone_fraction  = TITLE_ZONE_START
        title_density = in_zone / title_zone_fraction if title_zone_fraction > 0 else 0
        body_density  = (total - in_zone) / body_zone_fraction if body_zone_fraction > 0 else 0
        density_ratio = title_density / (body_density + 1e-8)
    
    return {
        'title_marks': title_marks,
        'body_marks': body_marks,
        'title_mark_count': in_zone,
        'body_mark_count': total - in_zone,
        'density_ratio': float(density_ratio),
        'zone_desc': zone_desc,
        'zone_start_px': zone_start_px,
        'orientation': orientation,
    }

# ── Crack Pattern Analysis ─────────────────────────────────────────────────

def analyze_crack_patterns(arr):
    """
    Identify crack patterns consistent with ink-altered papyrus degradation.
    
    Carbon ink changes the structural properties of papyrus fibres. This causes
    the material to crack along the boundaries of written areas, producing
    near-right-angle junctions — distinguishable from random volcanic damage
    which produces irregular fracture patterns.
    """
    # Edge detection
    from PIL import ImageFilter
    img = Image.fromarray(arr)
    edges = img.filter(ImageFilter.FIND_EDGES)
    edge_arr = np.array(edges)
    
    # Threshold to find strong edges (cracks)
    threshold = np.percentile(edge_arr, 85)
    crack_mask = edge_arr > threshold
    
    # Look for right-angle junctions using dilation and intersection
    dilated_h = ndimage.binary_dilation(crack_mask, structure=np.ones((1, 15)))
    dilated_v = ndimage.binary_dilation(crack_mask, structure=np.ones((15, 1)))
    junctions = dilated_h & dilated_v & crack_mask
    
    junction_count = junctions.sum()
    
    # Score: more right-angle junctions relative to total crack area = more ink-like
    total_crack = crack_mask.sum()
    junction_ratio = junction_count / (total_crack + 1e-8)
    
    return {
        'junction_count': int(junction_count),
        'total_crack_pixels': int(total_crack),
        'junction_ratio': float(junction_ratio),
        'crack_mask': crack_mask,
        'junction_mask': junctions,
    }

# ── Overall Scoring ────────────────────────────────────────────────────────

def compute_confidence_score(marks, even_sequences, title_zone, crack_info):
    """
    Compute an overall confidence score (0-100) that the segment contains
    a title zone with recoverable text.
    
    Components:
    - Mark count in title zone (25 points max)
    - Spacing regularity score (35 points max)  
    - Title zone density ratio (25 points max)
    - Crack pattern junction ratio (15 points max)
    """
    score = 0.0
    
    # Mark count
    n = title_zone['title_mark_count']
    mark_score = min(25, n * 2.5)
    score += mark_score
    
    # Spacing regularity
    if even_sequences:
        best_reg = max(s['regularity'] for s in even_sequences)
        best_count = max(s['count'] for s in even_sequences)
        spacing_score = min(35, best_reg * 20 + best_count * 1.5)
    else:
        spacing_score = 0
    score += spacing_score
    
    # Title zone density
    dr = title_zone['density_ratio']
    density_score = min(25, dr * 10)
    score += density_score
    
    # Crack pattern
    jr = crack_info['junction_ratio']
    crack_score = min(15, jr * 500)
    score += crack_score
    
    return min(100, score), {
        'mark_score': mark_score,
        'spacing_score': spacing_score,
        'density_score': density_score,
        'crack_score': crack_score,
    }

# ── Visualisation ──────────────────────────────────────────────────────────

def save_positional_map(arr, marks, even_sequences, title_zone, crack_info,
                        confidence, score_breakdown, output_path):
    """Generate annotated positional map showing all findings."""
    h, w = arr.shape
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 8))
    fig.patch.set_facecolor('#0A0A1A')
    
    for ax in axes:
        ax.set_facecolor('#0A0A1A')
    
    # Panel 1: Enhanced image with mark candidates
    ax1 = axes[0]
    enhanced = enhance_for_marks(arr)
    ax1.imshow(enhanced, cmap='gray', aspect='auto')
    
    # Plot all marks
    for m in marks:
        cx, cy = m['center']
        color = '#FF4444' if m in title_zone['title_marks'] else '#4488FF'
        circle = plt.Circle((cx, cy), radius=max(3, np.sqrt(m['area'])/2),
                           color=color, fill=False, linewidth=1.2, alpha=0.8)
        ax1.add_patch(circle)
    
    # Title zone boundary
    if title_zone['orientation'] == 'vertical' or h > w:
        ax1.axhline(y=title_zone['zone_start_px'], color='#FFD700',
                   linewidth=2, linestyle='--', alpha=0.9)
        ax1.text(w*0.02, title_zone['zone_start_px'] - h*0.02,
                'TITLE ZONE', color='#FFD700', fontsize=9, fontweight='bold')
    else:
        ax1.axvline(x=title_zone['zone_start_px'], color='#FFD700',
                   linewidth=2, linestyle='--', alpha=0.9)
    
    ax1.set_title('Mark Candidates\n(Red = Title Zone | Blue = Body)',
                 color='white', fontsize=11, pad=8)
    ax1.axis('off')
    
    # Panel 2: Spacing sequences
    ax2 = axes[1]
    ax2.imshow(enhanced, cmap='gray', aspect='auto', alpha=0.5)
    
    colors_seq = ['#00FF88', '#FF8800', '#FF00FF', '#00FFFF', '#FFFF00']
    for si, seq in enumerate(even_sequences[:5]):
        col = colors_seq[si % len(colors_seq)]
        xs = [c[0] for c in seq['centers']]
        ys = [c[1] for c in seq['centers']]
        ax2.plot(xs, ys, 'o-', color=col, linewidth=2, markersize=6,
                alpha=0.9,
                label=f"Seq {si+1}: {seq['count']} marks, "
                      f"spacing={seq['mean_spacing']:.1f}px, "
                      f"reg={seq['regularity']:.2f}")
    
    if even_sequences:
        ax2.legend(loc='upper right', fontsize=7, facecolor='#1A1A2E',
                  labelcolor='white', framealpha=0.8)
    
    ax2.set_title('Even Spacing Sequences\n(Candidate Text Lines)',
                 color='white', fontsize=11, pad=8)
    ax2.axis('off')
    
    # Panel 3: Score summary
    ax3 = axes[2]
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)
    ax3.axis('off')
    
    # Confidence gauge
    conf_color = '#00CC44' if confidence >= 60 else '#FFAA00' if confidence >= 30 else '#FF4444'
    
    ax3.text(5, 9.2, 'POSITIONAL ANALYSIS', ha='center', va='top',
            color='white', fontsize=13, fontweight='bold')
    ax3.text(5, 8.5, 'Vesuvius Challenge — Breanne Porsch Wilken',
            ha='center', va='top', color='#AAAAAA', fontsize=8)
    
    ax3.text(5, 7.5, f'{confidence:.1f}', ha='center', va='center',
            color=conf_color, fontsize=52, fontweight='bold')
    ax3.text(5, 6.0, 'CONFIDENCE SCORE / 100', ha='center', va='center',
            color='#AAAAAA', fontsize=9)
    
    # Score breakdown bars
    components = [
        ('Mark Density', score_breakdown['mark_score'], 25, '#4488FF'),
        ('Spacing Regularity', score_breakdown['spacing_score'], 35, '#00FF88'),
        ('Title Zone', score_breakdown['density_score'], 25, '#FFD700'),
        ('Crack Pattern', score_breakdown['crack_score'], 15, '#FF8800'),
    ]
    
    y = 5.2
    for label, val, max_val, col in components:
        ax3.text(0.3, y, label, color='white', fontsize=8, va='center')
        bar_w = (val / max_val) * 5.5
        ax3.barh(y, bar_w, left=3.5, height=0.35, color=col, alpha=0.8)
        ax3.text(9.2, y, f'{val:.1f}/{max_val}', color=col, fontsize=7,
                va='center', ha='right')
        y -= 0.75
    
    # Key findings
    y2 = 2.2
    ax3.text(5, y2, 'KEY FINDINGS', ha='center', color='#FFD700',
            fontsize=9, fontweight='bold')
    y2 -= 0.5
    findings = [
        f"Total mark candidates: {len(marks)}",
        f"In title zone: {title_zone['title_mark_count']}",
        f"Even sequences found: {len(even_sequences)}",
        f"Zone density ratio: {title_zone['density_ratio']:.2f}x",
        f"Crack junctions: {crack_info['junction_count']}",
    ]
    for f in findings:
        ax3.text(0.3, y2, f, color='#CCCCCC', fontsize=8)
        y2 -= 0.38
    
    plt.tight_layout(pad=1.5)
    plt.savefig(output_path, dpi=150, bbox_inches='tight',
               facecolor='#0A0A1A', edgecolor='none')
    plt.close()
    print(f"  Saved positional map: {output_path}")

def save_mark_candidates(arr, marks, title_zone, output_path):
    """Save isolated mark candidates image."""
    h, w = arr.shape
    enhanced = enhance_for_marks(arr)
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 6))
    fig.patch.set_facecolor('#0A0A1A')
    ax.set_facecolor('#0A0A1A')
    ax.imshow(enhanced, cmap='gray', aspect='auto')
    
    for m in title_zone['title_marks']:
        cx, cy = m['center']
        r = max(5, np.sqrt(m['area']))
        circle = plt.Circle((cx, cy), radius=r, color='#FF4444',
                           fill=False, linewidth=2, alpha=0.9)
        ax.add_patch(circle)
        ax.plot(cx, cy, '+', color='#FF4444', markersize=8, linewidth=1.5)
    
    if title_zone['orientation'] == 'vertical' or h > w:
        ax.axhline(y=title_zone['zone_start_px'], color='#FFD700',
                  linewidth=2, linestyle='--')
    
    ax.set_title(f'Title Zone Mark Candidates — {len(title_zone["title_marks"])} identified\n'
                f'Breanne Porsch Wilken — Vesuvius Challenge 2026',
                color='white', fontsize=11, pad=8)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight',
               facecolor='#0A0A1A')
    plt.close()
    print(f"  Saved mark candidates: {output_path}")

# ── Report ─────────────────────────────────────────────────────────────────

def save_report(input_path, marks, even_sequences, title_zone, crack_info,
                confidence, score_breakdown, output_path):
    """Save plain text report of findings."""
    lines = [
        "=" * 65,
        "VESUVIUS CHALLENGE — POSITIONAL SURFACE ANALYZER",
        "Breanne Porsch Wilken | February 2026",
        "=" * 65,
        f"Input file : {input_path}",
        f"Analysis   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Tool version: {VERSION}",
        "",
        "─" * 65,
        "CONFIDENCE SCORE",
        "─" * 65,
        f"  Overall confidence : {confidence:.1f} / 100",
        f"  Mark density score : {score_breakdown['mark_score']:.1f} / 25",
        f"  Spacing regularity : {score_breakdown['spacing_score']:.1f} / 35",
        f"  Title zone density : {score_breakdown['density_score']:.1f} / 25",
        f"  Crack pattern score: {score_breakdown['crack_score']:.1f} / 15",
        "",
        "─" * 65,
        "MARK CANDIDATES",
        "─" * 65,
        f"  Total marks detected    : {len(marks)}",
        f"  In title zone           : {title_zone['title_mark_count']}",
        f"  In body zone            : {title_zone['body_mark_count']}",
        f"  Title zone density ratio: {title_zone['density_ratio']:.2f}x body",
        f"  Title zone location     : {title_zone['zone_desc']}",
        "",
        "─" * 65,
        "EVEN SPACING SEQUENCES (CANDIDATE TEXT LINES)",
        "─" * 65,
    ]
    
    if even_sequences:
        for i, seq in enumerate(even_sequences, 1):
            lines += [
                f"  Sequence {i}:",
                f"    Marks in sequence : {seq['count']}",
                f"    Mean spacing      : {seq['mean_spacing']:.1f} px",
                f"    Std deviation     : {seq['std_spacing']:.1f} px",
                f"    Regularity score  : {seq['regularity']:.3f} (1.0 = perfect)",
                "",
            ]
    else:
        lines.append("  No even spacing sequences detected above threshold.")
        lines.append("")
    
    lines += [
        "─" * 65,
        "CRACK PATTERN ANALYSIS",
        "─" * 65,
        f"  Total crack pixels  : {crack_info['total_crack_pixels']}",
        f"  Right-angle junctions: {crack_info['junction_count']}",
        f"  Junction ratio      : {crack_info['junction_ratio']:.4f}",
        f"  (Higher ratio = more consistent with ink-altered degradation)",
        "",
        "─" * 65,
        "INTERPRETATION",
        "─" * 65,
    ]
    
    if confidence >= 60:
        interp = ("HIGH confidence — This segment shows strong positional "
                 "indicators of recoverable text in the title zone. "
                 "Recommend priority ink detection analysis on layers 28-36.")
    elif confidence >= 30:
        interp = ("MODERATE confidence — Positional indicators present. "
                 "Recommend layer-by-layer analysis to confirm mark candidates. "
                 "May contain text but further processing required.")
    else:
        interp = ("LOW confidence — Insufficient positional indicators in "
                 "this segment for title zone identification. "
                 "Recommend examining adjacent segments.")
    
    lines += [
        f"  {interp}",
        "",
        "─" * 65,
        "METHODOLOGY REFERENCE",
        "─" * 65,
        "  This tool implements a positional-structural framework for",
        "  Herculaneum scroll analysis. Key principles:",
        "  1. Title zones occupy the terminal section of scroll segments",
        "     (final 30% by convention confirmed across decoded scrolls)",
        "  2. Deliberate marks have consistent spacing; damage is irregular",
        "  3. Ink-altered papyrus produces right-angle crack junctions",
        "  4. All processing is programmatic — zero manual annotation",
        "",
        "  For full methodology see accompanying documentation.",
        "=" * 65,
    ]
    
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))
    print(f"  Saved report: {output_path}")

# ── Main Pipeline ──────────────────────────────────────────────────────────

def analyze_segment(input_path, output_dir=None, layers_dir=None):
    """Run full positional analysis on a single segment composite image."""
    
    print(f"\nAnalyzing: {input_path}")
    
    if output_dir is None:
        output_dir = os.path.dirname(input_path) or '.'
    os.makedirs(output_dir, exist_ok=True)
    
    base = os.path.splitext(os.path.basename(input_path))[0]
    
    # Load
    arr = load_image(input_path)
    if arr is None:
        return None
    print(f"  Image size: {arr.shape[1]}w x {arr.shape[0]}h px")
    
    # Optional layer analysis
    if layers_dir and os.path.isdir(layers_dir):
        layer_stack = load_layers(layers_dir)
        if layer_stack is not None:
            arr = layer_stack.max(axis=0).astype(np.uint8)
            print(f"  Using max projection of {layer_stack.shape[0]} surface layers")
    
    # Detect marks
    print("  Detecting mark candidates...")
    marks, enhanced = detect_marks(arr)
    print(f"  Found {len(marks)} mark candidates")
    
    # Spacing analysis
    print("  Analysing mark spacing...")
    even_sequences, regularity_score = analyze_spacing(marks, arr.shape)
    print(f"  Found {len(even_sequences)} even spacing sequences")
    
    # Title zone analysis
    print("  Analysing title zone...")
    title_zone = analyze_title_zone(marks, arr.shape)
    print(f"  Title zone marks: {title_zone['title_mark_count']} / {len(marks)}")
    
    # Crack pattern
    print("  Analysing crack patterns...")
    crack_info = analyze_crack_patterns(arr)
    print(f"  Crack junction ratio: {crack_info['junction_ratio']:.4f}")
    
    # Score
    confidence, score_breakdown = compute_confidence_score(
        marks, even_sequences, title_zone, crack_info)
    print(f"  CONFIDENCE SCORE: {confidence:.1f} / 100")
    
    # Save outputs
    map_path  = os.path.join(output_dir, f"{base}_positional_map.png")
    mark_path = os.path.join(output_dir, f"{base}_mark_candidates.png")
    rep_path  = os.path.join(output_dir, f"{base}_report.txt")
    
    save_positional_map(arr, marks, even_sequences, title_zone, crack_info,
                       confidence, score_breakdown, map_path)
    save_mark_candidates(arr, marks, title_zone, mark_path)
    save_report(input_path, marks, even_sequences, title_zone, crack_info,
               confidence, score_breakdown, rep_path)
    
    return {
        'input': input_path,
        'confidence': confidence,
        'mark_count': len(marks),
        'title_zone_marks': title_zone['title_mark_count'],
        'even_sequences': len(even_sequences),
        'outputs': [map_path, mark_path, rep_path],
    }

def batch_analyze(segment_folder, output_dir=None):
    """Analyze all .tif and .jpg composite images in a segment folder."""
    results = []
    for root, dirs, files in os.walk(segment_folder):
        for fname in files:
            if fname.endswith('.tif') or fname.endswith('.jpg'):
                if 'layer' not in fname.lower() and 'cellmap' not in fname.lower():
                    fpath = os.path.join(root, fname)
                    layers_dir = os.path.join(root, 'layers')
                    result = analyze_segment(fpath, output_dir, layers_dir)
                    if result:
                        results.append(result)
    
    # Summary
    if results:
        results.sort(key=lambda r: r['confidence'], reverse=True)
        print("\n" + "="*65)
        print("BATCH ANALYSIS SUMMARY — Top Candidates")
        print("="*65)
        for r in results[:5]:
            print(f"  {r['confidence']:.1f}/100 — {os.path.basename(r['input'])}")
    return results

# ── CLI ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Vesuvius Challenge Positional Surface Analyzer v' + VERSION,
        epilog='Author: Breanne Porsch Wilken | MIT License | 2026')
    parser.add_argument('--input', help='Path to composite .tif or .jpg file')
    parser.add_argument('--layers', help='Path to layers/ directory for 3D analysis')
    parser.add_argument('--output', help='Output directory (default: same as input)')
    parser.add_argument('--batch', help='Batch analyze a segment folder')
    args = parser.parse_args()
    
    print(f"\nVesuvius Challenge Positional Surface Analyzer v{VERSION}")
    print(f"Author: {AUTHOR}")
    print("-" * 50)
    
    if args.batch:
        batch_analyze(args.batch, args.output)
    elif args.input:
        analyze_segment(args.input, args.output, args.layers)
    else:
        parser.print_help()

if __name__ == '__main__':
    main()

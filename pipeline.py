import cv2
import numpy as np
import json
import os
from datetime import datetime
import pyvista as pv
import trimesh

# ============================================================
# STEP 1: CT SIGNAL EXTRACTION (from ct_step3_lung_mask.py)
# ============================================================

def extract_signals(image_path: str) -> dict:
    """
    Load a CT image, segment the lungs, and extract disease signals.
    Returns a dict with severity, texture, high_density_ratio.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    mask = np.zeros_like(gray)
    h, w = gray.shape
    image_area = h * w

    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        bw = stats[label, cv2.CC_STAT_WIDTH]
        bh = stats[label, cv2.CC_STAT_HEIGHT]
        cx, cy = centroids[label]

        if area < 300:
            continue
        if area > 0.25 * image_area:
            continue
        if x <= 5 or y <= 5 or (x + bw) >= w - 5 or (y + bh) >= h - 5:
            continue
        if cy < 0.15 * h or cy > 0.85 * h:
            continue
        if cx < 0.10 * w or cx > 0.90 * w:
            continue
        mask[labels == label] = 255

    kernel_close = np.ones((7, 7), np.uint8)
    kernel_open = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

    num_labels2, labels2, stats2, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels2 > 1:
        component_areas = sorted(
            [(lbl, stats2[lbl, cv2.CC_STAT_AREA]) for lbl in range(1, num_labels2)],
            key=lambda x: x[1], reverse=True
        )
        final_mask = np.zeros_like(mask)
        for lbl, _ in component_areas[:2]:
            final_mask[labels2 == lbl] = 255
        mask = final_mask

    lung_only = cv2.bitwise_and(gray, gray, mask=mask)
    disease_map = lung_only / 255.0
    lung_pixels = disease_map[mask > 0]

    if len(lung_pixels) == 0:
        raise ValueError(f"Segmentation failed for {image_path}: no lung pixels found.")

    severity          = float(np.mean(lung_pixels))
    texture           = float(np.std(lung_pixels))
    high_density_ratio = float(np.sum(lung_pixels > 0.6) / len(lung_pixels))

    return {
        "severity": severity,
        "texture": texture,
        "high_density_ratio": high_density_ratio
    }


# ============================================================
# STEP 2: MAP SIGNALS → PROGRESSION PARAMETER t
# ============================================================

# Calibrated from your 8 cases: severity ranges ~0.16 (healthy) to ~0.46 (advanced)
SEVERITY_MIN = 0.15
SEVERITY_MAX = 0.50

def signals_to_t(signals: dict) -> float:
    """
    Convert CT-derived signals into a single progression parameter t in [0, 1].
    
    Weights:
      - Severity (mean intensity):   60% weight — primary disease indicator
      - Texture (std dev):           20% weight — structural irregularity
      - High-Density Ratio (HDR):    20% weight — lesion density
    
    Each signal is normalised based on observed ranges from your 8 cases.
    """
    # Normalise severity: 0.15 (healthy) → 0 ... 0.50 (advanced) → 1
    t_severity = np.clip((signals["severity"] - SEVERITY_MIN) / (SEVERITY_MAX - SEVERITY_MIN), 0, 1)

    # Normalise texture: higher std = more irregular = more diseased
    # Range observed: 0.07 – 0.17 across your 8 cases
    t_texture = np.clip((signals["texture"] - 0.07) / (0.17 - 0.07), 0, 1)

    # Normalise HDR: 0.009 – 0.077 across your 8 cases
    t_hdr = np.clip((signals["high_density_ratio"] - 0.009) / (0.077 - 0.009), 0, 1)

    # Weighted combination
    t = 0.60 * t_severity + 0.20 * t_texture + 0.20 * t_hdr

    return float(np.clip(t, 0, 1))


def classify_stage(t: float) -> str:
    if t < 0.20:
        return "Healthy"
    elif t < 0.45:
        return "Early Disease"
    elif t < 0.75:
        return "Moderate Disease"
    return "Advanced Disease"


# ============================================================
# STEP 3: AUDIT LOG
# ============================================================

def write_audit_log(case_id: str, image_path: str, signals: dict, t: float, stage: str, log_path: str = "audit_log.json"):
    """
    Append one entry to the audit log for this case.
    This is the 'trust-first' trail linking every visual change back to its clinical source.
    """
    entry = {
        "timestamp": datetime.now().isoformat(),
        "case_id": case_id,
        "image_path": image_path,
        "ct_signals": {
            "severity": round(signals["severity"], 4),
            "texture": round(signals["texture"], 4),
            "high_density_ratio": round(signals["high_density_ratio"], 4)
        },
        "progression_t": round(t, 4),
        "stage_assigned": stage,
        "mapping_rationale": {
            "severity_weight": "60% — primary disease intensity indicator",
            "texture_weight": "20% — structural irregularity of lung tissue",
            "hdr_weight": "20% — proportion of high-density lesion regions",
            "normalisation": f"Severity normalised over [{SEVERITY_MIN}, {SEVERITY_MAX}] from observed case range"
        },
        "visual_effects_applied": {
            "colour_shift": f"Healthy pink → {'deep fibrotic red' if t > 0.75 else 'moderate red' if t > 0.45 else 'early red'}",
            "lesion_spread": f"Radius multiplier: {round(0.75 + 2.05 * t, 3)}x base radius",
            "deformation_strength": f"{round(t * 100, 1)}% of max deformation applied",
            "effects_active": [
                "volume loss" if t > 0.1 else None,
                "surface indentation" if t > 0.15 else None,
                "surface roughness" if t > 0.2 else None,
                "basal collapse" if t > 0.3 else None,
            ]
        }
    }
    # Remove None values from effects list
    entry["visual_effects_applied"]["effects_active"] = [
        e for e in entry["visual_effects_applied"]["effects_active"] if e is not None
    ]

    # Load existing log or start fresh
    if os.path.exists(log_path):
        with open(log_path, "r") as f:
            log = json.load(f)
    else:
        log = []

    log.append(entry)

    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)

    print(f"[Audit Log] Entry written for {case_id} → {log_path}")


# ============================================================
# STEP 4: 3D VISUALISER (from prototype.py — unchanged logic)
# ============================================================

def load_lung_model(model_path: str):
    scene = trimesh.load(model_path)
    mesh_trimesh = trimesh.util.concatenate(tuple(scene.geometry.values()))
    vertices_raw = mesh_trimesh.vertices.copy()
    faces = mesh_trimesh.faces
    faces_pv = np.hstack([[3, f[0], f[1], f[2]] for f in faces])
    mesh = pv.PolyData(vertices_raw, faces_pv)
    mesh = mesh.smooth(n_iter=30, relaxation_factor=0.015,
                       feature_smoothing=False, boundary_smoothing=True)
    mesh.compute_normals(inplace=True)
    return mesh


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)

def lerp(a, b, x):
    return a * (1 - x) + b * x

def progression_params(t):
    t = np.clip(t, 0, 1)
    s = smoothstep(t)
    return lerp(0.75, 2.8, s), lerp(0.10, 1.90, s), lerp(0.00, 1.00, s)


def compute_disease(t, vertices0, lesion_centers, base_radius, weight, random_field, cluster_field, coords):
    disease = np.zeros(len(vertices0))
    radius_mult, intensity_mult, _ = progression_params(t)
    radius = base_radius * radius_mult

    for lc in lesion_centers:
        dist = np.linalg.norm(vertices0 - lc, axis=1)
        influence = np.exp(-(dist ** 2) / (2 * radius ** 2))
        disease = np.maximum(disease, influence)

    blob = (np.sin(coords[:, 0] * 1.2) + np.cos(coords[:, 1] * 1.4) + np.sin(coords[:, 2] * 1.1))
    blob = (blob - blob.min()) / (blob.max() - blob.min() + 1e-8)
    disease *= (0.78 + 0.30 * random_field)
    disease *= (0.60 + 0.60 * blob)
    disease *= (0.75 + 0.35 * cluster_field)
    disease *= weight
    disease *= intensity_mult
    disease = np.where(disease > 0.025, disease, disease * 0.10)
    return np.clip(disease, 0, 1)


def deform(t, disease, vertices0, normals0, center, coords):
    verts = vertices0.copy()
    _, _, deform_mult = progression_params(t)
    local = np.clip((disease - 0.035) / 0.965, 0, 1) ** 1.45

    center_pull = (center - vertices0) * (local * 0.055 * deform_mult)[:, None]
    indentation = normals0 * (local * 0.018 * deform_mult)[:, None]
    rough_pattern = (np.sin(coords[:, 0] * 5.5 + coords[:, 1] * 1.5)
                     + np.cos(coords[:, 1] * 4.8 - coords[:, 2] * 1.9)
                     + np.sin(coords[:, 2] * 4.0)) / 3.0
    roughness = normals0 * (rough_pattern * local * 0.014 * deform_mult)[:, None]
    downward = np.zeros_like(vertices0)
    downward[:, 2] = -local * 0.025 * deform_mult
    return verts + center_pull - indentation + roughness + downward


def make_tissue_colors(disease, t, coords):
    healthy  = np.array([235, 170, 175], dtype=float) / 255.0
    early    = np.array([215, 120, 120], dtype=float) / 255.0
    moderate = np.array([160,  75,  75], dtype=float) / 255.0
    advanced = np.array([ 85,  32,  32], dtype=float) / 255.0

    d = np.clip((disease - 0.02) / 0.98, 0, 1) ** 0.85
    s = smoothstep(t)
    base_color   = lerp(healthy, early, smoothstep(t * 1.4))
    lesion_mid   = lerp(early, moderate, smoothstep(t))
    lesion_deep  = lerp(moderate, advanced, smoothstep((t - 0.45) / 0.55))
    lesion_color = lerp(lesion_mid, lesion_deep, smoothstep((t - 0.35) / 0.65))
    blend = np.clip(d * lerp(0.10, 1.00, s), 0, 1)
    colors = base_color[None, :] * (1 - blend[:, None]) + lesion_color[None, :] * blend[:, None]

    tonal = (np.sin(coords[:, 0] * 2.0) + np.cos(coords[:, 1] * 1.5) + np.sin(coords[:, 2] * 1.1))
    tonal = 0.86 + 0.22 * (tonal - tonal.min()) / (tonal.max() - tonal.min() + 1e-8)
    colors *= tonal[:, None]
    colors += np.clip(disease * 0.25, 0, 1)[:, None] * np.array([0.08, 0.04, 0.04])
    return np.clip(colors * 255, 0, 255).astype(np.uint8)


def get_stage_label(t): 
    return ["Stage: Healthy", "Stage: Early Disease", "Stage: Moderate Disease", "Stage: Advanced Disease"][
        0 if t < 0.20 else 1 if t < 0.45 else 2 if t < 0.75 else 3]

def get_explanation(t):
    return [
        "No major abnormalities. Smooth tissue appearance.",
        "Early disease: small localized density changes begin to appear.",
        "Moderate disease: abnormal regions spread with visible tissue deformation.",
        "Advanced disease: widespread density change, volume loss, and roughened morphology."
    ][0 if t < 0.20 else 1 if t < 0.45 else 2 if t < 0.75 else 3]


def run_visualiser(initial_t: float, case_id: str, signals: dict, model_path: str = "lung_model.glb"):
    """
    Launch the interactive 3D viewer, pre-loaded at the progression level
    derived from this case's CT signals.
    """
    mesh = load_lung_model(model_path)
    vertices0 = mesh.points.copy()
    normals0 = mesh.point_normals.copy()
    normals0 = normals0 / (np.linalg.norm(normals0, axis=1, keepdims=True) + 1e-8)

    center = vertices0.mean(axis=0)
    coords = vertices0 - center
    r = np.linalg.norm(coords, axis=1)
    r_norm = (r - r.min()) / (r.max() - r.min() + 1e-8)
    subpleural = np.clip((r_norm - 0.35) / 0.65, 0, 1)
    z_norm = (coords[:, 2] - coords[:, 2].min()) / (coords[:, 2].max() - coords[:, 2].min() + 1e-8)
    basal = 1.0 - z_norm
    weight = 0.20 + 0.80 * (subpleural * basal)

    np.random.seed(42)
    candidate_idx = np.where(weight > np.percentile(weight, 55))[0]
    lesion_idx = np.random.choice(candidate_idx, min(10, len(candidate_idx)), replace=False)
    lesion_centers = vertices0[lesion_idx]
    base_radius = np.percentile(r, 9)
    random_field = np.clip(np.random.normal(0.5, 0.14, len(vertices0)), 0, 1)
    cluster_field_raw = (np.sin(coords[:, 0] * 1.4 + coords[:, 1] * 0.6)
                         + np.cos(coords[:, 1] * 1.2 - coords[:, 2] * 0.5))
    cluster_field = (cluster_field_raw - cluster_field_raw.min()) / (cluster_field_raw.max() - cluster_field_raw.min() + 1e-8)

    args = (vertices0, lesion_centers, base_radius, weight, random_field, cluster_field, coords)

    # Pre-load at CT-derived t
    disease = compute_disease(initial_t, *args)
    mesh.points = deform(initial_t, disease, vertices0, normals0, center, coords)
    mesh["disease"] = disease
    mesh["tissue_rgb"] = make_tissue_colors(disease, initial_t, coords)

    plotter = pv.Plotter(window_size=[1250, 850])
    plotter.remove_all_lights()
    plotter.add_light(pv.Light(position=(3, -4, 3),  focal_point=center, color="white", intensity=1.0))
    plotter.add_light(pv.Light(position=(-3, -2, 2), focal_point=center, color="white", intensity=0.4))
    plotter.add_light(pv.Light(position=(0, 3, 2),   focal_point=center, color="white", intensity=0.6))
    plotter.set_background("white")
    plotter.add_mesh(mesh, scalars="tissue_rgb", rgb=True, smooth_shading=True,
                     specular=0.4, specular_power=25, ambient=0.15, diffuse=0.85)
    plotter.add_axes()
    plotter.enable_eye_dome_lighting()
    plotter.enable_parallel_projection()
    plotter.reset_camera()
    plotter.camera_position = [(0.0, -1.6, 0.7), tuple(center), (0, 0, 1)]
    plotter.camera.zoom(1.55)

    # Header shows the CT case and its derived stage
    plotter.add_text(
        f"Case: {case_id}  |  Severity: {signals['severity']:.4f}  "
        f"Texture: {signals['texture']:.4f}  HDR: {signals['high_density_ratio']:.4f}",
        position="upper_right", font_size=10, color="black", name="ct_info"
    )
    plotter.add_text(get_stage_label(initial_t),   position="upper_left", font_size=16, color="black", name="stage_label")
    plotter.add_text(get_explanation(initial_t),   position="lower_left", font_size=11, color="black", name="explanation_label")

    def update(val):
        t = float(val)
        d = compute_disease(t, *args)
        mesh.points = deform(t, d, vertices0, normals0, center, coords)
        mesh["disease"] = d
        mesh["tissue_rgb"] = make_tissue_colors(d, t, coords)
        plotter.add_text(get_stage_label(t),   position="upper_left", font_size=16, color="black", name="stage_label")
        plotter.add_text(get_explanation(t),   position="lower_left", font_size=11, color="black", name="explanation_label")
        plotter.render()

    plotter.add_slider_widget(update, [0.0, 1.0], value=initial_t,
                              title="Disease Progression",
                              pointa=(0.35, 0.90), pointb=(0.85, 0.90))
    plotter.show()


# ============================================================
# MAIN — run a single case end-to-end
# ============================================================

if __name__ == "__main__":
    import sys

    # Usage: python pipeline.py case_01_image.jpg
    # Default to case_01 if no argument given
    image_path = sys.argv[1] if len(sys.argv) > 1 else "case_01_image.jpg"
    case_id = os.path.splitext(os.path.basename(image_path))[0]

    print(f"\n{'='*50}")
    print(f"  Running pipeline for: {case_id}")
    print(f"{'='*50}")

    # 1. Extract signals from CT image
    print("\n[1] Extracting CT signals...")
    signals = extract_signals(image_path)
    print(f"    Severity : {signals['severity']:.4f}")
    print(f"    Texture  : {signals['texture']:.4f}")
    print(f"    HDR      : {signals['high_density_ratio']:.4f}")

    # 2. Map signals to progression parameter
    print("\n[2] Mapping signals to progression t...")
    t = signals_to_t(signals)
    stage = classify_stage(t)
    print(f"    t = {t:.4f}  →  {stage}")

    # 3. Write audit log
    print("\n[3] Writing audit log entry...")
    write_audit_log(case_id, image_path, signals, t, stage)

    # 4. Launch 3D visualiser pre-loaded at this case's t
    print("\n[4] Launching 3D visualiser (pre-loaded at CT-derived progression)...")
    print("    (You can still move the slider manually to explore other stages)\n")
    run_visualiser(t, case_id, signals, model_path="lung_model.glb")
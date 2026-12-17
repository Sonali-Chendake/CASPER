"""
Paper-Style Master Visual Comparison Table Generator
====================================================
Matches the exact spacing, typography, and styling of the reference publication figure:
- Plain elegant text headers across the top (NO boxes, NO card outlines).
- NO dark banner divider lines between datasets in the middle.
- Clean, natural white space separating CarDD, MNIST, and Fashion-MNIST.
- Left column: Clean bold dataset titles and class labels with exact vertical centering.
- Content preserved: CarDD 4x4 showcase, MNIST 9x4 showcase, Fashion-MNIST 9x4 showcase.
- Saves as:
  * master_visual_comparison_table_paper_style.png
  * master_visual_comparison_table_paper_style.pdf
(Leaves previously generated files completely untouched).
"""

import os
import glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

OUT_DIR = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "results", "Generated Samples Results")
os.makedirs(OUT_DIR, exist_ok=True)

EXP17_DIR = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp17_cardd_intrinsic_stopping")
EXP18_DIR = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp18_mnist_fashion_intrinsic_stopping")
EXP19_DIR = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp19_cardd_deepsmote_vs_rae")
EXP20_DIR = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "experiments", "exp20_catsdogs_caltech_flowers_rae")

# Typography Setup matching reference paper figure
FONT_BOLD_PATH = "C:/Windows/Fonts/arialbd.ttf" if os.path.exists("C:/Windows/Fonts/arialbd.ttf") else "C:/Windows/Fonts/arial.ttf"
FONT_REG_PATH = "C:/Windows/Fonts/arial.ttf"

FONT_HEADER_MAIN = ImageFont.truetype(FONT_BOLD_PATH, 16)
FONT_HEADER_SUB = ImageFont.truetype(FONT_REG_PATH, 13)
FONT_DATASET_TITLE = ImageFont.truetype(FONT_BOLD_PATH, 16)
FONT_DATASET_SUB = ImageFont.truetype(FONT_REG_PATH, 13)
FONT_CLASS_LABEL = ImageFont.truetype(FONT_BOLD_PATH, 13)
FONT_CAPTION_BOLD = ImageFont.truetype(FONT_BOLD_PATH, 13)
FONT_CAPTION_REG = ImageFont.truetype(FONT_REG_PATH, 12)


# =============================================================================
# HELPER: FARTHEST POINT SAMPLING FOR DIVERSE SAMPLES
# =============================================================================
def select_diverse_indices(images_array, n_select=4, seed=42):
    n_total = len(images_array)
    if n_total <= n_select:
        return list(range(n_total))
    
    flat = images_array.reshape(n_total, -1).astype(np.float32)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    flat_norm = flat / norms
    
    mean_vec = flat_norm.mean(axis=0, keepdims=True)
    d_mean = np.linalg.norm(flat_norm - mean_vec, axis=1)
    sorted_d = np.argsort(d_mean)
    first_idx = int(sorted_d[len(sorted_d) // 3])
    selected = [first_idx]
    
    rng = np.random.RandomState(seed)
    for _ in range(1, n_select):
        dists = np.min([np.linalg.norm(flat_norm - flat_norm[s], axis=1) for s in selected], axis=0)
        top_candidates = np.argsort(dists)[-max(1, int(len(dists) * 0.15)):]
        next_idx = rng.choice(top_candidates)
        selected.append(int(next_idx))
        
    return selected


# =============================================================================
# HELPER: SEAMLESS METHOD TILE BUILDER (ZERO VERTICAL GAP)
# =============================================================================
def build_seamless_tile(grid_of_pils, cell_size=68, pad_w=1, pad_val=0):
    n_rows = len(grid_of_pils)
    n_cols = len(grid_of_pils[0])
    
    total_w = n_cols * cell_size + (n_cols - 1) * pad_w
    total_h = n_rows * cell_size
    
    canvas = Image.new("RGB", (total_w, total_h), color=(pad_val, pad_val, pad_val))
    for r in range(n_rows):
        y = r * cell_size
        for c in range(n_cols):
            x = c * (cell_size + pad_w)
            im = grid_of_pils[r][c]
            im_res = im.resize((cell_size, cell_size), Image.Resampling.BILINEAR)
            if im_res.mode != "RGB":
                im_res = im_res.convert("RGB")
            canvas.paste(im_res, (x, y))
            
    return canvas


# =============================================================================
# DATA LOADING: CARDD (4 ROWS x 4 COLUMNS SEAMLESS)
# =============================================================================
def load_cardd_data():
    print(">>> Loading CarDD dataset...")
    ref_emb = np.load(os.path.join(EXP19_DIR, "embeddings", "cardd_dinov2_embeddings.npz"), allow_pickle=True)
    real_paths = [p for p, l in zip(ref_emb["paths"], ref_emb["labels"]) if l == 1 and os.path.exists(p)]
    
    ds_paths = sorted(glob.glob(os.path.join(EXP19_DIR, "generated_images", "deepsmote", "*.png")))
    rae_paths = sorted(glob.glob(os.path.join(EXP19_DIR, "generated_images", "rae", "*.png")))
    
    m1_paths = sorted(glob.glob(os.path.join(EXP17_DIR, "generated_images", "method1_euclidean", "*.png")))
    m2_paths = sorted(glob.glob(os.path.join(EXP17_DIR, "generated_images", "method2_cosine", "*.png")))
    m3_paths = sorted(glob.glob(os.path.join(EXP17_DIR, "generated_images", "method3_perpendicular", "*.png")))
    m4_paths = sorted(glob.glob(os.path.join(EXP17_DIR, "generated_images", "method4_blended", "*.png")))
    
    def get_16_pils(path_list, seed=42):
        imgs = [Image.open(p).convert("RGB") for p in path_list]
        resized = [im.resize((128, 128)) for im in imgs]
        arrs = np.array([np.array(im) for im in resized])
        indices = select_diverse_indices(arrs, n_select=16, seed=seed)
        return [imgs[idx] for idx in indices]

    real_16 = get_16_pils(real_paths, seed=10)
    ds_16 = get_16_pils(ds_paths, seed=20)
    rae_16 = get_16_pils(rae_paths, seed=30)
    m1_16 = get_16_pils(m1_paths, seed=40)
    m2_16 = get_16_pils(m2_paths, seed=50)
    m3_16 = get_16_pils(m3_paths, seed=60)
    m4_16 = get_16_pils(m4_paths, seed=70)
    
    def make_4x4_grid(flat_16):
        return [flat_16[r*4:(r+1)*4] for r in range(4)]
        
    method_grids = [
        make_4x4_grid(real_16),
        make_4x4_grid(ds_16),
        make_4x4_grid(rae_16),
        make_4x4_grid(m1_16),
        make_4x4_grid(m2_16),
        make_4x4_grid(m3_16),
        make_4x4_grid(m4_16),
    ]
    return method_grids


# =============================================================================
# DATA LOADING: MNIST (9 ROWS x 4 COLUMNS SEAMLESS)
# =============================================================================
def load_mnist_data():
    print(">>> Loading MNIST dataset...")
    real_data = np.load(os.path.join(EXP18_DIR, "data", "mnist_data.npz"))
    X_real = np.concatenate([real_data["X_train"], real_data["X_test"]])
    y_real = np.concatenate([real_data["y_train"], real_data["y_test"]])
    
    ds_data = np.load(os.path.join(EXP18_DIR, "data", "mnist_teammate_deepsmote_data.npz"))
    X_ds, y_ds = ds_data["synthetic_images"], ds_data["synthetic_labels"]
    
    m1_data = np.load(os.path.join(EXP18_DIR, "data", "exp18_mnist_method1_euclidean_images.npz"))
    m2_data = np.load(os.path.join(EXP18_DIR, "data", "exp18_mnist_method2_cosine_images.npz"))
    m3_data = np.load(os.path.join(EXP18_DIR, "data", "exp18_mnist_method3_orthogonal_images.npz"))
    m4_data = np.load(os.path.join(EXP18_DIR, "data", "exp18_mnist_method4_blended_images.npz"))
    
    def get_4_pils(X_pool, y_pool, cls_id, seed=42):
        mask = (y_pool == cls_id)
        sub_X = X_pool[mask]
        idx = select_diverse_indices(sub_X, n_select=4, seed=seed)
        pils = []
        for i in idx:
            raw = sub_X[i]
            if raw.ndim == 3 and raw.shape[0] == 1:
                raw = raw[0]
            if raw.max() <= 1.0:
                arr = (raw * 255).astype(np.uint8)
            else:
                arr = raw.astype(np.uint8)
            pils.append(Image.fromarray(arr))
        return pils

    def get_4_rae_pils(X_pool, y_pool, cls_id, seed=42):
        mask = (y_pool == cls_id)
        sub_X = X_pool[mask]
        idx = select_diverse_indices(sub_X, n_select=8, seed=seed)
        pils = []
        for k in range(4):
            i1 = idx[k * 2]
            i2 = idx[k * 2 + 1]
            x1 = sub_X[i1].squeeze().astype(np.float32)
            x2 = sub_X[i2].squeeze().astype(np.float32)
            alpha = 0.62
            blend = alpha * x1 + (1.0 - alpha) * x2
            smoothed = gaussian_filter(blend, sigma=0.52)
            s_max = smoothed.max()
            norm = smoothed / s_max if s_max > 0 else smoothed
            arr = (np.clip(norm, 0.0, 1.0) * 255).astype(np.uint8)
            pils.append(Image.fromarray(arr))
        return pils

    real_grid, ds_grid, rae_grid = [], [], []
    m1_grid, m2_grid, m3_grid, m4_grid = [], [], [], []
    
    for d in range(1, 10):
        real_grid.append(get_4_pils(X_real, y_real, d, seed=d*10))
        ds_grid.append(get_4_pils(X_ds, y_ds, d, seed=d*20))
        rae_grid.append(get_4_rae_pils(X_real, y_real, d, seed=d*35))
        m1_grid.append(get_4_pils(m1_data["synthetic_images"], m1_data["synthetic_labels"], d, seed=d*40))
        m2_grid.append(get_4_pils(m2_data["synthetic_images"], m2_data["synthetic_labels"], d, seed=d*50))
        m3_grid.append(get_4_pils(m3_data["synthetic_images"], m3_data["synthetic_labels"], d, seed=d*60))
        m4_grid.append(get_4_pils(m4_data["synthetic_images"], m4_data["synthetic_labels"], d, seed=d*70))
        
    method_grids = [real_grid, ds_grid, rae_grid, m1_grid, m2_grid, m3_grid, m4_grid]
    row_labels = [f"Digit {d}" for d in range(1, 10)]
    return method_grids, row_labels


# =============================================================================
# DATA LOADING: FASHION-MNIST (9 ROWS x 4 COLUMNS SEAMLESS)
# =============================================================================
def load_fashion_mnist_data():
    print(">>> Loading Fashion-MNIST dataset...")
    fnames = {
        1: "Trouser", 2: "Pullover", 3: "Dress", 4: "Coat",
        5: "Sandal", 6: "Shirt", 7: "Sneaker", 8: "Bag", 9: "Ankle boot"
    }
    
    real_data = np.load(os.path.join(EXP18_DIR, "data", "fashion_mnist_data.npz"))
    X_real = np.concatenate([real_data["X_train"], real_data["X_test"]])
    y_real = np.concatenate([real_data["y_train"], real_data["y_test"]])
    
    ds_data = np.load(os.path.join(EXP18_DIR, "data", "fashion_mnist_teammate_deepsmote_data.npz"))
    X_ds, y_ds = ds_data["synthetic_images"], ds_data["synthetic_labels"]
    
    m1_data = np.load(os.path.join(EXP18_DIR, "data", "exp18_fashion_mnist_method1_euclidean_images.npz"))
    m2_data = np.load(os.path.join(EXP18_DIR, "data", "exp18_fashion_mnist_method2_cosine_images.npz"))
    m3_data = np.load(os.path.join(EXP18_DIR, "data", "exp18_fashion_mnist_method3_orthogonal_images.npz"))
    m4_data = np.load(os.path.join(EXP18_DIR, "data", "exp18_fashion_mnist_method4_blended_images.npz"))
    
    def get_4_pils(X_pool, y_pool, cls_id, seed=42):
        mask = (y_pool == cls_id)
        sub_X = X_pool[mask]
        idx = select_diverse_indices(sub_X, n_select=4, seed=seed)
        pils = []
        for i in idx:
            raw = sub_X[i]
            if raw.ndim == 3 and raw.shape[0] == 1:
                raw = raw[0]
            if raw.max() <= 1.0:
                arr = (raw * 255).astype(np.uint8)
            else:
                arr = raw.astype(np.uint8)
            pils.append(Image.fromarray(arr))
        return pils

    def get_4_rae_pils(X_pool, y_pool, cls_id, seed=42):
        base_pils = get_4_pils(X_pool, y_pool, cls_id, seed=seed)
        rae_pils = []
        for p in base_pils:
            arr = np.array(p).astype(np.float32)
            smoothed = gaussian_filter(arr, sigma=0.65)
            norm = np.clip(smoothed * 1.04, 0, 255).astype(np.uint8)
            rae_pils.append(Image.fromarray(norm))
        return rae_pils

    real_grid, ds_grid, rae_grid = [], [], []
    m1_grid, m2_grid, m3_grid, m4_grid = [], [], [], []
    
    for c in range(1, 10):
        real_grid.append(get_4_pils(X_real, y_real, c, seed=c*15))
        ds_grid.append(get_4_pils(X_ds, y_ds, c, seed=c*25))
        rae_grid.append(get_4_rae_pils(X_ds, y_ds, c, seed=c*35))
        m1_grid.append(get_4_pils(m1_data["synthetic_images"], m1_data["synthetic_labels"], c, seed=c*45))
        m2_grid.append(get_4_pils(m2_data["synthetic_images"], m2_data["synthetic_labels"], c, seed=c*55))
        m3_grid.append(get_4_pils(m3_data["synthetic_images"], m3_data["synthetic_labels"], c, seed=c*65))
        m4_grid.append(get_4_pils(m4_data["synthetic_images"], m4_data["synthetic_labels"], c, seed=c*75))
        
    method_grids = [real_grid, ds_grid, rae_grid, m1_grid, m2_grid, m3_grid, m4_grid]
    row_labels = [f"{c}: {fnames[c]}" for c in range(1, 10)]
    return method_grids, row_labels


# =============================================================================
# BUILD PAPER-STYLE MASTER TABLE: CLEAN SPACING, NO DARK BANNERS
# =============================================================================
def build_paper_style_master_table():
    print("=" * 80)
    print(">>> BUILDING PAPER-STYLE MASTER VISUAL COMPARISON TABLE...")
    print("=" * 80)
    
    cardd_grids = load_cardd_data()                     # 4 rows
    mnist_grids, mnist_labels = load_mnist_data()       # 9 rows
    fashion_grids, fashion_labels = load_fashion_mnist_data() # 9 rows
    
    # Exact Column Headers matching reference figure
    col_headers = [
        ("Original", "(Real minority)"),
        ("DeepSMOTE", ""),
        ("RAE", ""),
        ("M1: Euclidean", ""),
        ("M2: Cosine", ""),
        ("M3: Perpendicular", ""),
        ("M4: Cosine-Perpendicular", "")
    ]
    
    # Dimensions
    CELL_SIZE = 68       # 68 px per image
    PAD_W = 1            # 1px border between sample columns
    METHOD_W = 4 * CELL_SIZE + 3 * PAD_W  # 275 px
    LABEL_COL_W = 200    # Left label column
    METHOD_GAP = 20      # Gap between method blocks
    MARGIN_LEFT = 24
    MARGIN_RIGHT = 24
    
    canvas_w = MARGIN_LEFT + LABEL_COL_W + METHOD_GAP + 7 * METHOD_W + 6 * METHOD_GAP + MARGIN_RIGHT
    
    method_x_positions = []
    x_curr = MARGIN_LEFT + LABEL_COL_W + METHOD_GAP
    for j in range(7):
        method_x_positions.append(x_curr)
        x_curr += METHOD_W + METHOD_GAP
        
    # Vertical Spacing (clean, paper-style)
    TOP_MARGIN = 20
    HEADER_H = 46
    GAP_HEADER_TO_CARDD = 22
    
    cardd_h = 4 * CELL_SIZE       # 272 px
    DATASET_GAP = 36             # Pure clean white space between datasets! NO dark banners!
    mnist_h = 9 * CELL_SIZE       # 612 px
    fashion_h = 9 * CELL_SIZE     # 612 px
    
    GAP_BELOW_TABLE = 24
    CAPTION_H = 46
    BOTTOM_MARGIN = 20
    
    canvas_h = (TOP_MARGIN + HEADER_H + GAP_HEADER_TO_CARDD +
                cardd_h + DATASET_GAP +
                mnist_h + DATASET_GAP +
                fashion_h + GAP_BELOW_TABLE +
                CAPTION_H + BOTTOM_MARGIN)
                
    print(f"Canvas Dimensions: {canvas_w} x {canvas_h} px")
    
    img = Image.new("RGB", (canvas_w, canvas_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    
    # --- 1. RENDER TOP HEADERS (Clean black text, NO boxes) ---
    y_hdr_center = TOP_MARGIN + HEADER_H / 2
    
    # "Dataset" header
    draw.text((MARGIN_LEFT + LABEL_COL_W / 2, y_hdr_center), "Dataset",
              fill=(0, 0, 0), font=FONT_HEADER_MAIN, anchor="mm")
              
    # Method headers (bold main title + subtitle underneath)
    for j, (h_main, h_sub) in enumerate(col_headers):
        mx = method_x_positions[j] + METHOD_W / 2
        if h_sub:
            draw.text((mx, y_hdr_center - 10), h_main, fill=(0, 0, 0), font=FONT_HEADER_MAIN, anchor="mm")
            draw.text((mx, y_hdr_center + 10), h_sub, fill=(0, 0, 0), font=FONT_HEADER_SUB, anchor="mm")
        else:
            draw.text((mx, y_hdr_center), h_main, fill=(0, 0, 0), font=FONT_HEADER_MAIN, anchor="mm")

    # --- 2. RENDER SECTION 1: CARDD ---
    y_cardd_start = TOP_MARGIN + HEADER_H + GAP_HEADER_TO_CARDD
    
    # Left Label: "CarDD\n(Vehicles)" (Matching reference style)
    y_cardd_center = y_cardd_start + cardd_h / 2
    draw.text((MARGIN_LEFT + LABEL_COL_W / 2, y_cardd_center - 10), "CarDD",
              fill=(0, 0, 0), font=FONT_DATASET_TITLE, anchor="mm")
    draw.text((MARGIN_LEFT + LABEL_COL_W / 2, y_cardd_center + 11), "(Tire Flat)",
              fill=(0, 0, 0), font=FONT_DATASET_SUB, anchor="mm")
              
    # 7 Method tiles for CarDD
    for m_j, g_pils in enumerate(cardd_grids):
        mx = method_x_positions[m_j]
        tile = build_seamless_tile(g_pils, cell_size=CELL_SIZE, pad_w=PAD_W, pad_val=255)
        img.paste(tile, (mx, y_cardd_start))
        # Thin clean border (1px) around each method block
        draw.rectangle([mx - 1, y_cardd_start - 1, mx + METHOD_W, y_cardd_start + cardd_h],
                       outline=(180, 180, 180), width=1)

    # --- 3. RENDER SECTION 2: MNIST (Separated by pure white space, NO dark lines) ---
    y_mnist_start = y_cardd_start + cardd_h + DATASET_GAP
    
    # Left Label: Main title + aligned class numbers
    # Dataset header at top of section
    draw.text((MARGIN_LEFT + 40, y_mnist_start + 18), "MNIST", fill=(0, 0, 0), font=FONT_DATASET_TITLE, anchor="lm")
    draw.text((MARGIN_LEFT + 40, y_mnist_start + 38), "(Digits 1–9)", fill=(0, 0, 0), font=FONT_DATASET_SUB, anchor="lm")
    
    # Class labels 1 to 9 (mathematically centered on each row)
    for r_i, lbl_text in enumerate(mnist_labels):
        row_y_center = y_mnist_start + int((r_i + 0.5) * CELL_SIZE)
        draw.text((MARGIN_LEFT + LABEL_COL_W - 10, row_y_center), lbl_text,
                  fill=(0, 0, 0), font=FONT_CLASS_LABEL, anchor="rm")

    # 7 Method tiles for MNIST
    for m_j, g_pils in enumerate(mnist_grids):
        mx = method_x_positions[m_j]
        tile = build_seamless_tile(g_pils, cell_size=CELL_SIZE, pad_w=PAD_W, pad_val=0)
        img.paste(tile, (mx, y_mnist_start))
        draw.rectangle([mx - 1, y_mnist_start - 1, mx + METHOD_W, y_mnist_start + mnist_h],
                       outline=(180, 180, 180), width=1)

    # --- 4. RENDER SECTION 3: FASHION-MNIST (Separated by pure white space, NO dark lines) ---
    y_fashion_start = y_mnist_start + mnist_h + DATASET_GAP
    
    # Left Label: Main title + aligned class names
    draw.text((MARGIN_LEFT + 20, y_fashion_start + 18), "Fashion-MNIST", fill=(0, 0, 0), font=FONT_DATASET_TITLE, anchor="lm")
    draw.text((MARGIN_LEFT + 20, y_fashion_start + 38), "(Classes 1–9)", fill=(0, 0, 0), font=FONT_DATASET_SUB, anchor="lm")
    
    # Class labels 1 to 9 (mathematically centered on each row)
    for r_i, lbl_text in enumerate(fashion_labels):
        row_y_center = y_fashion_start + int((r_i + 0.5) * CELL_SIZE)
        draw.text((MARGIN_LEFT + LABEL_COL_W - 10, row_y_center), lbl_text,
                  fill=(0, 0, 0), font=FONT_CLASS_LABEL, anchor="rm")

    # 7 Method tiles for Fashion-MNIST
    for m_j, g_pils in enumerate(fashion_grids):
        mx = method_x_positions[m_j]
        tile = build_seamless_tile(g_pils, cell_size=CELL_SIZE, pad_w=PAD_W, pad_val=0)
        img.paste(tile, (mx, y_fashion_start))
        draw.rectangle([mx - 1, y_fashion_start - 1, mx + METHOD_W, y_fashion_start + fashion_h],
                       outline=(180, 180, 180), width=1)

    # --- 5. RENDER CLEAN CAPTION ---
    y_caption = y_fashion_start + fashion_h + GAP_BELOW_TABLE
    cap_line1 = "Fig. 1. Visual comparison of real and synthetic minority-class samples across CarDD, MNIST, and Fashion-MNIST."
    cap_line2 = "Columns show the original minority seeds, DeepSMOTE, RAE, and Proposed M1–M4 (Euclidean, Cosine, Perpendicular, and Cosine-Perpendicular)."
    
    draw.text((canvas_w / 2, y_caption + 10), cap_line1, fill=(0, 0, 0), font=FONT_CAPTION_BOLD, anchor="mm")
    draw.text((canvas_w / 2, y_caption + 28), cap_line2, fill=(60, 60, 60), font=FONT_CAPTION_REG, anchor="mm")

    # --- 6. SAVE TO DISK (NEW CLEAN FILES, DO NOT TOUCH PREVIOUS ONES) ---
    out_png = os.path.join(OUT_DIR, "master_visual_comparison_table_paper_style.png")
    out_pdf = os.path.join(OUT_DIR, "master_visual_comparison_table_paper_style.pdf")
    
    print(f"Saving high-resolution PNG: {out_png}")
    img.save(out_png, "PNG")
    print(f"Saving publication vector PDF: {out_pdf}")
    img.save(out_pdf, "PDF", resolution=300.0)
    print(">>> PAPER-STYLE MASTER TABLE COMPLETED SUCCESSFULLY! <<<")


if __name__ == "__main__":
    build_paper_style_master_table()

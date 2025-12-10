import os
import cv2
import random
import shutil

# ============================
# KONFIGURASI
# ============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MVTec_DIR = os.path.join(BASE_DIR, "cable")   # folder asli MVTec AD Cable

YOLO_DIR = os.path.join(BASE_DIR, "cable_yolo")
YOLO_IMG_DIR = os.path.join(YOLO_DIR, "images")
YOLO_LABEL_DIR = os.path.join(YOLO_DIR, "labels")

os.makedirs(YOLO_IMG_DIR, exist_ok=True)
os.makedirs(YOLO_LABEL_DIR, exist_ok=True)

# daftar class defect
CLASS_MAP = {
    "bent_wire": 0,
    "combined": 1,
    "cut_inner_insulation": 2,
    "cut_outer_insulation": 3,
    "missing_cable": 4,
    "missing_wire": 5,
    "poke_insulation": 6
}

# ============================
# 1. Konversi Mask → Bounding Box YOLO
# ============================

def get_yolo_bboxes(mask_path):
    mask = cv2.imread(mask_path)

    gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bboxes = []
    h, w = gray.shape

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)

        x_center = (x + bw / 2) / w
        y_center = (y + bh / 2) / h
        ww = bw / w
        hh = bh / h

        bboxes.append((x_center, y_center, ww, hh))

    return bboxes


# ============================
# 2. Proses Semua Gambar
# ============================

all_output_filenames = []

for defect_class, class_id in CLASS_MAP.items():
    image_folder = os.path.join(MVTec_DIR, "test", defect_class)
    mask_folder = os.path.join(MVTec_DIR, "ground_truth", defect_class)

    if not os.path.exists(image_folder):
        continue

    print(f"\nProcessing class: {defect_class}")

    for img_name in os.listdir(image_folder):
        if not img_name.endswith(".png"):
            continue

        img_path = os.path.join(image_folder, img_name)
        mask_path = os.path.join(mask_folder, img_name.replace(".png", "_mask.png"))

        # ⭐⭐ FIX: buat nama file unik
        new_img_name = f"{defect_class}_{img_name}"
        new_label_name = new_img_name.replace(".png", ".txt")

        out_img_path = os.path.join(YOLO_IMG_DIR, new_img_name)
        out_label_path = os.path.join(YOLO_LABEL_DIR, new_label_name)

        # copy image
        shutil.copy(img_path, out_img_path)

        # jika ada mask → convert bounding box
        if os.path.exists(mask_path):
            bboxes = get_yolo_bboxes(mask_path)

            with open(out_label_path, "w") as f:
                for (xc, yc, w, h) in bboxes:
                    f.write(f"{class_id} {xc} {yc} {w} {h}\n")
        else:
            # file label kosong (image but no defect)
            open(out_label_path, "w").close()

        all_output_filenames.append(new_img_name)


# ============================
# 3. Split Train / Val (80/20)
# ============================

random.shuffle(all_output_filenames)

train_split = int(0.8 * len(all_output_filenames))
train_files = all_output_filenames[:train_split]
val_files = all_output_filenames[train_split:]

os.makedirs(os.path.join(YOLO_IMG_DIR, "train"), exist_ok=True)
os.makedirs(os.path.join(YOLO_IMG_DIR, "val"), exist_ok=True)
os.makedirs(os.path.join(YOLO_LABEL_DIR, "train"), exist_ok=True)
os.makedirs(os.path.join(YOLO_LABEL_DIR, "val"), exist_ok=True)

def move_file(img_file, split):
    img_src = os.path.join(YOLO_IMG_DIR, img_file)
    lbl_src = os.path.join(YOLO_LABEL_DIR, img_file.replace(".png", ".txt"))

    shutil.move(img_src, os.path.join(YOLO_IMG_DIR, split, img_file))
    shutil.move(lbl_src, os.path.join(YOLO_LABEL_DIR, split, img_file.replace(".png", ".txt")))

for f in train_files:
    move_file(f, "train")

for f in val_files:
    move_file(f, "val")

print("\nDataset YOLO selesai dibuat!")
print("Folder output:", YOLO_DIR)

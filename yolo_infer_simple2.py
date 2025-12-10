from ultralytics import YOLO
import os

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # 1. Path ke model YOLO yang sudah dilatih
    weight_path = os.path.join(
        base_dir,
        "runs_cable",
        "yolo_cable_simple2",
        "weights",
        "best.pt"  # kalau mau pakai last.pt juga boleh
    )

    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"Model tidak ditemukan di: {weight_path}")

    # 2. Load model
    model = YOLO(weight_path)

    # 3. Folder gambar yang mau diuji (pakai val biar kelihatan)
    val_images = os.path.join(base_dir, "cable_yolo", "images", "val")
    if not os.path.exists(val_images):
        raise FileNotFoundError(f"Folder val tidak ditemukan: {val_images}")

    # 4. Prediksi & simpan hasilnya
    results = model.predict(
        source=val_images,
        imgsz=640,
        conf=0.25,
        save=True,             # simpan gambar dengan bounding box
        project="runs_cable",  # hasilnya tetap di dalam runs_cable
        name="yolo_cable_simple2_infer",  # folder baru untuk hasil inferensi
        save_conf=True         # simpan nilai confidence di gambar
    )

    print("Inferensi selesai.")
    print("Cek folder:", os.path.join(base_dir, "runs_cable", "yolo_cable_simple2_infer"))

if __name__ == "__main__":
    main()

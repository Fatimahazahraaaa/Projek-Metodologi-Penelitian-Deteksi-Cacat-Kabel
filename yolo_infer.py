from ultralytics import YOLO
import os

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # path ke model terbaik (sesuaikan namanya: yolo_cable2)
    best_weight = os.path.join(
        base_dir,
        "runs_cable",
        "yolo_cable2",
        "weights",
        "best.pt"
    )

    if not os.path.exists(best_weight):
        raise FileNotFoundError(f"Model best.pt tidak ditemukan di: {best_weight}")

    model = YOLO(best_weight)

    # pakai gambar-gambar validation buat diuji
    val_images = os.path.join(base_dir, "cable_yolo", "images", "val")

    results = model.predict(
        source=val_images,
        imgsz=640,
        conf=0.25,
        save=True,   # simpan gambar hasil deteksi
        project="runs_cable",
        name="yolo_cable2_infer"
    )

    print("Inferensi selesai.")
    print("Cek folder:", os.path.join(base_dir, "runs_cable", "yolo_cable2_infer"))

if __name__ == "__main__":
    main()

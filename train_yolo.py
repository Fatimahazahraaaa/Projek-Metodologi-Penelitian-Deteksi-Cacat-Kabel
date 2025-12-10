from ultralytics import YOLO

def main():
    # Load model YOLOv8n (paling ringan, cocok di laptop)
    model = YOLO("yolov8n.pt")  # file akan otomatis di-download kalau belum ada

    results = model.train(
        data="cable_yolo.yaml",   # file yaml yang barusan kamu buat
        epochs=50,
        imgsz=640,
        batch=8,
        workers=2,
        project="runs_cable",
        name="yolo_cable",
        lr0=1e-3,
        patience=10  # early stopping kalau sudah konvergen
    )

    print("Training selesai.")
    print("Hasil training ada di folder:", results.save_dir)

if __name__ == "__main__":
    main()

from ultralytics import YOLO

def main():
    # model ringan
    model = YOLO("yolov8n.pt")

    results = model.train(
        data="cable_yolo.yaml",
        epochs=5,          # dibuat singkat dulu
        imgsz=640,
        batch=4,           # lebih ringan untuk CPU
        workers=2,
        project="runs_cable",
        name="yolo_cable_simple",
        lr0=1e-3,
        patience=3,
        save=True
    )

    print("Training selesai.")
    print("Hasil ada di:", results.save_dir)

if __name__ == "__main__":
    main()

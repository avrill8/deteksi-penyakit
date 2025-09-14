# ============================================================
# Split Dataset (dataset_image → dataset)
# ============================================================
import os
import shutil
import random

def split_dataset(original_dir, output_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Membagi dataset menjadi train/val/test sesuai rasio.
    Struktur awal:
        original_dir/
            kelas1/
            kelas2/
    Struktur hasil:
        output_dir/
            train/kelas1/
            val/kelas1/
            test/kelas1/
    """
    if not os.path.exists(original_dir):
        raise FileNotFoundError(f"❌ Folder dataset '{original_dir}' tidak ditemukan!")

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    classes = os.listdir(original_dir)
    for cls in classes:
        cls_path = os.path.join(original_dir, cls)
        if not os.path.isdir(cls_path):
            continue

        # Ambil hanya file gambar
        images = [f for f in os.listdir(cls_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        random.shuffle(images)

        if len(images) == 0:
            print(f"⚠️ Tidak ada gambar di folder {cls}, dilewati...")
            continue

        train_count = int(len(images) * train_ratio)
        val_count = int(len(images) * val_ratio)

        splits = {
            "train": images[:train_count],
            "val": images[train_count:train_count + val_count],
            "test": images[train_count + val_count:]
        }

        for split, split_images in splits.items():
            split_dir = os.path.join(output_dir, split, cls)
            os.makedirs(split_dir, exist_ok=True)

            for img in split_images:
                src = os.path.join(cls_path, img)
                dst = os.path.join(split_dir, img)
                try:
                    shutil.copyfile(src, dst)
                except Exception as e:
                    print(f"❌ Gagal copy {src} → {dst}, error: {e}")

    print(f"\n✅ Dataset berhasil di-split ke folder '{output_dir}'")


if __name__ == "__main__":
    ORIGINAL_DATASET = "dataset_ayam"   # folder asli (belum split)
    OUTPUT_DATASET = "dataset_done"           # folder tujuan hasil split
    split_dataset(ORIGINAL_DATASET, OUTPUT_DATASET)

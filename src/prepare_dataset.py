import argparse
from pathlib import Path

import cv2
from tqdm import tqdm

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def prepare_dataset(
    input_dir: Path,
    hr_dir: Path,
    lr_dir: Path,
    hr_size: int = 128,
    lr_size: int = 32,
    max_images: int | None = None,
):
    if not input_dir.exists():
        raise FileNotFoundError(f"Dossier d'images sources introuvable : {input_dir}")

    hr_dir.mkdir(parents=True, exist_ok=True)
    lr_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted([
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_EXTS
    ])

    if max_images is not None:
        image_files = image_files[:max_images]

    saved = 0
    for img_path in tqdm(image_files, desc="Préparation des paires LR/HR"):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        img_hr = cv2.resize(img_bgr, (hr_size, hr_size), interpolation=cv2.INTER_CUBIC)
        img_lr = cv2.resize(img_hr, (lr_size, lr_size), interpolation=cv2.INTER_CUBIC)

        out_name = f"{img_path.stem}.png"
        cv2.imwrite(str(hr_dir / out_name), img_hr)
        cv2.imwrite(str(lr_dir / out_name), img_lr)
        saved += 1

    print(f"Terminé : {saved} paires sauvegardées dans '{hr_dir}' et '{lr_dir}'.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Génère les paires d'images LR et HR pour l'entraînement SRGAN."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/original_images"),
        help="Dossier contenant les images sources haute résolution",
    )
    parser.add_argument(
        "--hr-dir",
        type=Path,
        default=Path("data/hr_images"),
        help="Dossier de sortie pour les images HR",
    )
    parser.add_argument(
        "--lr-dir",
        type=Path,
        default=Path("data/lr_images"),
        help="Dossier de sortie pour les images LR",
    )
    parser.add_argument("--hr-size", type=int, default=128)
    parser.add_argument("--lr-size", type=int, default=32)
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Nombre maximum d'images à traiter (par défaut : toutes)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_dataset(
        input_dir=args.input_dir,
        hr_dir=args.hr_dir,
        lr_dir=args.lr_dir,
        hr_size=args.hr_size,
        lr_size=args.lr_size,
        max_images=args.max_images,
    )
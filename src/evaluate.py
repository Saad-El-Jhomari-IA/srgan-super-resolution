import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from keras.models import load_model
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


def load_pairs(lr_dir: Path, hr_dir: Path, max_samples: int = 200):
    common = sorted(list(
        {p.name for p in lr_dir.iterdir() if p.is_file()}.intersection(
            {p.name for p in hr_dir.iterdir() if p.is_file()}
        )
    ))[:max_samples]

    lr_imgs, hr_imgs = [], []
    for name in common:
        lr = cv2.cvtColor(cv2.imread(str(lr_dir / name)), cv2.COLOR_BGR2RGB)
        hr = cv2.cvtColor(cv2.imread(str(hr_dir / name)), cv2.COLOR_BGR2RGB)
        if lr is not None and hr is not None:
            lr_imgs.append(lr.astype(np.float32) / 255.0)
            hr_imgs.append(hr.astype(np.float32) / 255.0)

    return np.array(lr_imgs), np.array(hr_imgs)


def main():
    parser = argparse.ArgumentParser(description="Évaluation d'un générateur SRGAN.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--lr-dir", type=Path, required=True)
    parser.add_argument("--hr-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--out-fig", type=Path, default=Path("results/comparison_e8.png"))
    args = parser.parse_args()

    lr_imgs, hr_imgs = load_pairs(args.lr_dir, args.hr_dir, args.samples)
    generator = load_model(args.model, compile=False)
    sr_imgs = np.clip(generator.predict(lr_imgs, verbose=0), 0.0, 1.0)

    psnr_vals = [psnr(hr_imgs[i], sr_imgs[i], data_range=1.0) for i in range(len(lr_imgs))]
    ssim_vals = [
        ssim(hr_imgs[i], sr_imgs[i], channel_axis=-1, data_range=1.0)
        for i in range(len(lr_imgs))
    ]

    print(f"Évaluation sur {len(lr_imgs)} images -> PSNR: {np.mean(psnr_vals):.2f} dB | SSIM: {np.mean(ssim_vals):.4f}")

    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    n_show = min(2, len(lr_imgs))
    fig, axes = plt.subplots(n_show, 3, figsize=(12, 4 * n_show))
    if n_show == 1:
        axes = np.expand_dims(axes, axis=0)

    for r in range(n_show):
        axes[r, 0].imshow(lr_imgs[r])
        axes[r, 0].set_title("LR (32×32)")
        axes[r, 0].axis("off")

        axes[r, 1].imshow(sr_imgs[r])
        axes[r, 1].set_title(f"SRGAN ({args.model.stem})")
        axes[r, 1].axis("off")

        axes[r, 2].imshow(hr_imgs[r])
        axes[r, 2].set_title("HR Réel (128×128)")
        axes[r, 2].axis("off")

    plt.tight_layout()
    plt.savefig(args.out_fig, dpi=150)
    print(f"Figure enregistrée dans {args.out_fig}")


if __name__ == "__main__":
    main()
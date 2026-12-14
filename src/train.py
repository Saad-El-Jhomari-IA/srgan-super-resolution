import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.models import (
    build_vgg_extractor,
    create_combined_gan,
    create_discriminator,
    create_generator,
)


def load_dataset(lr_dir: Path, hr_dir: Path, n_images: int):
    lr_list = sorted(os.listdir(lr_dir))[:n_images]
    hr_list = sorted(os.listdir(hr_dir))[:n_images]
    common = sorted(list(set(lr_list).intersection(set(hr_list))))[:n_images]

    if not common:
        raise ValueError(f"Aucune paire LR/HR trouvée dans {lr_dir} et {hr_dir}.")

    lr_images, hr_images = [], []
    for img_name in tqdm(common, desc="Chargement des paires LR/HR"):
        img_lr = cv2.imread(str(lr_dir / img_name))
        img_hr = cv2.imread(str(hr_dir / img_name))
        if img_lr is None or img_hr is None:
            continue

        img_lr = cv2.cvtColor(img_lr, cv2.COLOR_BGR2RGB)
        img_hr = cv2.cvtColor(img_hr, cv2.COLOR_BGR2RGB)
        lr_images.append(img_lr)
        hr_images.append(img_hr)

    lr_images = np.array(lr_images, dtype=np.float32) / 255.0
    hr_images = np.array(hr_images, dtype=np.float32) / 255.0
    return lr_images, hr_images


def train(args):
    lr_images, hr_images = load_dataset(args.lr_dir, args.hr_dir, args.n_images)
    lr_train, _, hr_train, _ = train_test_split(
        lr_images, hr_images, test_size=args.test_size, random_state=42
    )
    print(f"Train LR: {lr_train.shape}")

    lr_shape = lr_train.shape[1:]
    hr_shape = hr_train.shape[1:]

    generator = create_generator(lr_shape=lr_shape, num_res_blocks=args.res_blocks)
    discriminator = create_discriminator(hr_shape=hr_shape)
    discriminator.compile(
        loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"]
    )

    vgg = build_vgg_extractor(hr_shape=hr_shape)
    gan_model = create_combined_gan(
        generator, discriminator, vgg, lr_shape=lr_shape, hr_shape=hr_shape
    )
    gan_model.compile(
        loss=["binary_crossentropy", "mse"],
        loss_weights=[1e-3, 1.0],
        optimizer="adam",
    )

    num_batches = int(hr_train.shape[0] // args.batch_size)
    train_lr_batches = [
        lr_train[i * args.batch_size : (i + 1) * args.batch_size]
        for i in range(num_batches)
    ]
    train_hr_batches = [
        hr_train[i * args.batch_size : (i + 1) * args.batch_size]
        for i in range(num_batches)
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for e in range(args.epochs):
        fake_label = np.zeros((args.batch_size, 1), dtype=np.float32)
        real_label = np.ones((args.batch_size, 1), dtype=np.float32)

        g_losses, d_losses = [], []

        for b in tqdm(range(num_batches), desc=f"Epoch {e + 1}/{args.epochs}"):
            lr_imgs = train_lr_batches[b]
            hr_imgs = train_hr_batches[b]

            fake_imgs = generator.predict_on_batch(lr_imgs)

            discriminator.trainable = True
            d_loss_gen = discriminator.train_on_batch(fake_imgs, fake_label)
            d_loss_real = discriminator.train_on_batch(hr_imgs, real_label)
            d_loss = 0.5 * np.add(d_loss_gen, d_loss_real)

            discriminator.trainable = False
            image_features = vgg.predict(hr_imgs, verbose=0)

            g_loss, _, _ = gan_model.train_on_batch(
                [lr_imgs, hr_imgs], [real_label, image_features]
            )

            d_losses.append(d_loss)
            g_losses.append(g_loss)

        g_loss_avg = np.mean(g_losses, axis=0)
        d_loss_avg = np.mean(d_losses, axis=0)
        print(
            f"Epoch {e + 1}/{args.epochs} | N={args.n_images} | "
            f"g_loss: {g_loss_avg:.4f} | d_loss: {d_loss_avg}"
        )

        if ((e + 1) % args.save_every == 0) or ((e + 1) == args.epochs):
            ckpt_path = args.output_dir / f"gen_N{args.n_images}_e{e + 1}.h5"
            generator.save(ckpt_path)
            print(f"Checkpoint sauvegardé : {ckpt_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Entraînement SRGAN sur MIRFLICKR.")
    parser.add_argument("--lr-dir", type=Path, default=Path("data/lr_images"))
    parser.add_argument("--hr-dir", type=Path, default=Path("data/hr_images"))
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--n-images", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--res-blocks", type=int, default=16)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--save-every", type=int, default=5)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
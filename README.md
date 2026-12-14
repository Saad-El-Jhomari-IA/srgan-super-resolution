# SRGAN — Image Super-Resolution (×4)

Image super-resolution project (**32×32 → 128×128**) based on the **SRGAN** architecture (_Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network_) trained on the **MIRFLICKR-25K** dataset, featuring modular Python scripts and a **FastAPI** web application.

## Project Structure

- `src/prepare_dataset.py`: creates paired low-resolution (`32×32`) and high-resolution (`128×128`) images.
- `src/models.py`: residual generator, discriminator, VGG19 feature extractor, and combined GAN model.
- `src/train.py`: CLI-configurable training pipeline and checkpoint saving.
- `src/evaluate.py`: computes **PSNR** and **SSIM** metrics and generates visual comparisons.
- `web/`: FastAPI backend (`POST /api/upscale`) and web interface.

## Experimental Results

| Run          | Images (`N`) | Completed Epochs | Mean PSNR | Mean SSIM |
| :----------- | :----------: | :--------------: | :-------: | :-------: |
| Pilot run    |    5,000     |        2         | 18.04 dB  |  0.4960   |
| Extended run |    10,000    |    8 (of 20)     | 16.33 dB  |  0.4488   |

## Run the Web App Locally

1. Place your trained model (e.g., `gen_N10000_e8.h5`) in `models/`.
2. Install the web dependencies:
   ```bash
   pip install -r web/requirements.txt
   ```

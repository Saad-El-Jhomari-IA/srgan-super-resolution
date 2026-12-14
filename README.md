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
| Extended run |    10,000    |        8         | 16.33 dB  |  0.4488   |

## Run the Web App Locally

1. Place your trained model in `models/`.
2. Install the web dependencies:
   ```bash
   pip install -r web/requirements.txt
   ```

## Results & Current Test (`gen_N10000_e8`)

An initial qualitative test was conducted after **8 epochs** of training on **10,000 images** from the MIRFLICKR dataset (8,000 training images with `batch_size = 1` and the original `train_on_batch` loop).

![SRGAN test after 8 epochs](results/test_srgan_e8.png)

### Analysis & Current Limitations

- **Intermediate result**: The `32×32 → 128×128` reconstruction smooths out heavy blockiness and recovers coarse structures (horse head, sky/silhouette, reflections), while fine details and high-frequency textures remain blurry compared to the ground-truth `HR` image.
- **High training time (~23 minutes per epoch)**: With `batch_size = 1` over 8,000 pairs (8,000 steps per epoch including generator inference, discriminator training, VGG19 feature extraction, and GAN updates), each epoch takes around **23 minutes** (nearly 3 hours for 8 epochs).
- **Incomplete training**: 8 epochs are not enough for an SRGAN model to fully converge to sharp, realistic textures; **more training epochs** (and/or more training images) are needed to improve sharpness and fine details.
- **Session & hardware constraints**: Long Google Colab sessions can face runtime disconnections or memory limits, and the generator trained on `32×32 → 128×128` is tailored to this ×4 upscaling factor.

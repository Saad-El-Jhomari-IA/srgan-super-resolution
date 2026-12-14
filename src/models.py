from keras import Model
from keras.applications import VGG19
from keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Flatten,
    Input,
    LeakyReLU,
    PReLU,
    UpSampling2D,
    add,
)


def res_block(ip):
    res_model = Conv2D(64, (3, 3), padding="same")(ip)
    res_model = BatchNormalization(momentum=0.5)(res_model)
    res_model = PReLU(shared_axes=[1, 2])(res_model)

    res_model = Conv2D(64, (3, 3), padding="same")(res_model)
    res_model = BatchNormalization(momentum=0.5)(res_model)
    return add([ip, res_model])


def upscale_block(ip):
    up_model = Conv2D(256, (3, 3), padding="same")(ip)
    up_model = UpSampling2D(size=2)(up_model)
    up_model = PReLU(shared_axes=[1, 2])(up_model)
    return up_model


def create_generator(lr_shape=(32, 32, 3), num_res_blocks=16):
    gen_ip = Input(shape=lr_shape)
    x = Conv2D(64, (9, 9), padding="same")(gen_ip)
    x = PReLU(shared_axes=[1, 2])(x)

    skip = x
    for _ in range(num_res_blocks):
        x = res_block(x)

    x = Conv2D(64, (3, 3), padding="same")(x)
    x = BatchNormalization(momentum=0.5)(x)
    x = add([x, skip])

    x = upscale_block(x)
    x = upscale_block(x)

    op = Conv2D(3, (9, 9), padding="same")(x)
    return Model(inputs=gen_ip, outputs=op, name="SRGAN_Generator")


def discriminator_block(ip, filters, strides=1, bn=True):
    disc_model = Conv2D(filters, (3, 3), strides=strides, padding="same")(ip)
    if bn:
        disc_model = BatchNormalization(momentum=0.8)(disc_model)
    disc_model = LeakyReLU(negative_slope=0.2)(disc_model)
    return disc_model


def create_discriminator(hr_shape=(128, 128, 3)):
    disc_ip = Input(shape=hr_shape)
    df = 64

    d1 = discriminator_block(disc_ip, df, bn=False)
    d2 = discriminator_block(d1, df, strides=2)
    d3 = discriminator_block(d2, df * 2)
    d4 = discriminator_block(d3, df * 2, strides=2)
    d5 = discriminator_block(d4, df * 4)
    d6 = discriminator_block(d5, df * 4, strides=2)
    d7 = discriminator_block(d6, df * 8)
    d8 = discriminator_block(d7, df * 8, strides=2)

    d8_5 = Flatten()(d8)
    d9 = Dense(df * 16)(d8_5)
    d10 = LeakyReLU(negative_slope=0.2)(d9)
    validity = Dense(1, activation="sigmoid")(d10)

    return Model(inputs=disc_ip, outputs=validity, name="SRGAN_Discriminator")


def build_vgg_extractor(hr_shape=(128, 128, 3), layer_index=10):
    vgg = VGG19(weights="imagenet", include_top=False, input_shape=hr_shape)
    vgg.trainable = False
    return Model(inputs=vgg.inputs, outputs=vgg.layers[layer_index].output, name="VGG19_Extractor")


def create_combined_gan(generator, discriminator, vgg, lr_shape=(32, 32, 3), hr_shape=(128, 128, 3)):
    lr_ip = Input(shape=lr_shape)
    hr_ip = Input(shape=hr_shape)

    gen_img = generator(lr_ip)
    gen_features = vgg(gen_img)

    discriminator.trainable = False
    validity = discriminator(gen_img)

    return Model(inputs=[lr_ip, hr_ip], outputs=[validity, gen_features], name="SRGAN_Combined")
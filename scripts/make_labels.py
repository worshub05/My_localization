#!/usr/bin/env python3
"""Render a QR-code texture (PNG) for every shelf label that is physically
on a shelf (see my_localization/inventory.py).

    sudo apt install python3-qrcode python3-opencv     # once
    python3 scripts/make_labels.py

Writes worlds/textures/<label>.png; generate_manipulator_world.py then puts
them on the racks.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, ROOT)
from my_localization import inventory as inv  # noqa: E402

TEX_DIR = os.path.join(ROOT, 'worlds', 'textures')


def qr_image(text, pixels=256):
    import qrcode
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M,
                       box_size=10, border=2)
    qr.add_data(text)
    qr.make(fit=True)
    img = qr.make_image(fill_color='black', back_color='white')
    return img.get_image().convert('RGB').resize((pixels, pixels), 0)


def main():
    os.makedirs(TEX_DIR, exist_ok=True)
    n = 0
    for key in inv.all_keys():
        sku = inv.actual_sku(key)
        if sku is None:
            continue                     # missing label: nothing on the shelf
        qr_image(sku).save(os.path.join(TEX_DIR, f'{key}.png'))
        n += 1
    print(f'Wrote {n} label textures to {TEX_DIR} '
          f'({len(inv.all_keys()) - n} shelves have no label)')


if __name__ == '__main__':
    main()

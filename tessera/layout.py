"""Putting finished images next to each other for comparison."""

from PIL import Image, ImageDraw, ImageFont


def side_by_side(images, labels, gap=16, label_h=40, background=(24, 24, 24)):
    """PIL images in a row, each with a caption above it."""
    font = ImageFont.load_default(size=26)
    width = sum(im.width for im in images) + gap * (len(images) + 1)
    height = max(im.height for im in images) + label_h + gap * 2
    sheet = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(sheet)
    x = gap
    for im, label in zip(images, labels):
        draw.text((x, gap), label, fill=(235, 235, 235), font=font)
        sheet.paste(im, (x, gap + label_h))
        x += im.width + gap
    return sheet

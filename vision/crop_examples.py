from PIL import Image

from . import ROOT, load_image, project_module

OUT = ROOT / "vision" / "crop_examples.jpg"
SIZE = 240
GOOD = ["gem_test/images/red_royal_head_182316714.jpg", "gem_test/images/painted_pair_202018996.jpg",
        "gem_test/images/carved_stela_202019332.jpg", "eval/visitor_images/625726_1_background.jpg",
        "eval/visitor_images/570350_1_all.jpg"]
BAD = ["gem_test/images/two_royal_heads_188697147.jpg", "gem_test/images/grain_grinders_202019413.jpg",
       "gem_test/images/servant_figurines_202018973.jpg", "eval/visitor_images/591078_1_all.jpg",
       "eval/visitor_images/546988_1_all.jpg"]


def main():
    cropper = project_module("search").load_cropper()
    sheet = Image.new("RGB", (len(GOOD) * SIZE, 4 * SIZE), "white")
    for group, paths in enumerate((GOOD, BAD)):
        for column, path in enumerate(paths):
            photo = load_image(ROOT / path)
            for row, image in enumerate((photo, cropper.crop(photo))):
                image = image.copy()
                image.thumbnail((SIZE - 8, SIZE - 8))
                sheet.paste(image, (column * SIZE, (2 * group + row) * SIZE))
    sheet.save(OUT)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()

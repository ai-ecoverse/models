import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROWS = 60
HZ = 30


def font(size):
    return ImageFont.load_default(size=size)


def button(d, box, label, fill, fg, size=18):
    d.rounded_rectangle(box, radius=6, fill=fill, outline=(60, 60, 60))
    f = font(size)
    l, t, r, b = d.textbbox((0, 0), label, font=f)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    d.text((cx - (r - l) / 2, cy - (b - t) / 2 - t), label, fill=fg, font=f)


def chrome(d, w, title):
    d.rectangle((0, 0, w, 40), fill=(232, 232, 236))
    for i, c in enumerate([(237, 106, 94), (245, 191, 79), (98, 197, 84)]):
        d.ellipse((14 + 22 * i, 13, 28 + 22 * i, 27), fill=c)
    d.rounded_rectangle((120, 8, w - 120, 32), radius=8, fill=(255, 255, 255))
    d.text((136, 12), title, fill=(90, 90, 90), font=font(14))


def form_page(w, h, hover):
    im = Image.new("RGB", (w, h), (250, 250, 252))
    d = ImageDraw.Draw(im)
    chrome(d, w, "https://example.test/signup")
    d.text((80, 80), "Create your account", fill=(20, 20, 30), font=font(34))
    boxes = {}
    for i, name in enumerate(["Full name", "Email address", "Password"]):
        y = 160 + i * 90
        d.text((80, y), name, fill=(40, 40, 50), font=font(18))
        d.rectangle((80, y + 28, 620, y + 68), fill=(255, 255, 255), outline=(160, 160, 170))
        boxes[name] = (80, y + 28, 620, y + 68)
    d.rectangle((80, 440, 102, 462), fill=(255, 255, 255), outline=(90, 90, 100), width=2)
    d.text((114, 440), "Remember me", fill=(40, 40, 50), font=font(18))
    boxes["Remember me"] = (80, 440, 102, 462)
    sub = (80, 500, 240, 550)
    can = (260, 500, 420, 550)
    button(d, sub, "Submit", (40, 110, 230) if not hover else (30, 90, 200), (255, 255, 255))
    button(d, can, "Cancel", (225, 225, 230), (30, 30, 30))
    boxes["Submit"], boxes["Cancel"] = sub, can
    d.rectangle((720, 140, w - 80, h - 80), fill=(240, 242, 248), outline=(210, 210, 220))
    d.text((750, 170), "Why join?", fill=(20, 20, 30), font=font(24))
    for i, line in enumerate(["Unlimited projects", "Team sharing", "Priority support", "Export to PDF"]):
        d.text((760, 220 + 40 * i), "- " + line, fill=(60, 60, 70), font=font(18))
    return im, boxes


def list_page(w, h, hover):
    im = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(im)
    chrome(d, w, "https://files.example.test/shared")
    d.rectangle((0, 40, 220, h), fill=(244, 245, 248))
    boxes = {}
    for i, name in enumerate(["Home", "Pricing", "Docs", "Blog", "Contact"]):
        y = 70 + 44 * i
        d.text((30, y), name, fill=(30, 80, 200), font=font(20))
        boxes[name] = (30, y, 30 + 12 * len(name), y + 24)
    files = ["notes.txt", "report.pdf", "budget.xlsx", "photo.png", "slides.key", "archive.zip"]
    for i, name in enumerate(files):
        y = 80 + 56 * i
        fill = (232, 240, 254) if hover and i == 1 else (255, 255, 255)
        d.rectangle((260, y, w - 60, y + 48), fill=fill, outline=(225, 225, 230))
        d.rectangle((276, y + 10, 304, y + 38), fill=(120, 150, 210))
        d.text((320, y + 12), name, fill=(30, 30, 40), font=font(20))
        d.text((w - 260, y + 14), f"{12 + 7 * i} KB", fill=(120, 120, 130), font=font(16))
        boxes[name] = (260, y, w - 60, y + 48)
    sl = (300, h - 120, 900, h - 100)
    d.rounded_rectangle(sl, radius=10, fill=(210, 214, 224))
    d.ellipse((300, h - 128, 336, h - 92), fill=(40, 110, 230))
    boxes["slider"] = sl
    return im, boxes


def long_page(w, h, hover):
    im = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(im)
    chrome(d, w, "https://news.example.test/article")
    d.text((120, 70), "A very long article about synthetic screens", fill=(10, 10, 20), font=font(30))
    rng = np.random.default_rng(7)
    for i in range(18):
        y = 130 + 36 * i
        n = int(rng.integers(60, 95))
        d.text((120, y), ("lorem ipsum dolor sit amet " * 4)[:n], fill=(60, 60, 70), font=font(18))
    d.rectangle((w - 14, 40, w, h), fill=(235, 235, 235))
    d.rectangle((w - 12, 50, w - 2, 200), fill=(170, 170, 170))
    return im, {"page": (120, 130, w - 120, h - 20)}


PAGES = {"form": form_page, "list": list_page, "long": long_page}

CASES = [
    ("form", (1280, 800), "Click the blue Submit button", (0.50, 0.30), (0.40, 0.45), 0),
    ("form", (1280, 800), "Click the Cancel button", (0.20, 0.80), (0.25, 0.70), 0),
    ("form", (1280, 800), "Check the Remember me checkbox", (0.70, 0.20), (0.30, 0.40), 0),
    ("list", (1280, 800), "Click the Pricing link", (0.60, 0.50), (0.30, 0.30), 0),
    ("list", (1280, 800), "Right click the file report.pdf", (0.30, 0.80), (0.40, 0.30), 0),
    ("list", (1280, 800), "Drag the slider to the right end", (0.25, 0.86), (0.40, 0.86), 1),
    ("long", (1280, 800), "Scroll down to read more of the article", (0.50, 0.50), (0.52, 0.52), 0),
    ("form", (1366, 768), "Type your email into the Email address field", (0.80, 0.70), (0.30, 0.35), 0),
]


def make_case(index):
    page, (w, h), task, start, end, held = CASES[index]
    newest, boxes = PAGES[page](w, h, True)
    earlier, _ = PAGES[page](w, h, False)
    t = np.arange(ROWS) / HZ
    s = np.clip((t - t[0]) / (t[-1] - t[0]), 0, 1)
    ease = s * s * (3 - 2 * s)
    xy = np.stack([start[0] + (end[0] - start[0]) * ease, start[1] + (end[1] - start[1]) * ease], 1)
    states = np.zeros((ROWS, 5), np.float32)
    states[:, :2] = xy
    if held:
        states[ROWS // 2 :, 2] = 1.0
    return {
        "index": index,
        "page": page,
        "size": (w, h),
        "task": task,
        "frames": [np.asarray(earlier), np.asarray(newest)],
        "states": states,
        "times": t.astype(np.float64),
        "boxes": boxes,
    }

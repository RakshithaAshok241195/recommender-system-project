"""Put the fonts, avatars and recommendations into one page that needs no internet."""
import base64
from pathlib import Path

HERE = Path(__file__).parent
ASSETS = HERE / "assets"


def encode(name):
    return base64.b64encode((ASSETS / name).read_bytes()).decode()


def build_page():
    fonts = "".join(
        f"@font-face{{font-family:Poppins;font-weight:{w};src:url(data:font/woff2;base64,{encode(f'p{w}.woff2')})}}"
        for w in (400, 600, 700)
    )
    faces = [f"data:image/jpeg;base64,{encode(f'avatar{n}.jpg')}" for n in (1, 2, 3)]
    page = (HERE / "phone.html").read_text(encoding="utf-8")
    page = page.replace("/*FONTS*/", fonts).replace("/*FACES*/", str(faces))
    return page.replace("/*DATA*/", (ASSETS / "data.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    (HERE / "offline_backup.html").write_text(build_page(), encoding="utf-8")
    print("Saved offline_backup.html")

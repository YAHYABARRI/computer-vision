"""Download and check the pinned ONNX artifacts used by the plate module."""

from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "plates"
YOLO = "https://huggingface.co/ishaqinu/yolo26n-license-plate-detection/resolve/b9162ec575eae48a1c3c3d42cd24e87fea83214b"
OCR = "https://huggingface.co/PaddlePaddle/arabic_PP-OCRv5_mobile_rec_onnx/resolve/14aaedcd75825982689ecf5cd64ab33ee083215a"
ARTIFACTS = {
    "alpr_26n.onnx": (f"{YOLO}/alpr_26n.onnx?download=true", "f42b5d166a13ab0802973cd8ee04a08225dd102f98488424cccbfe0e7d4e624a"),
    "arabic_rec.onnx": (f"{OCR}/inference.onnx?download=true", "799113ebf267fbe742deb99eb36e8d42c9ddc5291ceacf92add41b4d52a59110"),
    "arabic_rec.yml": (f"{OCR}/inference.yml", "21368419e6c016c31db55d316d59e11c128e1913e6e6fe10287084710043d3a6"),
}


def checksum(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for filename, (url, digest) in ARTIFACTS.items():
        target = MODEL_DIR / filename
        if target.is_file() and checksum(target) == digest:
            print(f"{filename} : vérifié")
            continue
        temporary = None
        try:
            with NamedTemporaryFile(dir=MODEL_DIR, suffix=".part", delete=False) as file:
                temporary = Path(file.name)
                with urlopen(url, timeout=40) as response:
                    copyfileobj(response, file)
            if checksum(temporary) != digest:
                raise ValueError(f"Somme de contrôle inattendue pour {filename}")
            temporary.replace(target)
            print(f"{filename} : installé")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

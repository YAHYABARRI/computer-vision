
from pathlib import Path

import kagglehub
from filelock import FileLock, Timeout


DATASET = "mbornoe/lisa-traffic-light-dataset"
OUTPUT_DIR = Path(__file__).resolve().parent / "data" / "traffic_lights"


def main() -> None:
    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    lock_path = OUTPUT_DIR.with_name(".traffic_lights.lock")

    try:
        with FileLock(lock_path, timeout=0):
            for archive in OUTPUT_DIR.glob("*.archive"):
                try:
                    size_mib = archive.stat().st_size / (1024 * 1024)
                except FileNotFoundError:
                    continue
                raise SystemExit(
                    f"Archive Kaggle déjà présente ({size_mib:.0f} Mio) dans {OUTPUT_DIR}.\n"
                    "Si un téléchargement est en cours, attends la fin de l’extraction."
                )

            dataset_path = Path(
                kagglehub.dataset_download(DATASET, output_dir=str(OUTPUT_DIR)),
            )
    except Timeout:
        raise SystemExit("Un téléchargement du dataset est déjà en cours.") from None
    except FileExistsError as error:
        raise SystemExit(
            f"Vérifie le contenu du dossier {OUTPUT_DIR}. KaggleHub signale que ce dossier "
            "est déjà occupé ou qu’un fichier porte le même nom."
        ) from error

    print("Dataset disponible.")
    print("Emplacement :", dataset_path)
    for file in dataset_path.rglob("*"):
        if file.is_file():
            print(file.relative_to(dataset_path))


if __name__ == "__main__":
    main()

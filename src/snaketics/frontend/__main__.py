from __future__ import annotations
import argparse
import sys
from pathlib import Path
from .backend_data import HYBRID_DIRECTORY, NoBackendData, load_history


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m snaketics.frontend",
                                     description="Ver jugar a individuos del histórico del backend.")
    parser.add_argument("--folder", type=Path, default=Path("."),
                        help=f"carpeta del proyecto donde está {HYBRID_DIRECTORY}")
    arguments = parser.parse_args()

    print("Leyendo el histórico del backend...")
    try:
        individuals = load_history(arguments.folder)
    except NoBackendData as error:
        sys.exit(str(error))

    from .app import launch
    launch(individuals)


if __name__ == "__main__":
    main()

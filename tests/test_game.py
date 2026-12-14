from pathlib import Path
import runpy


def test_game_suite():
    check_file = Path(__file__).with_name("game_checks.py")
    runpy.run_path(str(check_file), run_name="__main__")

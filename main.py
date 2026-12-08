"""Run the game: python main.py [--tag new|fan]"""
import argparse

from ui.app import App


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="optional cohort label stored in the log, e.g. new or fan")
    App(tag=ap.parse_args().tag).run()


if __name__ == "__main__":
    main()
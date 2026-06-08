import sys

from cf import CollaborativeFiltering, evaluate_random, method_help_text


def main():
    if len(sys.argv) == 1:
        print("Usage: python EvaluateCFRandom.py Method Size Repeats")
        print(method_help_text())
        return

    if len(sys.argv) != 4:
        print("Usage: python EvaluateCFRandom.py Method Size Repeats")
        print(method_help_text())
        return

    cf = CollaborativeFiltering()
    Method = sys.argv[1]
    Size = int(sys.argv[2])
    Repeats = int(sys.argv[3])
    evaluate_random(cf, Method, Size, Repeats)


if __name__ == "__main__":
    main()

import sys

from cf import CollaborativeFiltering, evaluate_list, method_help_text


def main():
    if len(sys.argv) == 1:
        print("Usage: python EvaluateCFList.py Method Filename")
        print(method_help_text())
        return

    if len(sys.argv) != 3:
        print("Usage: python EvaluateCFList.py Method Filename")
        print(method_help_text())
        return

    cf = CollaborativeFiltering()
    Method = sys.argv[1]
    Filename = sys.argv[2]
    evaluate_list(cf, Method, Filename)


if __name__ == "__main__":
    main()

try:
    import sys
    import fire
    from .RAGCLI import RAGCLI
except KeyboardInterrupt:
    print("\033c")
    print("Program stopped")
    sys.exit(130)


if __name__ == "__main__":
    try:
        fire.Fire(RAGCLI)
    except KeyboardInterrupt:
        print("\033c")
        print("\nProgram stopped")
        sys.exit(130)
    except ValueError as val_err:
        print(f"ERROR: {val_err}")
        sys.exit(1)
    except OSError as found_err:
        print(f"ERROR: {found_err}")
        sys.exit(2)

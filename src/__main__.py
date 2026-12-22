from pydantic import ValidationError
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
    except ValidationError as vali_err:
        for error in vali_err.errors():
            print(f"ERROR: '{error["input"]}' is not valid.")
        sys.exit(1)
    except ValueError as val_err:
        print(f"ERROR: {val_err}")
        sys.exit(2)
    except OSError as found_err:
        print(f"ERROR: {found_err}")
        sys.exit(3)
    except TypeError as ty_error:
        print(f"ERROR: {ty_error}")
        sys.exit(4)

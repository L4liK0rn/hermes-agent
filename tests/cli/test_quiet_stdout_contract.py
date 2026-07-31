"""Regression coverage for the machine-readable ``hermes chat -Q`` contract."""

import cli as cli_module


def test_quiet_run_suppresses_print_and_cprint_but_keeps_later_final(capsys):
    with cli_module._suppress_quiet_run_stdout():
        print("internal tool output")
        cli_module._cprint("┊ review diff\na/file → b/file")

    print("clean final response")

    captured = capsys.readouterr()
    assert captured.out == "clean final response\n"


def test_quiet_run_restores_stdout_after_exception(capsys):
    try:
        with cli_module._suppress_quiet_run_stdout():
            print("hidden before failure")
            raise RuntimeError("boom")
    except RuntimeError:
        pass

    cli_module._cprint("visible after failure")

    captured = capsys.readouterr()
    assert "hidden before failure" not in captured.out
    assert "visible after failure" in captured.out

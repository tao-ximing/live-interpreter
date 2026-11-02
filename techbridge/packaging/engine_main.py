"""Entry point of the packaged engine (engine.exe).

    engine.exe              the engine the app starts (techbridge.engine.server)
    engine.exe cli ARGS     the command-line tool (techbridge.cli; guide: techbridge/CLI.md)
"""
import sys

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "cli":
        from techbridge.cli import main as cli_main

        sys.exit(cli_main(sys.argv[2:]))
    from techbridge.engine.server import main

    main()

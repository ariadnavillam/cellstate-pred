"""noxfile.
Usage: uvx --python 3.12 nox
"""

import nox

locations = "src", "tests", "noxfile.py"


@nox.session(venv_backend="uv")
def tests(session: nox.Session) -> None:
    """
    Run the unit and regular tests.
    """
    session.run_install(
        "uv",
        "sync",
        "--dev",
        f"--python={session.virtualenv.location}",
        env={"UV_PROJECT_ENVIRONMENT": session.virtualenv.location},
    )
    session.run("pytest", *session.posargs)


@nox.session(venv_backend="uv")
def lint(session):
    args = session.posargs or locations
    session.install("flake8")
    session.run("flake8", *args)

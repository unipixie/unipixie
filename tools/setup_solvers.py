"""Install or verify the pinned sources for the two auxiliary solvers."""

import argparse
from pathlib import Path
import subprocess
import tempfile

THIRD_PARTY = Path(__file__).resolve().parents[1] / "third_party"
SOLVERS = {
    "lbs": ("CzzzzH/Vid2Sim", "8fbb26d7e16ca03b5322e490c7a8d422f70c2e57"),
    "spring": ("Colmar-zlicheng/Spring-Gaus", "23d0fd7749f1fd29c49de4058020d6542f8cb91e"),
}
SPRING_PATCH = THIRD_PARTY / "patches/spring-gaus.patch"


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def verify(solver, root):
    revision = SOLVERS[solver][1]
    if git(root, "rev-parse", "HEAD") != revision:
        raise RuntimeError(f"Expected {revision} in {root}")
    expected = set()
    if solver == "spring":
        git(root, "apply", "--reverse", "--check", SPRING_PATCH)
        expected = {line.split("\t")[-1] for line in git(root, "apply", "--numstat", SPRING_PATCH).splitlines()}
    if set(git(root, "diff", "--name-only", "HEAD").splitlines()) != expected:
        raise RuntimeError(f"Unexpected source changes in {root}")


def install(solver, destination):
    repo, revision = SOLVERS[solver]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "source"
        git(tmp, "clone", "--no-checkout", f"https://github.com/{repo}.git", root)
        git(root, "checkout", "--detach", revision)
        if solver == "spring":
            git(root, "submodule", "update", "--init", "--recursive")
            git(root, "apply", "--whitespace=error", SPRING_PATCH)
        verify(solver, root)
        root.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", choices=SOLVERS)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    root = args.destination or THIRD_PARTY / SOLVERS[args.solver][0].split("/")[-1]
    if args.verify_only or root.exists():
        verify(args.solver, root)
    else:
        install(args.solver, root)
    print(f"{args.solver} sources ready at {root.resolve()}")


if __name__ == "__main__":
    main()

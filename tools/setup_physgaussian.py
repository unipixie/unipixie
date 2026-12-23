"""Install or verify the PhysGaussian sources and build their CUDA extensions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REPO = "https://github.com/XPandora/PhysGaussian.git"
REVISION = "8339ed6aa2cd5d50e1001a254a3d95aea678a956"
PATCH = Path(__file__).resolve().parents[1] / "third_party/patches/physgaussian.patch"
PATCH_SHA256 = "ae44949cdd3cf0380039e95a459e4fddc36d2eae56ceca80fece6eb4a2a47b28"
MARKER = ".unipixie-compat.json"
EXTENSIONS = ("submodules/diff-gaussian-rasterization", "submodules/simple-knn")


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def verify(root: Path, patch: Path) -> None:
    """Check pinned Git revisions, the applied patch and the runtime marker."""
    if git(root, "rev-parse", "HEAD") != REVISION:
        raise RuntimeError(f"Expected PhysGaussian revision {REVISION} at {root}")
    gaussian = root / "gaussian-splatting"
    for parent, path in [(root, "gaussian-splatting"), *((gaussian, name) for name in EXTENSIONS)]:
        expected = git(parent, "rev-parse", f"HEAD:{path}")
        if git(parent / path, "rev-parse", "HEAD") != expected:
            raise RuntimeError(f"Incorrect submodule revision at {parent / path}")
    git(root, "apply", "--reverse", "--check", patch)
    if json.loads((root / MARKER).read_text()).get("compatibility_patch_sha256") != PATCH_SHA256:
        raise RuntimeError(f"Incorrect patch marker at {root}")


def install(destination: Path, patch: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "PhysGaussian"
        git(tmp, "clone", "--no-checkout", REPO, root)
        git(root, "checkout", "--detach", REVISION)
        git(root, "submodule", "update", "--init", "gaussian-splatting")
        git(root / "gaussian-splatting", "submodule", "update", "--init", "--recursive", *EXTENSIONS)
        git(root, "apply", "--whitespace=error", patch)
        (root / MARKER).write_text(json.dumps({"compatibility_patch_sha256": PATCH_SHA256}) + "\n")
        verify(root, patch)
        root.rename(destination)


def build(root: Path) -> None:
    """Build in place and verify the imports in a fresh interpreter."""
    gaussian = root / "gaussian-splatting"
    paths = [gaussian / name for name in EXTENSIONS]
    for path in paths:
        subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=path, check=True)
    probe = """
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

_, rasterizer_root, knn_root = sys.argv[1:]
sys.path[:0] = sys.argv[1:]
from diff_gaussian_rasterization import _C as rasterizer
from simple_knn import _C as knn

for module, root in ((rasterizer, rasterizer_root), (knn, knn_root)):
    binary = Path(module.__file__).resolve()
    if not binary.is_relative_to(root) or not binary.name.endswith(tuple(EXTENSION_SUFFIXES)):
        raise ImportError(f"Expected {module.__name__} under {root}, loaded {binary}")
"""
    subprocess.run([sys.executable, "-B", "-c", probe, gaussian, *paths], check=True, timeout=120)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path,
                        default=os.environ.get("UNIPIXIE_PHYSGAUSSIAN_ROOT", "third_party/PhysGaussian"))
    parser.add_argument("--patch", type=Path, default=PATCH)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify-only", action="store_true", help="Verify existing sources without building")
    action.add_argument("--build", action="store_true", help="Build and check both CUDA extensions")
    args = parser.parse_args()
    root, patch = args.destination.expanduser().resolve(), args.patch.expanduser().resolve()
    if hashlib.sha256(patch.read_bytes()).hexdigest() != PATCH_SHA256:
        parser.error(f"Incorrect PhysGaussian patch at {patch}")
    if args.verify_only or root.exists():
        verify(root, patch)
    else:
        install(root, patch)
    if args.build:
        build(root)
    print(f"PhysGaussian verified at {root}")


if __name__ == "__main__":
    main()

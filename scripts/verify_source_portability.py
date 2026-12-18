
"""Audit source dependencies and project portability."""

import ast
import re
import sys
import subprocess

from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.metadata import version


PROJECT_DIR = Path(__file__).resolve().parent.parent

SRC_DIR = PROJECT_DIR / "src"

SCRIPTS_DIR = PROJECT_DIR / "scripts"

REQUIREMENTS_PATH = PROJECT_DIR / "requirements.txt"


PACKAGE_MAPPING = {
    "sklearn": "scikit-learn",
    "imblearn": "imbalanced-learn",
    "PIL": "pillow",
}


# ==========================================================
# REQUIREMENTS AUDIT
# ==========================================================

def load_requirements():

    requirements = {}

    for line in REQUIREMENTS_PATH.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        line = line.strip()

        if not line or line.startswith("#"):

            continue

        if "==" not in line:

            raise ValueError(
                f"Unpinned requirement: {line}"
            )

        name, expected_version = line.split(
            "==", 1
        )

        requirements[name.strip().lower()] = (
            expected_version.strip()
        )

    return requirements


def verify_installed_versions(requirements):

    print("\nINSTALLED PACKAGE VERSION AUDIT")

    for package, expected in requirements.items():

        installed = version(package)

        assert installed == expected, (
            f"{package}: expected {expected}, "
            f"found {installed}"
        )

        print(
            f"PASS: {package}=={installed}"
        )


# ==========================================================
# IMPORT AUDIT
# ==========================================================

def collect_imports(files):

    imports = set()

    for path in files:

        tree = ast.parse(
            path.read_text(encoding="utf-8-sig")
        )

        for node in ast.walk(tree):

            if isinstance(node, ast.Import):

                for alias in node.names:

                    imports.add(
                        alias.name.split(".")[0]
                    )

            elif isinstance(node, ast.ImportFrom):

                if node.level == 0 and node.module:

                    imports.add(
                        node.module.split(".")[0]
                    )

    return imports


def verify_dependencies(files, requirements):

    print("\nEXTERNAL DEPENDENCY AUDIT")

    imports = collect_imports(files)

    internal_modules = {
        "src",
        "scripts",
    }

    external_imports = (
        imports
        - set(sys.stdlib_module_names)
        - internal_modules
    )

    missing_requirements = []

    for module in sorted(external_imports):

        package = PACKAGE_MAPPING.get(
            module,
            module,
        ).lower()

        installed = version(package)

        if package in requirements:

            print(
                f"PASS: {module} -> "
                f"{package}=={installed}"
            )

        else:

            missing_requirements.append(
                (package, installed)
            )

            print(
                f"REVIEW: {module} -> "
                f"{package}=={installed} "
                "not explicitly pinned."
            )

    return missing_requirements


# ==========================================================
# HARDCODED PATH AUDIT
# ==========================================================

def verify_absolute_paths(files):

    print("\nHARDCODED PATH AUDIT")

    findings = []

    windows_path = re.compile(
        r"^[A-Za-z]:[\\/]"
    )

    unix_path = re.compile(
        r"^/(?:home|Users|mnt|tmp|opt)/"
    )

    for path in files:

        tree = ast.parse(
            path.read_text(encoding="utf-8-sig")
        )

        for node in ast.walk(tree):

            if not isinstance(node, ast.Constant):

                continue

            if not isinstance(node.value, str):

                continue

            value = node.value.strip()

            if (
                windows_path.match(value)
                or unix_path.match(value)
                or (value.startswith("\\\\") and len(value) > 2)
            ):

                findings.append(
                    (
                        path.relative_to(PROJECT_DIR),
                        node.lineno,
                        value,
                    )
                )

    if findings:

        for path, line, value in findings:

            print(
                f"REVIEW: {path}:{line} | {value}"
            )

    else:

        print(
            "PASS: No matching hardcoded "
            "absolute path literals detected."
        )

    return findings


# ==========================================================
# WORKING DIRECTORY INDEPENDENCE
# ==========================================================

def verify_working_directory_independence():

    print("\nWORKING DIRECTORY INDEPENDENCE")

    with TemporaryDirectory() as temporary_dir:

        code = (
            "import sys; "
            f"sys.path.insert(0, {str(PROJECT_DIR)!r}); "
            "from src.config import PROJECT_DIR; "
            "print(PROJECT_DIR)"
        )

        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=temporary_dir,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )

        resolved_root = Path(
            completed.stdout.strip()
        ).resolve()

        assert resolved_root == PROJECT_DIR

    print(
        "PASS: Project root resolves correctly "
        "from a different working directory."
    )


# ==========================================================
# CLI VERIFICATION
# ==========================================================

def verify_cli_interfaces():

    print("\nCOMMAND-LINE INTERFACE AUDIT")

    modules = [
        "data_ingestion",
        "eda",
        "binary_classification",
        "multiclass_classification",
        "model_comparison",
        "model_optimization",
        "evaluation",
        "prediction",
    ]

    for module in modules:

        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                f"src.{module}",
                "--help",
            ],
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            timeout=120,
        )

        assert completed.returncode == 0, (
            f"CLI failed: {module}\n"
            f"{completed.stderr}"
        )

        assert "usage:" in completed.stdout.lower()

        print(
            f"PASS: src.{module} --help"
        )


# ==========================================================
# MAIN AUDIT
# ==========================================================

def main():

    print("=" * 65)
    print("SOURCE DEPENDENCY AND PORTABILITY AUDIT")
    print("=" * 65)

    print(f"Python version: {sys.version.split()[0]}")

    print(f"Python executable: {sys.executable}")

    source_files = sorted(
        SRC_DIR.glob("*.py")
    )

    script_files = sorted(
        SCRIPTS_DIR.glob("*.py")
    )

    files = source_files + script_files

    print(f"Source files: {len(source_files)}")

    print(f"Verification scripts: {len(script_files)}")

    requirements = load_requirements()

    verify_installed_versions(requirements)

    missing = verify_dependencies(
        files,
        requirements,
    )

    hardcoded_paths = verify_absolute_paths(
        files
    )

    verify_working_directory_independence()

    verify_cli_interfaces()

    print("\n" + "=" * 65)
    print("AUDIT SUMMARY")
    print("=" * 65)

    print(f"Python files audited: {len(files)}")

    print(
        f"Pinned dependencies verified: "
        f"{len(requirements)}"
    )

    print(
        f"Unpinned external dependencies: "
        f"{len(missing)}"
    )

    print(
        f"Hardcoded path findings: "
        f"{len(hardcoded_paths)}"
    )

    print("Working directory independence: PASS")

    print("CLI interfaces: 8/8")

    if missing:

        print("\nDEPENDENCIES REQUIRING REVIEW")

        for package, installed in missing:

            print(f"{package}=={installed}")

    if missing or hardcoded_paths:

        print(
            "\nAUDIT COMPLETED WITH REVIEW ITEMS."
        )

    else:

        print(
            "\nALL SOURCE PORTABILITY CHECKS PASSED."
        )


if __name__ == "__main__":

    main()

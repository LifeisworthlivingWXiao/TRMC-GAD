"""Regenerate paper assets, audit them, and compile using the installed local TeX toolchain."""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from uuid import uuid4

from scripts.audit_paper_numbers import ASSETS, PAPER, audit, build_registry
from scripts.evaluate_cp02 import sha256
from scripts.generate_paper_figures import generate
from src.utils.atomic_state import replace_atomic, write_json


def compile_manuscript():
    xelatex = shutil.which("xelatex")
    bibtex = shutil.which("bibtex")
    if not xelatex or not bibtex:
        raise FileNotFoundError("The manuscript requires local xelatex and bibtex")
    job = f"trmc_build_{uuid4().hex[:10]}"
    candidate = PAPER / f"{job}.pdf"
    log_path = ASSETS / "paper_build.log"
    tex = [xelatex, "-disable-installer", "-interaction=nonstopmode", "-halt-on-error",
           f"-jobname={job}", "main.tex"]
    try:
        with log_path.open("wb") as log:
            for command in (tex, [bibtex, job], tex, tex):
                subprocess.run(command, cwd=PAPER, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
        final = (PAPER / f"{job}.log").read_text(encoding="utf8", errors="replace")
        lower = final.lower()
        missing = re.search(r"(?im)^! (?:latex|package \S+) error:.*(?:file|graphic).*not found", final)
        undefined = re.search(r"(?im)^latex warning: (?:citation|reference).*undefined", final)
        if "undefined references" in lower or "undefined citations" in lower or missing or undefined:
            raise ValueError("Undefined citation, reference, or figure in final XeLaTeX pass")
        digest = sha256(candidate)
        target = PAPER / "main.pdf"
        if not replace_atomic(candidate, target, advisory=True):
            target = PAPER / f"main_with_ppt_framework_{digest[:8]}.pdf"
            replace_atomic(candidate, target)
        write_json(ASSETS / "compile_receipt.json", {
            "status": "PASS", "pdf": target.relative_to(PAPER.parent).as_posix(), "pdf_sha256": digest,
            "undefined_citations": 0, "missing_figures": 0, "engine": "XeLaTeX + BibTeX",
        })
        print(f"Compiled {target}", flush=True)
    finally:
        for suffix in (".aux", ".bbl", ".blg", ".log", ".out", ".pdf", ".xdv"):
            (PAPER / (job + suffix)).unlink(missing_ok=True)


def run(*, only_compile=False):
    if not only_compile:
        build_registry()
        generate()
    audit()
    compile_manuscript()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only-compile",action="store_true")
    run(only_compile=parser.parse_args().only_compile)

"""Evaluation.bat - every evaluation step behind one entry point.

    Evaluation.bat                    Evaluation Monitor (also started by Start.bat); options: --port --data --no-browser
    Evaluation.bat update             export + rmse: bring data/results up to date (also run by Batch.bat and the monitor)
    Evaluation.bat export             final IFC, CloudCompare mesh and pairs.csv per reconstruction -> data/results
    Evaluation.bat rmse [--all]       RQ1 reference table with ifc_cloud_compare (icc_cli) -> c2m/icc_subsets.csv
    Evaluation.bat c2m [folder]       own C2M engine (crops, c2m_results.csv, c2m_subsets.csv); --write-crops for the view
    Evaluation.bat view [--open]      offline 3D dashboard of the C2M crops
"""
from __future__ import annotations

import os
import sys

COMMANDS = ("monitor", "update", "export", "rmse", "c2m", "view")


def update(argv=()):
    """Results export, then the icc table for new pairs (skipped with a note if icc_cli is not installed)."""
    from . import icc
    from .results_export import main as export_main
    export_main([])
    if icc.default_icc() is None and "--icc" not in argv:
        print("icc_cli not found (set ICC_CLI or --icc): RQ1 table not updated.")
        return 0
    return icc.main(list(argv))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv and argv[0] in COMMANDS else "monitor"
    rest = argv[1:] if argv and argv[0] in COMMANDS else argv
    if argv and argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if cmd == "monitor":
        sys.argv = ["scanbim.monitor", *rest]
        from ..monitor.__main__ import main as monitor_main
        return monitor_main() or 0
    if cmd == "update":
        return update(rest)
    if cmd == "export":
        from .results_export import main as export_main
        return export_main(rest) or 0
    if cmd == "rmse":
        from .icc import main as icc_main
        return icc_main(rest)
    if cmd == "c2m":
        from .c2m_batch import main as c2m_main
        return c2m_main(rest)
    from .c2m_view import main as view_main
    return view_main(rest) or 0


if __name__ == "__main__":
    sys.exit(main())

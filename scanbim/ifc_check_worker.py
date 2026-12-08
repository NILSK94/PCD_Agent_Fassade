"""Child process for ifc_export.inspect_ifc(check=True): a native crash of the geometry kernel ends only this process."""
import json
import os
import sys


def main():
    os.environ["SCANBIM_IFC_CHECK_CHILD"] = "1"
    from .ifc_export import _inspect_ifc, _json_default
    job = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    _, report = _inspect_ifc(job["state"], meshes=job["meshes"], check=True, tolerance=job["tolerance"])
    sys.stdout.buffer.write(json.dumps(report, default=_json_default).encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

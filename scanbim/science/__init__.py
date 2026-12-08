"""Offline analysis, export and reporting of tracked and historical reconstruction runs.

Reads raw data only (scene journals, research capture, IFC, evaluator output) and
writes derived, human-readable artefacts. It never modifies raw data and is never
imported by the reconstruction runtime.
"""
ANALYSIS_VERSION = "1.0.0"

# Provenance classes used on every derived value
RECORDED = "recorded"            # written by the tracker/journal at run time
RECONSTRUCTED = "reconstructed"  # deterministically derived from recorded raw data
ANNOTATED = "annotated"          # from manual review annotations
ESTIMATED = "estimated"          # heuristic estimate, explicitly labelled
UNAVAILABLE = "unavailable"

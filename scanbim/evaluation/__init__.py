"""Independent, deterministic evaluation of reconstructed IFC models.

Runs offline, outside the agent's reconstruction environment. It reads IFC files,
the observed point cloud and (optionally) ground truth from a directory that the
agent never receives. Nothing here is imported by the reconstruction runtime.
"""
EVALUATOR_VERSION = "1.0.0"

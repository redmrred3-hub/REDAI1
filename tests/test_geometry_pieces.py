"""UV seams must not be mistaken for separate pieces of a model."""
import numpy as np
import trimesh

from engines.geometry.processor import MeshProcessingEngine as Engine


def _unwelded(mesh):
    """Every triangle gets its own vertices, as after UV unwrapping and reload."""
    verts = mesh.vertices[mesh.faces].reshape(-1, 3)
    faces = np.arange(len(verts)).reshape(-1, 3)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def test_seams_keep_the_whole_model():
    mesh = _unwelded(trimesh.creation.icosphere(3))
    assert len(Engine._face_components(mesh)) == 1
    assert len(Engine._remove_floaters(mesh).faces) == 1280


def test_real_floater_is_still_removed():
    speck = trimesh.Trimesh(vertices=[[5, 5, 5], [5.1, 5, 5], [5, 5.1, 5]], faces=[[0, 1, 2]])
    mesh = _unwelded(trimesh.util.concatenate([trimesh.creation.icosphere(3), speck]))
    assert len(Engine._remove_floaters(mesh).faces) == 1280

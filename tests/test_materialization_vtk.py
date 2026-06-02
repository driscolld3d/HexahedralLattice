import os
import tempfile
import unittest

import numpy as np

from FemObject import FemObject
from femUtil import _point_line_distance, compute_beam_end_radii, compute_wall_thickness
import vizUtil

try:
    import skfem  # noqa: F401
except ImportError:
    skfem = None

ALPHA = 0.5
FLOAT_TOL = 1e-4


def _edge_to_face_map(faces):
    edge_faces = {}
    for fi, face in enumerate(faces):
        m = len(face)
        for k in range(m):
            key = tuple(sorted((face[k], face[(k + 1) % m])))
            edge_faces.setdefault(key, []).append(fi)
    return edge_faces


def _materialized_face_inset_radius(f_obj, edge, endpoint_vidx):
    n_lattice = len(f_obj.latticeVerts)
    n_edges = len(f_obj.latticeEdges)
    edge_key = tuple(sorted(edge))
    va = f_obj.latticeVerts[edge[0]]
    vb = f_obj.latticeVerts[edge[1]]
    max_dist = 0.0

    for fi in _edge_to_face_map(f_obj.latticeFaces).get(edge_key, []):
        face = f_obj.latticeFaces[fi]
        corner_idx = np.where(face == endpoint_vidx)[0]
        if len(corner_idx) == 0:
            continue
        inset_idx = n_lattice + 2 * n_edges + 4 * fi + corner_idx[0]
        pt = f_obj.verts[inset_idx]
        max_dist = max(max_dist, _point_line_distance(pt, va, vb))

    return max_dist


@unittest.skipIf(skfem is None, 'skfem is required for materialization VTK tests')
class TestMaterializationVtk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f_beam = FemObject('data/cube.frc', True)
        cls.f_beam.computeCompliance(complianceOnly=True)
        cls.f_beam.materialize(ALPHA, False)

        cls.f_wall = FemObject('data/cube.frc', True)
        cls.f_wall.computeCompliance(complianceOnly=True)
        cls.f_wall.materialize(ALPHA, True)

    def test_lattice_state_captured(self):
        for f_obj in (self.f_beam, self.f_wall):
            self.assertTrue(hasattr(f_obj, 'latticeVerts'))
            self.assertTrue(hasattr(f_obj, 'latticeEdges'))
            self.assertTrue(hasattr(f_obj, 'vertexTaus'))
            self.assertEqual(len(f_obj.latticeVerts), len(f_obj.vertexTaus))

    def test_beam_end_radii_match_inset_geometry(self):
        end_radii = compute_beam_end_radii(
            self.f_beam.latticeVerts,
            self.f_beam.latticeEdges,
            self.f_beam.latticeFaces,
            self.f_beam.vertexTaus,
            self.f_beam.mTypeInit,
        )
        sample_edges = self.f_beam.latticeEdges[:: max(1, len(self.f_beam.latticeEdges) // 5)]
        for edge in sample_edges:
            ei_matches = np.where((self.f_beam.latticeEdges == edge).all(axis=1))[0]
            reversed_edge = len(ei_matches) == 0
            if reversed_edge:
                ei_matches = np.where((self.f_beam.latticeEdges == edge[::-1]).all(axis=1))[0]
            ei = ei_matches[0]
            for endpoint_idx, vidx in enumerate(edge):
                endpoint_slot = (1 - endpoint_idx) if reversed_edge else endpoint_idx
                expected = _materialized_face_inset_radius(self.f_beam, edge, vidx)
                if expected <= 0:
                    continue
                got = end_radii[ei, endpoint_slot]
                self.assertAlmostEqual(got, expected, places=3)

    def test_wall_thickness_positive_on_boundary(self):
        thickness = compute_wall_thickness(
            self.f_wall.latticeVerts,
            self.f_wall.latticeEdges,
            self.f_wall.latticeFaces,
            self.f_wall.vertexTaus,
            self.f_wall.mTypeInit,
            boundary_vert_mask=self.f_wall.latticeBoundaryVertMask,
        )
        boundary = thickness[self.f_wall.latticeBoundaryVertMask]
        self.assertTrue(np.all(boundary >= 0))
        self.assertGreater(boundary.max(), 0)

    @unittest.skipUnless(vizUtil.pyvista_available(), 'pyvista is required for VTK export tests')
    def test_export_materialization_vtk_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            beam_info = self.f_beam.exportMaterializationVtk(tag='beam_tau', out_dir=tmp, export_volume=True)
            wall_info = self.f_wall.exportMaterializationVtk(tag='wall_tau', out_dir=tmp, export_volume=True)
            self.assertIsNotNone(beam_info)
            self.assertIsNotNone(wall_info)

            import pyvista as pv

            beam_mesh = pv.read(beam_info['path'])
            wall_mesh = pv.read(wall_info['path'])
            volume_mesh = pv.read(beam_info['volume_path'])
            self.assertIn('beam_radius', beam_mesh.point_data)
            self.assertIn('wall_thickness', wall_mesh.point_data)
            self.assertGreater(wall_mesh.n_points, 0)
            self.assertEqual(beam_mesh.n_points, 2 * len(self.f_beam.latticeEdges))
            self.assertGreater(volume_mesh.n_cells, 0)
            self.assertIn('volume_path', wall_info)


if __name__ == '__main__':
    unittest.main()

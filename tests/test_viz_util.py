import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import vizUtil


class TestVizUtil(unittest.TestCase):
    @patch.object(vizUtil, 'viz_available', return_value=True)
    def test_edges_to_polydata(self, _mock_viz):
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        edges = np.array([[0, 1]], dtype=np.int64)
        mesh = vizUtil.edges_to_polydata(verts, edges)
        self.assertEqual(mesh.n_points, 2)
        self.assertEqual(mesh.n_lines, 1)

    @patch.object(vizUtil, 'viz_available', return_value=True)
    def test_register_edge_wireframe_adds_to_session(self, _mock_viz):
        vizUtil.reset_session()
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        edges = np.array([[0, 1]], dtype=np.int64)
        result = vizUtil.register_edge_wireframe('edges', verts, edges, radius=0.01)
        self.assertEqual(result, 'edges')
        self.assertEqual(len(vizUtil.get_session()._items), 1)

    @patch.object(vizUtil, 'viz_available', return_value=True)
    def test_register_vector_field_adds_to_session(self, _mock_viz):
        vizUtil.reset_session()
        origins = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        vectors = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
        result = vizUtil.register_vector_field('vectors', origins, vectors)
        self.assertEqual(result, 'vectors')
        self.assertEqual(len(vizUtil.get_session()._items), 1)

    @patch.object(vizUtil, 'viz_available', return_value=False)
    def test_helpers_skip_without_viz(self, _mock_viz):
        vizUtil.reset_session()
        verts = np.zeros((2, 3))
        edges = np.array([[0, 1]])
        self.assertIsNone(vizUtil.register_edge_wireframe('edges', verts, edges))
        self.assertIsNone(vizUtil.show_viz())

    @unittest.skipUnless(vizUtil.pyvista_available(), 'pyvista is required for VTK export tests')
    def test_save_edge_scalars_vtk(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'edges.vtk')
            verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float64)
            edges = np.array([[0, 1], [1, 2]], dtype=np.int64)
            scalars = np.array([0.0, 5.0, 10.0], dtype=np.float64)
            vizUtil.save_edge_scalars_vtk(verts, edges, scalars, path)
            self.assertGreater(os.path.getsize(path), 0)
            import pyvista as pv

            mesh = pv.read(path)
            self.assertIn('alignment_deg', mesh.point_data)

    @unittest.skipUnless(vizUtil.pyvista_available(), 'pyvista is required for VTK export tests')
    def test_save_hex_quality_vtk(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'hex.vtk')
            verts = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 1.0],
                    [1.0, 1.0, 1.0],
                    [0.0, 1.0, 1.0],
                ],
                dtype=np.float64,
            )
            cells = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int64)
            vizUtil.save_hex_quality_vtk(verts, cells, [0.5], path)
            self.assertGreater(os.path.getsize(path), 0)
            import pyvista as pv

            mesh = pv.read(path)
            self.assertIn('msj', mesh.cell_data)


    @unittest.skipUnless(vizUtil.pyvista_available(), 'pyvista is required for VTK export tests')
    def test_save_beam_vtk(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'beams.vtk')
            verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float64)
            edges = np.array([[0, 1], [1, 2]], dtype=np.int64)
            end_radii = np.array([[0.1, 0.2], [0.15, 0.25]], dtype=np.float64)
            taus = np.array([0.1, 0.2, 0.15], dtype=np.float64)
            vizUtil.save_beam_vtk(verts, edges, end_radii, path, vertex_taus=taus)
            self.assertGreater(os.path.getsize(path), 0)
            import pyvista as pv

            mesh = pv.read(path)
            self.assertIn('beam_radius', mesh.point_data)
            self.assertIn('tau', mesh.point_data)
            self.assertEqual(mesh.n_points, 2 * len(edges))
            radii = mesh['beam_radius']
            self.assertAlmostEqual(radii[1], 0.2)
            self.assertAlmostEqual(radii[2], 0.15)

    @unittest.skipUnless(vizUtil.pyvista_available(), 'pyvista is required for VTK export tests')
    def test_save_volume_vtk(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'volume.vtk')
            verts = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 1.0],
                    [1.0, 1.0, 1.0],
                    [0.0, 1.0, 1.0],
                ],
                dtype=np.float64,
            )
            cells = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int64)
            vizUtil.save_volume_vtk(verts, cells, path, n_dim=3)
            self.assertGreater(os.path.getsize(path), 0)
            import pyvista as pv

            mesh = pv.read(path)
            self.assertEqual(mesh.n_cells, 1)

    @unittest.skipUnless(vizUtil.pyvista_available(), 'pyvista is required for VTK export tests')
    def test_save_wall_surface_vtk(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'wall.vtk')
            verts = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 1.0],
                    [1.0, 1.0, 1.0],
                    [0.0, 1.0, 1.0],
                ],
                dtype=np.float64,
            )
            cells = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int64)
            thickness = np.full(8, 0.05, dtype=np.float64)
            vizUtil.save_wall_surface_vtk(verts, cells, thickness, path)
            self.assertGreater(os.path.getsize(path), 0)
            import pyvista as pv

            mesh = pv.read(path)
            self.assertIn('wall_thickness', mesh.point_data)
            self.assertGreater(mesh.n_points, 0)


if __name__ == '__main__':
    unittest.main()

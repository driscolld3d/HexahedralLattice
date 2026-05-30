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


if __name__ == '__main__':
    unittest.main()

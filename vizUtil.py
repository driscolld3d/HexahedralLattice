import logging
import os
import sys

import numpy as np

from drbutil import pad2Dto3D

try:
    import pyvista  # noqa: F401
except ImportError:
    pyvistaFound = False
else:
    pyvistaFound = True

try:
    from PySide6.QtWidgets import QApplication  # noqa: F401
    from pyvistaqt import QtInteractor  # noqa: F401
except ImportError:
    qtFound = False
else:
    qtFound = True

logger = logging.getLogger(__name__)

_session = None


def viz_available():
    return pyvistaFound and qtFound


def pyvista_available():
    return pyvistaFound


def _require_viz():
    if not viz_available():
        logger.warning('pyvista, pyvistaqt, and PySide6 are required for visualization')
        return False
    return True


def _radius_to_line_width(radius):
    if radius is None:
        return 2
    return max(1, int(radius * 5000))


def _radius_to_point_size(radius):
    if radius is None:
        return 8
    return max(4, int(radius * 5000))


def edges_to_polydata(verts, edges):
    import pyvista as pv

    verts = np.asarray(verts, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.int64)
    if len(edges) == 0:
        return pv.PolyData(verts)
    lines = np.hstack([np.full((len(edges), 1), 2, dtype=np.int64), edges]).ravel()
    return pv.PolyData(verts, lines=lines)


def faces_to_surface(verts, faces, scalars=None):
    import pyvista as pv

    verts = pad2Dto3D(verts) if verts.shape[1] == 2 else np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if faces.ndim == 2:
        faces = np.hstack([np.full((len(faces), 1), faces.shape[1]), faces]).ravel()
    mesh = pv.PolyData(verts, faces)
    if scalars is not None:
        mesh['scalars'] = scalars
    return mesh


def vector_segments(origins, vectors):
    import pyvista as pv

    origins = pad2Dto3D(origins) if np.asarray(origins).shape[1] == 2 else np.asarray(origins, dtype=np.float64)
    vectors = pad2Dto3D(vectors) if np.asarray(vectors).shape[1] == 2 else np.asarray(vectors, dtype=np.float64)
    n = len(origins)
    points = np.vstack([origins, origins + vectors])
    lines = np.hstack([[2, i, i + n] for i in range(n)]).astype(np.int64)
    return pv.PolyData(points, lines=lines)


def volume_mesh(verts, cells, cell_type):
    import pyvista as pv

    verts = np.asarray(verts, dtype=np.float64)
    cells = np.asarray(cells, dtype=np.int64)
    n_cells = len(cells)
    n_pts = cells.shape[1]
    vtk_cells = np.hstack([np.full((n_cells, 1), n_pts, dtype=np.int64), cells]).ravel()
    cell_types = np.full(n_cells, cell_type, dtype=np.uint8)
    return pv.UnstructuredGrid(vtk_cells, cell_types, verts)


class VizSession:
    def __init__(self):
        self._items = []

    def clear(self):
        self._items = []

    def add_mesh(self, mesh, **kwargs):
        self._items.append((mesh, kwargs))

    def show(self, title='Visualization', block=True):
        if not _require_viz() or not self._items:
            return None, None

        from PySide6.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget
        from pyvistaqt import QtInteractor

        app = QApplication.instance() or QApplication(sys.argv)
        window = QMainWindow()
        window.setWindowTitle(title)
        central = QWidget()
        layout = QVBoxLayout(central)
        window.setCentralWidget(central)
        plotter = QtInteractor(central)
        layout.addWidget(plotter.interactor, stretch=1)

        for mesh, kwargs in self._items:
            plotter.add_mesh(mesh, **kwargs)

        window.resize(1200, 900)
        window.show()
        if block:
            app.exec()
        return window, plotter


def get_session():
    global _session
    if _session is None:
        _session = VizSession()
    return _session


def reset_session():
    get_session().clear()


def register_edge_wireframe(name, verts, edges, radius=None, color=None, scalars=None, enabled=True):
    if not enabled or not _require_viz():
        return None

    mesh = edges_to_polydata(verts, edges)
    kwargs = {'name': name, 'color': color, 'line_width': _radius_to_line_width(radius)}
    if scalars is not None:
        mesh['scalars'] = scalars
        kwargs['scalars'] = 'scalars'
        kwargs['cmap'] = 'viridis'
    get_session().add_mesh(mesh, **kwargs)
    return name


def register_surface_mesh(name, verts, faces, scalars=None, enabled=True):
    if not enabled or not _require_viz():
        return None

    mesh = faces_to_surface(verts, faces, scalars=scalars)
    kwargs = {'name': name}
    if scalars is not None:
        kwargs['scalars'] = 'scalars'
        kwargs['cmap'] = 'viridis'
    get_session().add_mesh(mesh, **kwargs)
    return name


def register_point_markers(name, verts, scalars=None, radius=0.01, color=None, enabled=True):
    if not enabled or not _require_viz():
        return None

    import pyvista as pv

    verts = pad2Dto3D(verts) if np.asarray(verts).shape[1] == 2 else np.asarray(verts, dtype=np.float64)
    mesh = pv.PolyData(verts)
    kwargs = {
        'name': name,
        'color': color,
        'render_points_as_spheres': True,
        'point_size': _radius_to_point_size(radius),
    }
    if scalars is not None:
        mesh['scalars'] = scalars
        kwargs['scalars'] = 'scalars'
        kwargs['cmap'] = 'Set1'
    get_session().add_mesh(mesh, **kwargs)
    return name


def register_vector_field(
    name,
    origins,
    vectors,
    scalars=None,
    radius=0.005,
    length=1.0,
    color=None,
    enabled=True,
):
    if not enabled or not _require_viz():
        return None

    vectors = np.asarray(vectors, dtype=np.float64) * length
    mesh = vector_segments(origins, vectors)
    kwargs = {'name': name, 'color': color, 'line_width': _radius_to_line_width(radius)}
    if scalars is not None:
        scalars = np.asarray(scalars)
        if len(scalars) == len(origins):
            scalars = np.repeat(scalars, 2)
        mesh.point_data['scalars'] = scalars
        kwargs['scalars'] = 'scalars'
        kwargs['cmap'] = 'Set1'
    get_session().add_mesh(mesh, **kwargs)
    return name


def register_volume_mesh(name, verts, cells, cell_type, scalars=None, scalar_name='scalars', opacity=0.85, enabled=True):
    if not enabled or not _require_viz():
        return None

    mesh = volume_mesh(verts, cells, cell_type)
    kwargs = {'name': name, 'opacity': opacity, 'show_edges': True}
    if scalars is not None:
        mesh[scalar_name] = scalars
        kwargs['scalars'] = scalar_name
        kwargs['cmap'] = 'viridis'
    get_session().add_mesh(mesh, **kwargs)
    return name


def show_viz(title='Visualization', block=True, reset=True):
    if not viz_available():
        return None
    session = get_session()
    result = session.show(title=title, block=block)
    if reset:
        session.clear()
    return result


VTK_HEXAHEDRON = 12
# deal.II / skfem hex node order -> VTK/ParaView hexahedron order
HEX_ORDER_DG2VTK = np.array([0, 3, 6, 2, 1, 5, 7, 4], dtype=np.int64)


def save_vtk(mesh, file_path):
    if not pyvista_available():
        raise RuntimeError('pyvista is required for VTK export')
    os.makedirs(os.path.dirname(file_path) or '.', exist_ok=True)
    mesh.save(file_path)


def save_edge_scalars_vtk(verts, edges, point_scalars, path, scalar_name='alignment_deg'):
    mesh = edges_to_polydata(verts, edges)
    mesh[scalar_name] = np.asarray(point_scalars, dtype=np.float64)
    save_vtk(mesh, path)


def save_hex_quality_vtk(verts, cells, cell_scalars, path, scalar_name='msj'):
    mesh = volume_mesh(verts, cells, VTK_HEXAHEDRON)
    mesh.cell_data[scalar_name] = np.asarray(cell_scalars, dtype=np.float64)
    save_vtk(mesh, path)


def save_beam_vtk(verts, edges, end_radii, path, vertex_taus=None, scalar_name='beam_radius'):
    # ParaView: Tube filter with "Vary Radius By Scalar" on beam_radius.
    # Endpoints are duplicated per edge so each edge end keeps its own radius.
    import pyvista as pv

    verts = np.asarray(verts, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.int64)
    end_radii = np.asarray(end_radii, dtype=np.float64)
    n_edges = len(edges)
    points = np.zeros((2 * n_edges, verts.shape[1]), dtype=np.float64)
    beam_radius = np.zeros(2 * n_edges, dtype=np.float64)
    lines = np.zeros(3 * n_edges, dtype=np.int64)
    for ei, (i, j) in enumerate(edges):
        points[2 * ei] = verts[i]
        points[2 * ei + 1] = verts[j]
        beam_radius[2 * ei] = end_radii[ei, 0]
        beam_radius[2 * ei + 1] = end_radii[ei, 1]
        lines[3 * ei : 3 * ei + 3] = [2, 2 * ei, 2 * ei + 1]
    mesh = pv.PolyData(points, lines=lines)
    mesh[scalar_name] = beam_radius
    if vertex_taus is not None:
        vertex_taus = np.asarray(vertex_taus, dtype=np.float64)
        tau = np.zeros(2 * n_edges, dtype=np.float64)
        for ei, (i, j) in enumerate(edges):
            tau[2 * ei] = vertex_taus[i]
            tau[2 * ei + 1] = vertex_taus[j]
        mesh['tau'] = tau
    save_vtk(mesh, path)


def save_volume_vtk(verts, cells, path, n_dim=3, dg_node_order=False):
    if n_dim == 2:
        import pyvista as pv

        verts = pad2Dto3D(verts)
        cells = np.hstack([np.full((len(cells), 1), 4, dtype=np.int64), cells]).ravel()
        mesh = pv.PolyData(verts, cells)
    else:
        cells = np.asarray(cells, dtype=np.int64)
        if dg_node_order:
            cells = cells[:, HEX_ORDER_DG2VTK]
        mesh = volume_mesh(verts, cells, VTK_HEXAHEDRON)
    save_vtk(mesh, path)


def save_wall_surface_vtk(verts, hex_cells, lattice_thickness, path, scalar_name='wall_thickness', dg_node_order=False):
    from drbutil import hexOrderDg2BT
    from femUtil import extract_hex_boundary_faces

    verts = np.asarray(verts, dtype=np.float64)
    lattice_thickness = np.asarray(lattice_thickness, dtype=np.float64)
    hex_cells = np.asarray(hex_cells, dtype=np.int64)
    if dg_node_order:
        hex_cells = hexOrderDg2BT(hex_cells)
    boundary_quads = extract_hex_boundary_faces(hex_cells)
    if len(boundary_quads) == 0:
        raise ValueError('no boundary faces found on hex mesh')

    tris = []
    for quad in boundary_quads:
        tris.append([quad[0], quad[1], quad[2]])
        tris.append([quad[0], quad[2], quad[3]])

    mesh = faces_to_surface(verts, np.asarray(tris, dtype=np.int64))
    point_thickness = np.zeros(len(verts), dtype=np.float64)
    point_thickness[: len(lattice_thickness)] = lattice_thickness
    mesh[scalar_name] = point_thickness
    save_vtk(mesh, path)


def save_vector_field_vtk(origins, vectors, path, scalar_name='stress_component', component_scalars=None):
    vectors = np.asarray(vectors, dtype=np.float64)
    origins = pad2Dto3D(origins) if np.asarray(origins).shape[1] == 2 else np.asarray(origins, dtype=np.float64)
    vectors = pad2Dto3D(vectors) if vectors.shape[1] == 2 else vectors
    mesh = vector_segments(origins, vectors)
    scalars = component_scalars if component_scalars is not None else np.repeat(np.arange(len(origins)), 2)
    scalars = np.asarray(scalars)
    if len(scalars) == len(origins):
        scalars = np.repeat(scalars, 2)
    mesh.point_data[scalar_name] = scalars
    save_vtk(mesh, path)

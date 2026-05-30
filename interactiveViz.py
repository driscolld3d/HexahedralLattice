import logging
import sys

import numpy as np

from drbutil import (
    computeMinEulerAngles,
    facesToEdges,
    innerNxM,
    mat2Dto3D,
    pad2Dto3D,
    tetsToEdges,
)
from femUtil import cubeVerts, sixCubeFaces
import vizUtil
from vizUtil import edges_to_polydata, vector_segments


def viz_available():
    return vizUtil.viz_available()

logger = logging.getLogger(__name__)

if viz_available():
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QSlider, QVBoxLayout, QWidget
    from pyvistaqt import QtInteractor


def _require_interactive():
    if not viz_available():
        logger.warning('pyvista, pyvistaqt, and PySide6 are required for interactive visualization')
        return False
    return True


def _compute_bbox_verts(c_obj, c_verts):
    m = c_obj.MinitRot if c_obj.isRestored else np.eye(c_obj.nDim)
    if c_obj.nDim == 2:
        v_min = np.dot(c_verts[:, :-1], m.T).min(axis=0)
        v_max = np.dot(c_verts[:, :-1], m.T).max(axis=0)
        box_verts = (cubeVerts[:, :-1] / 2 + 0.5) * (v_max - v_min) + v_min
        box_verts = pad2Dto3D(np.dot(box_verts, m))
    else:
        v_min = np.dot(c_verts, m.T).min(axis=0)
        v_max = np.dot(c_verts, m.T).max(axis=0)
        box_verts = (cubeVerts / 2 + 0.5) * (v_max - v_min) + v_min
        box_verts = np.dot(box_verts, m)
    return box_verts


if viz_available():

    def _actor_mesh(actor):
        return actor.mapper.dataset

    class CubeVisualWindow(QMainWindow):
        def __init__(self, c_obj):
            super().__init__()
            self.c_obj = c_obj
            self.setWindowTitle('Cube optimization playback')

            central = QWidget()
            layout = QVBoxLayout(central)
            self.setCentralWidget(central)

            self.plotter = QtInteractor(central)
            layout.addWidget(self.plotter.interactor)

            self.slider_label = QLabel('Frame: 0')
            layout.addWidget(self.slider_label)

            self.slider = QSlider(Qt.Orientation.Horizontal)
            self.slider.setMinimum(0)
            self.slider.setMaximum(max(0, len(c_obj.cVertss) - 1))
            self.slider.valueChanged.connect(self._update_plot)
            layout.addWidget(self.slider)

            self.e_edges = facesToEdges(c_obj.ts) if c_obj.nDim == 2 else tetsToEdges(c_obj.ts)
            self._actors = {}
            self._update_plot(0)

        def _update_plot(self, frame_idx):
            import pyvista as pv

            p = min(len(self.c_obj.cVertss) - 1, frame_idx)
            self.slider_label.setText('Frame: %d' % p)

            c_verts = pad2Dto3D(self.c_obj.cVertss[p]) if self.c_obj.nDim == 2 else self.c_obj.cVertss[p]
            r_stress = innerNxM(
                innerNxM(innerNxM(self.c_obj.pStress, [self.c_obj.MinitRot]), self.c_obj.Rs[p]),
                [self.c_obj.MinitRot.T],
            )
            r_dirs = pad2Dto3D(np.vstack(r_stress)) if self.c_obj.nDim == 2 else np.vstack(r_stress)
            r_dirs *= self.c_obj.pStressE.reshape(-1, 1) ** 0.5

            heat_scals = (
                self.c_obj.ctss[p]
                if hasattr(self.c_obj, 'ctss')
                else computeMinEulerAngles(np.eye(3), r_stress)
            )
            box_verts = _compute_bbox_verts(self.c_obj, c_verts)

            init_verts = pad2Dto3D(self.c_obj.verts) if self.c_obj.nDim == 2 else self.c_obj.verts
            if not self._actors:
                self._actors['init'] = self.plotter.add_mesh(
                    edges_to_polydata(init_verts, self.e_edges),
                    color='white',
                    line_width=2,
                )
                self._actors['deformed'] = self.plotter.add_mesh(
                    edges_to_polydata(c_verts, self.e_edges),
                    color='black',
                    line_width=2,
                )
                self._actors['bbox'] = self.plotter.add_mesh(
                    edges_to_polydata(box_verts, facesToEdges(sixCubeFaces)),
                    color=(0.75, 0.75, 0.75),
                    line_width=1,
                )
                stress_origins = np.repeat(c_verts, self.c_obj.nDim, axis=0)
                self._actors['stress'] = self.plotter.add_mesh(
                    vector_segments(stress_origins, r_dirs),
                    line_width=2,
                )
                heat_mesh = pv.PolyData(c_verts)
                heat_mesh['scalars'] = heat_scals
                self._actors['heat'] = self.plotter.add_mesh(
                    heat_mesh,
                    render_points_as_spheres=True,
                    point_size=self.c_obj.sf * 5000,
                    cmap='viridis',
                    scalars='scalars',
                )
                if hasattr(self.c_obj, 'aIdxs'):
                    anchor_pts = c_verts[self.c_obj.aIdxs]
                    self._actors['anchors'] = self.plotter.add_mesh(
                        pv.PolyData(anchor_pts),
                        color='white',
                        render_points_as_spheres=True,
                        point_size=self.c_obj.sf * 4000,
                    )
                cntr = np.repeat([self.c_obj.centerInit], 3, axis=0)
                cntr = pad2Dto3D(cntr) if self.c_obj.nDim == 2 else cntr
                rot = mat2Dto3D(self.c_obj.MinitRot).T if self.c_obj.nDim == 2 else self.c_obj.MinitRot.T
                self._actors['axes'] = self.plotter.add_mesh(
                    vector_segments(cntr, rot),
                    line_width=3,
                )
            else:
                _actor_mesh(self._actors['deformed']).points = c_verts
                _actor_mesh(self._actors['bbox']).points = box_verts
                stress_origins = np.repeat(c_verts, self.c_obj.nDim, axis=0)
                stress_mesh = vector_segments(stress_origins, r_dirs)
                stress_actor_mesh = _actor_mesh(self._actors['stress'])
                stress_actor_mesh.points = stress_mesh.points
                stress_actor_mesh.lines = stress_mesh.lines
                heat_mesh = _actor_mesh(self._actors['heat'])
                heat_mesh.points = c_verts
                heat_mesh['scalars'] = heat_scals
                if hasattr(self.c_obj, 'aIdxs'):
                    _actor_mesh(self._actors['anchors']).points = c_verts[self.c_obj.aIdxs]

            self.plotter.render()


    class PadVisualWindow(QMainWindow):
        def __init__(self, p_obj):
            super().__init__()
            self.p_obj = p_obj
            self.setWindowTitle('Pad deformation playback')

            central = QWidget()
            layout = QVBoxLayout(central)
            self.setCentralWidget(central)

            self.plotter = QtInteractor(central)
            layout.addWidget(self.plotter.interactor)

            self.slider_label = QLabel('Frame: 0')
            layout.addWidget(self.slider_label)

            self.slider = QSlider(Qt.Orientation.Horizontal)
            self.slider.setMinimum(0)
            self.slider.setMaximum(max(0, len(p_obj.dVertss) - 1))
            self.slider.valueChanged.connect(self._update_plot)
            layout.addWidget(self.slider)

            self.e_edges = facesToEdges(p_obj.quads)
            self._actors = {}
            self._update_plot(0)

        def _update_plot(self, frame_idx):
            p = min(len(self.p_obj.dVertss) - 1, frame_idx)
            self.slider_label.setText('Frame: %d' % p)
            d_verts = self.p_obj.dVertss[p]

            if not self._actors:
                link_pts = np.vstack([self.p_obj.qVerts, self.p_obj.pVerts])
                link_edges = np.arange(len(self.p_obj.qVerts))
                link_edges = np.transpose([link_edges, link_edges + len(self.p_obj.qVerts)])
                self._actors['links'] = self.plotter.add_mesh(
                    edges_to_polydata(link_pts, link_edges),
                    color='cyan',
                    line_width=2,
                )
                self._actors['quad'] = self.plotter.add_mesh(
                    edges_to_polydata(self.p_obj.qVerts, self.e_edges),
                    color=(0.125, 0.5, 1.0),
                    line_width=3,
                )
                self._actors['proj'] = self.plotter.add_mesh(
                    edges_to_polydata(self.p_obj.pVerts, self.e_edges),
                    color='green',
                    line_width=3,
                )
                self._actors['deformed'] = self.plotter.add_mesh(
                    edges_to_polydata(d_verts, self.e_edges),
                    color='red',
                    line_width=4,
                )
            else:
                _actor_mesh(self._actors['deformed']).points = d_verts

            self.plotter.render()


def show_cube_visual(c_obj):
    if not _require_interactive():
        return

    app = QApplication.instance() or QApplication(sys.argv)
    window = CubeVisualWindow(c_obj)
    window.show()
    app.exec()


def show_pad_visual(p_obj):
    if not _require_interactive():
        return

    app = QApplication.instance() or QApplication(sys.argv)
    window = PadVisualWindow(p_obj)
    window.show()
    app.exec()

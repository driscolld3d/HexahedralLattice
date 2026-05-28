import os
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

_QT_MODULE_NAMES = ('PySide6', 'PySide6.QtCore', 'PySide6.QtWidgets', 'pyvistaqt')


class FakeMainWindow:
    def __init__(self, *args, **kwargs):
        pass

    def setWindowTitle(self, title):
        self._title = title

    def setCentralWidget(self, widget):
        self._central = widget


class FakeWidget:
    def __init__(self, *args, **kwargs):
        pass


class FakeLayout:
    def __init__(self, *args, **kwargs):
        pass

    def addWidget(self, *args, **kwargs):
        pass


def _install_qt_stubs():
    qt_core = MagicMock()
    qt_core.Qt = MagicMock(Orientation=MagicMock(Horizontal=1))
    sys.modules['PySide6'] = MagicMock()
    sys.modules['PySide6.QtCore'] = qt_core
    sys.modules['PySide6.QtWidgets'] = MagicMock(
        QApplication=MagicMock(instance=MagicMock(return_value=None)),
        QMainWindow=FakeMainWindow,
        QSlider=MagicMock,
        QVBoxLayout=FakeLayout,
        QWidget=FakeWidget,
        QLabel=MagicMock,
    )
    sys.modules['pyvistaqt'] = MagicMock(QtInteractor=MagicMock)


def _cleanup_qt_stubs():
    for name in _QT_MODULE_NAMES:
        sys.modules.pop(name, None)


def _import_interactive_viz():
    sys.modules.pop('interactiveViz', None)
    import interactiveViz

    return interactiveViz


class TestInteractiveViz(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

    def tearDown(self):
        _cleanup_qt_stubs()
        sys.modules.pop('interactiveViz', None)

    @patch('interactiveViz.vector_segments', side_effect=lambda origins, vectors: MagicMock())
    @patch('interactiveViz.edges_to_polydata', side_effect=lambda verts, edges: MagicMock())
    @patch('vizUtil.viz_available', return_value=True)
    def test_cube_visual_window_updates_slider(
        self,
        _mock_viz,
        _mock_edges_to_polydata,
        _mock_vector_segments,
    ):
        slider_label = MagicMock()
        slider_label.text.return_value = 'Frame: 0'
        slider = MagicMock()
        slider.valueChanged.connect = MagicMock()

        _install_qt_stubs()
        qt_widgets = sys.modules['PySide6.QtWidgets']
        qt_widgets.QLabel = MagicMock(return_value=slider_label)
        qt_widgets.QSlider = MagicMock(return_value=slider)

        plotter = MagicMock()
        plotter.interactor = MagicMock()
        plotter.add_mesh = MagicMock(side_effect=lambda *args, **kwargs: MagicMock())
        plotter.render = MagicMock()
        sys.modules['pyvistaqt'].QtInteractor = MagicMock(return_value=plotter)

        interactiveViz = _import_interactive_viz()
        CubeVisualWindow = interactiveViz.CubeVisualWindow

        class FakeCubeObject:
            nDim = 3
            nVerts = 2
            sf = 0.01
            isRestored = False
            MinitRot = np.eye(3)
            centerInit = np.zeros(3)
            pStressE = np.ones(6)
            verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
            ts = np.array([[0, 1, 2, 3]])
            cVertss = np.array([
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                [[0.1, 0.0, 0.0], [1.1, 0.0, 0.0]],
            ])
            pStress = np.repeat([np.eye(3)], 2, axis=0)
            Rs = [np.repeat([np.eye(3)], 2, axis=0)] * 2

        with patch('pyvista.PolyData', MagicMock()), patch.object(interactiveViz, 'computeMinEulerAngles', return_value=np.zeros(2)):
            window = CubeVisualWindow(FakeCubeObject())
            window._update_plot(1)

        slider_label.setText.assert_called_with('Frame: 1')
        self.assertIn('deformed', window._actors)

    @patch('vizUtil.viz_available', return_value=False)
    def test_show_cube_visual_requires_qt(self, _mock_viz):
        interactiveViz = _import_interactive_viz()

        class FakeCubeObject:
            cVertss = []

        interactiveViz.show_cube_visual(FakeCubeObject())


if __name__ == '__main__':
    unittest.main()

import json
import os
import unittest

import numpy as np

from CubeObject import ConfigParams, CubeObject
from FemObject import FemObject

try:
    import skfem  # noqa: F401
except ImportError:
    skfem = None

GOLDEN_PATH = os.path.join(os.path.dirname(__file__), 'data', 'cube_baseline.json')
FAST_CUBED = os.path.join('temp', 'cubeCubed.npz')
FAST_STATE = os.path.join('temp', 'cubeState.npz')
ALPHA = 0.5
COMPLIANCE_TOL = 0.005
METRIC_TOL = 1e-4


def _run_cube_pipeline(use_cache=True):
    cfgParams = ConfigParams.fromFile('data/cube.cfg')
    cfgParams.qualityOpt = False

    fInObj = FemObject('data/cube.frc', False)

    cObj = CubeObject(cfgParams)
    if use_cache and os.path.exists(FAST_CUBED) and os.path.exists(FAST_STATE):
        cObj.loadState()
    else:
        cObj.optimize()
        cObj.saveState()

    cObj.fillGrid()
    cObj.padHull()
    cObj.restoreInitShape()
    cObj.evalAlignment()
    SJs = cObj.evalScaledJacobians()
    cObj.exportCellsToMesh()

    fResObj = FemObject('data/cube.frc', True)
    vol_ratio = fResObj.volInit / fInObj.volInit
    c0_hex = fResObj.computeCompliance(complianceOnly=True)

    fResObj = FemObject('data/cube.frc', True)
    fResObj.computeCompliance(complianceOnly=True)
    fResObj.materialize(ALPHA, False)
    c_beam = fResObj.computeCompliance(complianceOnly=True)

    fResObj = FemObject('data/cube.frc', True)
    fResObj.computeCompliance(complianceOnly=True)
    fResObj.materialize(ALPHA, True)
    c_wall = fResObj.computeCompliance(complianceOnly=True)

    fResObj = FemObject('data/cube.frc', True)
    fResObj.computeCompliance(complianceOnly=True)
    fResObj.materializeOpti(ALPHA, False)
    c_beam_star = fResObj.computeCompliance(complianceOnly=True)

    fResObj = FemObject('data/cube.frc', True)
    fResObj.computeCompliance(complianceOnly=True)
    fResObj.materializeOpti(ALPHA, True)
    c_wall_star = fResObj.computeCompliance(complianceOnly=True)

    return {
        'nVerts': len(cObj.gVertz),
        'nCells': len(cObj.cells),
        'vol_ratio': vol_ratio,
        'compliance_beam_tau': c_beam / c0_hex,
        'compliance_wall_tau': c_wall / c0_hex,
        'compliance_beam_tau_star': c_beam_star / c0_hex,
        'compliance_wall_tau_star': c_wall_star / c0_hex,
        'msj_min': float(SJs.min()),
        'asj_mean': float(SJs.mean()),
        'alignment_mean_deg': float(np.rad2deg(cObj.gHeat).mean()),
    }


@unittest.skipIf(skfem is None, 'skfem is required for baseline regression tests')
class TestPaperBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(GOLDEN_PATH) as fh:
            cls.golden = json.load(fh)
        cls.metrics = _run_cube_pipeline()

    def test_mesh_counts(self):
        self.assertEqual(self.metrics['nVerts'], self.golden['nVerts'])
        self.assertEqual(self.metrics['nCells'], self.golden['nCells'])

    def test_volume_ratio(self):
        self.assertAlmostEqual(self.metrics['vol_ratio'], self.golden['vol_ratio'], delta=COMPLIANCE_TOL)

    def test_compliance_beam_tau(self):
        self.assertAlmostEqual(
            self.metrics['compliance_beam_tau'],
            self.golden['compliance_beam_tau'],
            delta=self.golden['compliance_beam_tau'] * COMPLIANCE_TOL,
        )

    def test_compliance_wall_tau(self):
        self.assertAlmostEqual(
            self.metrics['compliance_wall_tau'],
            self.golden['compliance_wall_tau'],
            delta=self.golden['compliance_wall_tau'] * COMPLIANCE_TOL,
        )

    def test_compliance_beam_tau_star(self):
        self.assertAlmostEqual(
            self.metrics['compliance_beam_tau_star'],
            self.golden['compliance_beam_tau_star'],
            delta=self.golden['compliance_beam_tau_star'] * COMPLIANCE_TOL,
        )

    def test_compliance_wall_tau_star(self):
        self.assertAlmostEqual(
            self.metrics['compliance_wall_tau_star'],
            self.golden['compliance_wall_tau_star'],
            delta=self.golden['compliance_wall_tau_star'] * COMPLIANCE_TOL,
        )

    def test_msj_min(self):
        self.assertAlmostEqual(self.metrics['msj_min'], self.golden['msj_min'], places=4)

    def test_asj_mean(self):
        self.assertAlmostEqual(self.metrics['asj_mean'], self.golden['asj_mean'], places=4)

    def test_alignment_sanity(self):
        self.assertTrue(np.isfinite(self.metrics['alignment_mean_deg']))
        self.assertGreater(self.metrics['msj_min'], 0.0)


if __name__ == '__main__':
    unittest.main()

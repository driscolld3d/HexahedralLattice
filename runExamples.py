import builtins

from drbutil import icdf
from CubeObject import ConfigParams, CubeObject
from FemObject import FemObject
from interactiveViz import show_cube_visual
from vizUtil import show_viz


if __name__ == '__main__':

    # volume fraction, default is 0.5
    alpha = 0.5

    # show intermediate results
    showResults = False

    # export headless VTK diagnostics (ParaView / PyVista)
    exportVtk = True

    # also export materialized solid volume meshes alongside beam/wall VTK
    exportMaterializedVolume = True

    # sweep alignStrength for cube validation (writes extra VTK + log lines)
    sweepAlignStrength = False

    # also evaluate materialized tri/tet inputs
    evalInput =  False

    # examples included in the paper
    # objNames = ['cube', 'femur', 'fertility', 'kitten', 'spot', 'venus']
    objNames = ['cube-highres']
    #objNames = ['JEB', 'buddhaDown', 'buddhaBack', 'buddhaBelly']

    # uncomment to compute only 2D examples (quicker)
    #objNames = ['spot2D', 'bunny2D', 'bar2D']

    res = [['object', 'type', 'method', 'nVerts', 'nCells', 'v/v0', 'c/c0', 'ASJ', 'MSJ']]
    vtkLog = []
    for objName in objNames:
        # setup input FEM object and apply loads
        fInObj = FemObject('data/%s.frc'%objName, False)
        c0 = fInObj.computeCompliance()
        res.append([objName, fInObj.mTypeInit, None, fInObj.nVerts, fInObj.nElems, 1, 1])

        # write stress file
        fInObj.exportToStress()

        # show applied forces
        if showResults:
            fInObj.showForces()

        # materialize input and evaluate
        if evalInput:
            fInObj.materialize(alpha, False)
            c1 = fInObj.computeCompliance(complianceOnly = True)
            res.append([objName, fInObj.mTypeInit+'_b', False, fInObj.nVerts, fInObj.nElems, fInObj.vol / fInObj.volInit, c1 / c0])

            if fInObj.nDim == 3:
                fInObj = FemObject('data/%s.frc'%objName, False)
                c0 = fInObj.computeCompliance()
                fInObj.materialize(alpha, True)
                c1 = fInObj.computeCompliance(complianceOnly = True)
                res.append([objName, fInObj.mTypeInit+'_w', False, fInObj.nVerts, fInObj.nElems, fInObj.vol / fInObj.volInit, c1 / c0])

        # setup cubification object and optimize
        cfgParams = ConfigParams.fromFile('data/%s.cfg'%objName)
        cObj = CubeObject(cfgParams)
        cObj.optimize()
        cObj.saveState()

        # show deformation
        if showResults:
            show_cube_visual(cObj)

        #cObj.loadState()
        cObj.fillGrid()
        cObj.padHull()
        cObj.restoreInitShape()

        if exportVtk or showResults:
            cObj.evalAlignment()
            cObj.evalScaledJacobians()
            baseline_gVertz = cObj.gVertz.copy()
            baseline_gVerts = cObj.gVerts.copy()
            if exportVtk:
                baseline = cObj.exportDiagnostics(tag='baseline')
                if baseline:
                    ln = 'VTK baseline (%s): MSJ min=%.6f mean=%.6f, alignment mean=%.2f deg' % (
                        objName, baseline['msj_min'], baseline['msj_mean'], baseline['alignment_mean_deg'],
                    )
                    print(ln)
                    vtkLog.append(ln)

            if cfgParams.qualityOpt and hasattr(cObj, 'optimizeElementQuality'):
                cObj.precomputeGridStress()
                cObj.optimizeElementQuality()
                cObj.evalAlignment()
                cObj.evalScaledJacobians()
                if exportVtk:
                    quality = cObj.exportDiagnostics(tag='qualityOpt')
                    if quality:
                        ln = 'VTK qualityOpt (%s, alignStrength=%.2f): MSJ min=%.6f mean=%.6f, alignment mean=%.2f deg, alignWeight mean=%.3f' % (
                            objName,
                            cfgParams.alignStrength,
                            quality['msj_min'],
                            quality['msj_mean'],
                            quality['alignment_mean_deg'],
                            quality['align_weight_mean'],
                        )
                        print(ln)
                        vtkLog.append(ln)

            if sweepAlignStrength and objName == 'cube':
                for alignStrength in [0.0, 0.5, 1.0]:
                    if alignStrength == cfgParams.alignStrength and cfgParams.qualityOpt:
                        continue
                    cObj.gVertz = baseline_gVertz.copy()
                    cObj.gVerts = baseline_gVerts.copy()
                    cfgParams.alignStrength = alignStrength
                    cObj.precomputeGridStress()
                    cObj.optimizeElementQuality()
                    cObj.evalAlignment()
                    cObj.evalScaledJacobians()
                    if exportVtk:
                        tag = 'qualityOpt_a%.0f' % (alignStrength * 100)
                        quality = cObj.exportDiagnostics(tag=tag)
                        if quality:
                            ln = 'VTK %s (alignStrength=%.2f): MSJ min=%.6f mean=%.6f, alignment mean=%.2f deg' % (
                                tag, alignStrength, quality['msj_min'], quality['msj_mean'], quality['alignment_mean_deg'],
                            )
                            print(ln)
                            vtkLog.append(ln)
                cObj.gVertz = baseline_gVertz.copy()
                cObj.gVerts = baseline_gVerts.copy()
                cfgParams.alignStrength = 0.5
                if cfgParams.qualityOpt:
                    cObj.precomputeGridStress()
                    cObj.optimizeElementQuality()
                    cObj.evalAlignment()
                    cObj.evalScaledJacobians()

        # show the optimized deformation
        if showResults:
            if not hasattr(cObj, 'gHeat'):
                cObj.evalAlignment()
            cObj.show(False, False)
            show_viz(title='Lattice results')

        # export result lattice
        cObj.exportCellsToMesh()

        # load the aligned structure as FEM input
        fResObj = FemObject('data/%s.frc'%objName, True)
        c1 = fResObj.computeCompliance(complianceOnly = True)
        SJs = fResObj.evalScaledJacobians(False)
        res.append([objName, fResObj.mTypeInit, None, len(cObj.gVerts), len(cObj.cells), fResObj.volInit / fInObj.volInit, c1 / c0, SJs.mean(), SJs.min()])

        # materialize with different modi
        for walled in [False] + [True] * (cObj.nDim == 3):
            for useOpti in [False, True]:
                fResObj = FemObject('data/%s.frc'%objName, True)
                c0 = fResObj.computeCompliance(complianceOnly = True)
                if useOpti:
                    weights = None if objName != 'spot2D' else icdf(fResObj.vmStress)**2 # experimental
                    fResObj.materializeOpti(alpha, walled, weights = weights)
                else:
                    fResObj.materialize(alpha, walled)
                c1 = fResObj.computeCompliance(complianceOnly = True)
                SJs = fResObj.evalScaledJacobians(False)
                mTag = 'w' if walled else 'b'
                res.append([objName, fResObj.mTypeInit + '_' + mTag, useOpti, fResObj.nVerts, fResObj.nElems, fResObj.vol / fResObj.volInit, c1 / c0, SJs.mean(), SJs.min()])
                if exportVtk:
                    methodTag = ('beam' if not walled else 'wall') + ('_taustar' if useOpti else '_tau')
                    vtk_info = fResObj.exportMaterializationVtk(
                        tag=methodTag,
                        out_dir='data/vtk/',
                        export_volume=exportMaterializedVolume,
                    )
                    if vtk_info:
                        if exportMaterializedVolume and 'volume_path' in vtk_info:
                            ln = 'VTK materialization volume (%s, %s): %s' % (
                                objName, methodTag, vtk_info['volume_path'],
                            )
                            print(ln)
                            vtkLog.append(ln)
                        if walled:
                            ln = 'VTK materialization (%s, %s): thickness min=%.6f mean=%.6f max=%.6f' % (
                                objName,
                                methodTag,
                                vtk_info['thickness_min'],
                                vtk_info['thickness_mean'],
                                vtk_info['thickness_max'],
                            )
                        else:
                            ln = 'VTK materialization (%s, %s): radius min=%.6f mean=%.6f max=%.6f' % (
                                objName,
                                methodTag,
                                vtk_info['radius_min'],
                                vtk_info['radius_mean'],
                                vtk_info['radius_max'],
                            )
                        print(ln)
                        vtkLog.append(ln)

    with open(builtins.logDir + 'examples.log', 'w') as fh:
        ln = ', '.join(['% 9s'%s for s in res[0]])
        print(ln)
        fh.write(ln+'\n')
        for r in res[1:]:
            method = ('tau' + '*' * r[2]) if r[2] is not None else ''
            ln = ', '.join(['% 9s'%s for s in [r[0], r[1], method]])
            ln += ', ' + ', '.join(['% 9d'%d for d in [r[3],r[4]]])
            ln += ', ' + ', '.join(['% 0.6f'%f for f in r[5:]])
            print(ln)
            fh.write(ln+'\n')
        if vtkLog:
            fh.write('\n')
            for ln in vtkLog:
                fh.write(ln + '\n')

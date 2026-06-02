import builtins
import configparser
import json
import os
import sys
from timeit import default_timer as time

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as spla

from drbutil import (
    Mr2D,
    Mr3D,
    cantorPiKV,
    cantorPiV,
    computeJacobians,
    computeMinEulerAngles,
    computeMinTransformation,
    computePrincipalStress,
    computeRotationAngles,
    cross,
    edgesIntersect2D,
    edgesToPath,
    edgesToPaths,
    faceToEdges,
    facesToEdges,
    filterForSingleEdges,
    flatten,
    hexOrderBT2Dg,
    hexaToEdges,
    hexaToFaces,
    hexasToEdges,
    hexasToFaces,
    icdf,
    inner1d,
    innerNxM,
    innerVxM,
    loadStressFile,
    mat2Dto3D,
    norm,
    normVec,
    orthogonalizeOrientations,
    outer2dWeighted,
    pad2Dto3D,
    pathToEdges,
    quadsToTris,
    reIndexIndices,
    ringNeighborElements,
    rotateAsToB,
    tetraToFaces,
    tetrasToFaces,
    tetsToEdges,
    tqdm,
    writeMeshFile,
    writeObjFile,
    writePlyFile,
)
from femUtil import (
    computeBarycentricWeights,
    computeOptiPoint,
    embreeFound,
    igl,
    lassoShrink,
    pypardisoFound,
    refineVertexEnergy,
    scoreQualityCandidate,
)
from PadObject import PadObject
from vizUtil import (
    pyvista_available,
    register_edge_wireframe,
    register_vector_field,
    save_hex_quality_vtk,
    save_vector_field_vtk,
    viz_available,
)

cubeVerts = builtins.cubeVerts
sixCubeFaces = builtins.sixCubeFaces
tmpDir = builtins.tmpDir


# quad and hex filter kernels
qKernels = [[1,-1,0,-1,1,0,0,0,0],
            [0,-1,1,0,1,-1,0,0,0],
            [0,0,0,-1,1,0,1,-1,0],
            [0,0,0,0,1,-1,0,-1,1]]
hKernels = [[0,1,0,0,-1,0,0,0,0,0,-1,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0],
            [0,0,0,1,-1,0,0,0,0,0,0,0,-1,1,0,0,0,0,0,0,0,0,0,0,0,0,0],
            [0,0,0,0,-1,1,0,0,0,0,0,0,0,1,-1,0,0,0,0,0,0,0,0,0,0,0,0],
            [0,0,0,0,-1,0,0,1,0,0,0,0,0,1,0,0,-1,0,0,0,0,0,0,0,0,0,0],
            [0,0,0,0,0,0,0,0,0,1,-1,0,-1,1,0,0,0,0,0,0,0,0,0,0,0,0,0],
            [0,0,0,0,0,0,0,0,0,0,-1,1,0,1,-1,0,0,0,0,0,0,0,0,0,0,0,0],
            [0,0,0,0,0,0,0,0,0,0,0,0,-1,1,0,1,-1,0,0,0,0,0,0,0,0,0,0],
            [0,0,0,0,0,0,0,0,0,0,0,0,0,1,-1,0,-1,1,0,0,0,0,0,0,0,0,0],
            [0,0,0,0,0,0,0,0,0,0,-1,0,0,1,0,0,0,0,0,1,0,0,-1,0,0,0,0],
            [0,0,0,0,0,0,0,0,0,0,0,0,-1,1,0,0,0,0,0,0,0,1,-1,0,0,0,0],
            [0,0,0,0,0,0,0,0,0,0,0,0,0,1,-1,0,0,0,0,0,0,0,-1,1,0,0,0],
            [0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,-1,0,0,0,0,0,-1,0,0,1,0],
            [1,-1,0,-1,-1,0,0,0,0,-1,-1,0,-1,1,0,0,0,0,0,0,0,0,0,0,0,0,0],
            [0,-1,1,0,-1,-1,0,0,0,0,-1,-1,0,1,-1,0,0,0,0,0,0,0,0,0,0,0,0],
            [0,0,0,-1,-1,0,1,-1,0,0,0,0,-1,1,0,-1,-1,0,0,0,0,0,0,0,0,0,0],
            [0,0,0,0,-1,-1,0,-1,1,0,0,0,0,1,-1,0,-1,-1,0,0,0,0,0,0,0,0,0],
            [0,0,0,0,0,0,0,0,0,-1,-1,0,-1,1,0,0,0,0,1,-1,0,-1,-1,0,0,0,0],
            [0,0,0,0,0,0,0,0,0,0,-1,-1,0,1,-1,0,0,0,0,-1,1,0,-1,-1,0,0,0],
            [0,0,0,0,0,0,0,0,0,0,0,0,-1,1,0,-1,-1,0,0,0,0,-1,-1,0,1,-1,0],
            [0,0,0,0,0,0,0,0,0,0,0,0,0,1,-1,0,-1,-1,0,0,0,0,-1,-1,0,-1,1]]
mKernels = {2: qKernels, 3: hKernels}


class ConfigParams:
    _SECTION = 'config'
    _REQUIRED = object()

    _FIELDS = (
        ('objName', str, _REQUIRED),
        ('pLambda', float, _REQUIRED),
        ('lambdaRamp', int, _REQUIRED),
        ('autoScale', bool, _REQUIRED),
        ('optiAlign', 'opti_align', _REQUIRED),
        ('useNormals', bool, _REQUIRED),
        ('stressWeighted', bool, _REQUIRED),
        ('useConstraints', bool, _REQUIRED),
        ('maxIters', int, _REQUIRED),
        ('stopDelta', float, _REQUIRED),
        ('gridRes', int, _REQUIRED),
        ('finalLayer', bool, _REQUIRED),
        ('useProjection', bool, _REQUIRED),
        ('useTransform', bool, _REQUIRED),
        ('hullTolerance', bool, _REQUIRED),
        ('hullSmoothing', 'hull_smoothing', _REQUIRED),
        ('qualityOpt', bool, False),
        ('alignStrength', float, 0.5),
        ('qualityTarget', float, None),
        ('qualityRefineIters', int, 20),
        ('regularityWeight', float, 0.25),
        ('alignStressWeighted', bool, True),
        ('alignStressPower', float, 0.5),
        ('alignSingularityReduction', bool, True),
        ('singularityRatio', float, 0.15),
        ('alignWeightMin', float, 0.0),
    )
    _FIELD_NAMES = [name for name, _, _ in _FIELDS]

    def __init__(self, autoSave=True, **kwargs):
        for name, kind, default in self._FIELDS:
            if name in kwargs:
                value = kwargs[name]
            elif default is self._REQUIRED:
                raise TypeError('Missing required config parameter: %s' % name)
            elif name == 'qualityTarget':
                hullSmoothing = kwargs.get('hullSmoothing')
                value = hullSmoothing if isinstance(hullSmoothing, float) else 0.35
            else:
                value = default
            setattr(self, name, value)

        self.objName = os.path.basename(self.objName).split('.')[0]
        self.fileName = 'data/%s.stress' % self.objName

        if self.lambdaRamp:
            self.lambdaFun = lambda i: (i / self.lambdaRamp if i < self.lambdaRamp else 1) * self.pLambda
        else:
            self.lambdaFun = lambda i: self.pLambda

        self.reset()
        if autoSave:
            self.save()

    @staticmethod
    def _make_parser():
        parser = configparser.ConfigParser(interpolation=None)
        parser.optionxform = str
        return parser

    @classmethod
    def _parse_value(cls, kind, raw):
        raw = raw.strip()
        if kind is bool:
            return raw.lower() in ('true', '1', 'yes')
        if kind is int:
            return int(float(raw))
        if kind is float:
            return float(raw)
        if kind is str:
            return raw
        if kind == 'opti_align':
            lower = raw.lower()
            if lower == 'false':
                return False
            if lower == 'true':
                return True
            return [float(x) for x in raw.split(',')]
        if kind == 'hull_smoothing':
            lower = raw.lower()
            if lower == 'false':
                return False
            if lower == 'true':
                return True
            return float(raw)
        raise ValueError('Unknown config field type: %s' % kind)

    @staticmethod
    def _format_value(value):
        if isinstance(value, bool):
            return str(value)
        if isinstance(value, list):
            return ','.join('%g' % x for x in value)
        return str(value)

    @classmethod
    def _values_from_parser(cls, parser):
        section = cls._SECTION
        kwargs = {
            name: cls._parse_value(kind, parser.get(section, name))
            for name, kind, default in cls._FIELDS
            if parser.has_option(section, name)
        }
        if 'qualityTarget' not in kwargs:
            hullSmoothing = kwargs.get('hullSmoothing')
            if hullSmoothing is not None:
                kwargs['qualityTarget'] = hullSmoothing if isinstance(hullSmoothing, float) else 0.35
        return kwargs

    @classmethod
    def fromFile(cls, fileName):
        parser = cls._make_parser()
        parser.read(fileName)
        if not parser.has_section(cls._SECTION):
            raise configparser.NoSectionError(cls._SECTION)
        return cls(autoSave=False, **cls._values_from_parser(parser))


    def reset(self):
        self.rhoInit = 1e-3
        self.abstol = 1e-5
        self.reltol = 1e-3
        self.mu = 10.0
        self.tao = 2.0
        self.maxIterADMM = 500

    def save(self):
        parser = self._make_parser()
        parser[self._SECTION] = {
            name: self._format_value(getattr(self, name))
            for name in self._FIELD_NAMES
        }
        with open('data/%s.cfg' % self.objName, 'w') as fh:
            parser.write(fh)


class CubeObject:
    
    def __init__(self, cfgParams):
        self.cfgParams = cfgParams

        if self.cfgParams.fileName.split('.')[-1] == 'stress':
            self.verts, self.ts, self.flxIdxs, forceVecs, self.fixIdxs, self.vmStress, self.pStress, self.pStressE, self.sMats = loadStressFile(self.cfgParams.fileName)
            self.aIdxs = np.concatenate([self.flxIdxs, self.fixIdxs])
            self.nDim = self.verts.shape[1]
        else:
            return

        if self.nDim == 2:
            self.edges = facesToEdges(self.ts, False)
            unq, inv, cnt = np.unique(cantorPiKV(self.edges), return_inverse = True, return_counts = True)
            self.boundaryEdgeMask = cnt[inv] == 1
            if self.cfgParams.useNormals:
                self.boundaryVertMask = np.zeros(len(self.verts), np.bool_)
                self.boundaryVertMask[np.unique(self.edges[self.boundaryEdgeMask].ravel())] = True
            
                boundaryEdges = self.edges[self.boundaryEdgeMask]
                boundaryLoop = edgesToPath(boundaryEdges)
                bEdges = np.transpose([boundaryLoop, np.roll(boundaryLoop, 1)])
                bEdgeVecs = self.verts[bEdges[:,1]] - self.verts[bEdges[:,0]]
                bVertDirs = np.dot(bEdgeVecs, Mr2D(-np.pi/2)) + np.dot(np.roll(bEdgeVecs, -1, axis=0), Mr2D(-np.pi/2))

                self.vNormals = np.zeros_like(self.verts)
                self.vNormals[boundaryLoop] = normVec(bVertDirs)

                self.pStress[self.aIdxs] = np.dstack([self.vNormals[self.aIdxs], np.dot(self.vNormals[self.aIdxs], Mr2D(np.pi/2))])
        else:
            self.tris = tetrasToFaces(self.ts)
            unq, inv, cnt = np.unique(cantorPiKV(self.tris), return_inverse = True, return_counts = True)
            self.boundaryTrisMask = cnt[inv] == 1
            if self.cfgParams.useNormals:
                if True: # default, normals only
                    self.vNormals = igl.per_vertex_normals(self.verts, self.tris[self.boundaryTrisMask])
                    m = np.bitwise_not(np.any(np.isnan(self.vNormals),axis=1))
                    aMask = np.zeros_like(m)
                    aMask[self.aIdxs] = True
                    for aIdx in self.aIdxs:
                        self.pStress[aIdx] = rotateAsToB(self.pStress[aIdx], self.vNormals[aIdx], self.pStress[aIdx,0])
                else:   # experimental, curvature tensor
                    ts = self.tris[self.boundaryTrisMask]
                    boundaryVertIdxs = np.unique(ts.ravel())
                    pc = igl.principal_curvature(self.verts[boundaryVertIdxs], reIndexIndices(ts))
                    allVertPc = np.zeros_like(self.pStress)
                    allVertPc[boundaryVertIdxs] = np.transpose(np.dstack([cross(pc[0], pc[1]), pc[0], pc[1]]), axes=(0,2,1))
                    self.pStress[self.aIdxs] = allVertPc[self.aIdxs]

        print("#v % 6d, #e % 6d"%(len(self.verts), len(self.ts)))

        self.isRestored = True

        # scale object
        self.BBinit = np.float32([self.verts.min(axis=0), self.verts.max(axis=0)])
        if self.cfgParams.autoScale:
            self.verts -= self.BBinit[0]
            self.verts /= max(self.BBinit[1]-self.BBinit[0])/2
            self.verts -= self.verts.max(axis=0)/2
            self.isRestored = False

        # orient object
        self.MinitRot = np.eye(self.nDim)
        if self.cfgParams.optiAlign:
            if type(self.cfgParams.optiAlign) is list:
                self.MinitRot = Mr2D(np.pi * self.cfgParams.optiAlign[0]) if self.nDim == 2 else Mr3D(np.pi * self.cfgParams.optiAlign[0], np.pi * self.cfgParams.optiAlign[1], np.pi * self.cfgParams.optiAlign[2])
            else:
                w = self.pStressE.sum(axis=1).reshape(-1,1,1) #* 0 + 1
                self.MinitRot = computePrincipalStress((self.sMats * w/w.sum()).sum(axis=0))[0]
                
            self.MinitRot = computeMinTransformation(self.MinitRot)
            
            self.verts = np.dot(self.verts, self.MinitRot.T)
            self.pStress = innerNxM(self.pStress, [self.MinitRot])
            self.isRestored = False

        self.sf = norm(self.verts.max(axis=0)-self.verts.min(axis=0)) / 1000
            
        self.cVerts = self.verts.copy()
        self.cVertss = [self.cVerts.copy()]

        self.ks = []

        self.energy = 0.0
        self.relativeDeltaV = sys.float_info.max
        self.tLocal = []
        self.tGlobal = []

        self.setupMatrices()
        self.Rs = [self.R.copy()]
    
        if self.cfgParams.useConstraints:
            cIdxs = self.aIdxs
            self.cRHS = np.zeros_like(self.verts)
            self.cRHS[cIdxs] = self.verts[cIdxs]
            E = sparse.dok_matrix((self.nVerts, self.nVerts), dtype=np.float64)
            E[cIdxs,cIdxs] = 1
            E = E.tocsc()
            M = (self.L.T @ self.L + E).tocsc()
        else:
            M = (self.L.T @ self.L).tocsc()

        # check sparseCond(M) and add eps * I
        c = 1e-12
        trys = 0
        print('Construct solver', M.shape)
        while not hasattr(self, 'solver'):
            try:
                Mplus = (M + sparse.eye(M.shape[0]).tocsc() * c) if trys else M                
                if pypardisoFound:
                    import pypardiso
                    self.solver = pypardiso.factorized(Mplus)
                else:
                    self.solver = spla.factorized(Mplus)
            except RuntimeError as e:
                if 'singular' in e.args[0]:
                    c *= 10
                    trys += 1
                    print('Desingularize trys:', trys)
        if trys:
            print('Mat singular fix: ', c, trys)
        else:
            print('SPLA solver done.')
            
    def setupMatrices(self):      
        self.L = igl.cotmatrix(np.float64(self.verts), self.ts)
        self.M = igl.massmatrix(self.verts, self.ts)
        self.vMass = self.M.diagonal()
        self.volumeInit = self.vMass.sum()
        self.centerInit = (self.verts.min(axis=0) + self.verts.max(axis=0))/2

        self.nVerts = len(self.verts)
        self.nNeighbors = self.L.getnnz(axis=0).max()-1

        nFan = 1 if self.nDim == 3 else 3
        self.nIdxs = np.ones((self.nVerts,2,self.nNeighbors*nFan),np.int32) * np.arange(self.nVerts)[...,None,None]
        self.nWeights = np.zeros_like(self.nIdxs[:,0], dtype=np.float32)
        self.Ralpha = np.ones((self.nVerts, self.nNeighbors*nFan)) / 2

        for idx, col in tqdm(enumerate(self.L), total = self.L.shape[0], ascii=True, desc='weights'):
            msk = col.indices != idx
            indices = col.indices[msk]
            values  = col.data[msk]
            self.nIdxs[idx,0,:len(indices)] = indices
            self.nWeights[idx,:len(indices)] = values

        self.Ralpha = self.Ralpha.reshape(self.nVerts, -1, 1, 1)

        self.R = np.repeat([np.eye(self.nDim, dtype = np.float32)], self.nVerts, axis=0)
        self.zAll = np.zeros((self.nVerts, self.nDim))
        self.uAll = np.zeros((self.nVerts, self.nDim))
        self.rhoAll = np.full(self.nVerts, self.cfgParams.rhoInit)

        self.zsAll = np.zeros((self.nVerts, self.nDim, self.nDim)) + self.pStress
        self.usAll = np.zeros((self.nVerts, self.nDim, self.nDim))
        self.rhosAll = np.full((self.nVerts, self.nDim), self.cfgParams.rhoInit)
        self.lambdasAll = np.ones_like(self.vMass) * self.cfgParams.pLambda
        
        self.energyVec = np.zeros(self.nVerts, dtype = np.float32)

        self.truHoods = (self.verts[self.nIdxs[:,0]] - self.verts[self.nIdxs[:,1]]) * self.nWeights[:,:,None]

    def optimize(self, printProgress = True):
        self.cVertss = list(self.cVertss)

        pStressE = self.pStressE[:,0] / self.pStressE[:,0].mean()
        w = pStressE ** 0.5
        w = np.ones_like(pStressE)
        w /= w.sum()
        stressWeights = icdf(self.vmStress)

        ctsStr = lambda cts: (', cts: ' + ', '.join(['%f']*4))%tuple([cts.min(), cts.max(), np.dot(w, cts), (cts < np.deg2rad(0.1)).sum()/self.nVerts])

        start = time()
        for i in range(abs(self.cfgParams.maxIters)):
            self.lambdasAll[:] = self.cfgParams.lambdaFun(i)

            if self.cfgParams.useNormals:
                self.lambdasAll[self.aIdxs] *= 5

            if not i:
                heatScals = computeRotationAngles(innerNxM(self.pStress, self.R)) if self.nDim == 2 else computeMinEulerAngles(np.eye(3), innerNxM(self.pStress, self.R))
                self.ctss = [heatScals]

            if self.cfgParams.stressWeighted:
                self.lambdasAll *= (1 + stressWeights ** 0.5)

            st = time()
            k = self.localStep()
            self.tLocal.append(time() - st)
        
            st = time()
            self.globalStep()
            self.tGlobal.append(time() - st)

            self.relativeDeltaV = np.max(np.abs(self.cVertss[-1] - self.cVertss[-2])) / np.max(np.abs(self.cVertss[-1] - self.verts))

            heatScals = computeRotationAngles(innerNxM(self.pStress, self.R)) if self.nDim == 2 else computeMinEulerAngles(np.eye(3), innerNxM(self.pStress, self.R))
            self.ctss.append(heatScals)

            if printProgress:
                if not i:
                    print("It:% 4s (%3d), E: %f, rDV: %f, tL: %f, tG: %f"%("X", k, self.energy, self.relativeDeltaV, self.tLocal[-1], self.tGlobal[-1]) + ctsStr(self.ctss[0]))
                print("It:% 4d (%3d), E: %f, rDV: %f, tL: %f, tG: %f"%(i, k, self.energy, self.relativeDeltaV, self.tLocal[-1], self.tGlobal[-1]) + ctsStr(self.ctss[-1]))
            if (self.cfgParams.maxIters > 0 and self.relativeDeltaV < self.cfgParams.stopDelta):
                break
            
        tL = sum(self.tLocal)
        tG = sum(self.tGlobal)
        tS = tL+tG
        print('Time (s, l, g): %f, %f, %f'%(tS, tL, tG))
        print('Time (s, l, g): %f, %f, %f'%(tS/tS, tL/tS, tG/tS))

        self.cVertss = np.float64(self.cVertss)

    def globalStep(self):
        R = self.Ralpha * np.take(self.R, self.nIdxs[:,0], axis=0) + (1-self.Ralpha) * np.take(self.R, self.nIdxs[:,1], axis=0)
        rhs = np.sum((R @ self.truHoods[...,None]).squeeze(), axis=1)

        self.cVerts = self.solver(self.L @ rhs + self.cRHS) if self.cfgParams.useConstraints else self.solver(self.L.T @ rhs)

        if not self.cfgParams.useConstraints:
            cVerts = self.cVerts - self.cVerts.min(axis=0)
            self.cMass = igl.massmatrix(self.cVerts, self.ts, 0).diagonal()
            cVerts *= (self.volumeInit / self.cMass.sum()) ** (1/self.nDim)
            self.cVerts = cVerts + (self.centerInit - cVerts.max(axis=0)/2)

        self.cVertss.append(self.cVerts.copy())

    def localStep(self):
        self.energyVec *= 0
        rotHoods = (self.cVerts[self.nIdxs[:,0]] - self.cVerts[self.nIdxs[:,1]])
        Ss = np.transpose(self.truHoods, axes=[0,2,1]) @ rotHoods

        msk = np.ones(len(Ss), np.bool_)

        zs = self.zsAll.copy()
        us = self.usAll.copy()
        ns = self.pStress.copy()
        rhos = self.rhosAll.copy()

        for k in range(self.cfgParams.maxIterADMM):
            S = Ss[msk] + outer2dWeighted(ns[msk], zs[msk] - us[msk], rhos[msk]) #/ self.nDim
            R = np.transpose(orthogonalizeOrientations(S), axes=[0,2,1])

            # z step
            zsOld = zs[msk] + 0
            Rn = innerNxM(ns[msk], R)
            zs[msk] = lassoShrink(Rn + us[msk], (self.lambdasAll[msk] * self.vMass[msk]).reshape(-1,1,1) / rhos[msk].reshape(-1,self.nDim,1))

            # u step
            us[msk] += Rn - zs[msk]
            rNorms = norm(zs[msk] - Rn)
            sNorms = norm(zs[msk] - zsOld) * rhos[msk]

            # rho setup
            rMsk = np.transpose([msk.copy()]*self.nDim)
            rMsk[msk] *= rNorms > self.cfgParams.mu * sNorms
            sMsk = np.transpose([msk.copy()]*self.nDim)
            sMsk[msk] *= np.bitwise_and(np.bitwise_not(rMsk[msk]), sNorms > self.cfgParams.mu * rNorms)
            rhos[rMsk] *= self.cfgParams.tao
            us[rMsk] /= self.cfgParams.tao
            rhos[sMsk] /= self.cfgParams.tao
            us[sMsk] *= self.cfgParams.tao

            # stopping
            epsPri = np.sqrt(2.0 * self.nDim) * self.cfgParams.abstol + self.cfgParams.reltol * np.max([norm(Rn).max(axis=1), norm(zs[msk]).max(axis=1)], axis=0)
            epsDual = np.sqrt(self.nDim) * self.cfgParams.abstol + self.cfgParams.reltol * norm(rhos[msk].reshape(-1,self.nDim,1) * us[msk]).max(axis=1)

            bMs = np.bitwise_and(rNorms < epsPri.reshape(-1,1), sNorms < epsDual.reshape(-1,1)).all(axis=1)
            bMsk = msk.copy()
            bMsk[msk] *= bMs
            if np.any(bMsk):
                self.zsAll[bMsk] = zs[bMsk].copy()
                self.usAll[bMsk] = us[bMsk].copy()
                self.rhosAll[bMsk] = rhos[bMsk].copy()
                self.R[bMsk] = R[bMs].copy()

                RdVminusDU = innerNxM(self.truHoods[bMsk], R[bMs]) - rotHoods[bMsk]
                self.energyVec[bMsk] = self.cfgParams.pLambda * self.vMass[bMsk] * np.sum(np.abs(Rn[bMs]), axis=2).max(axis=1)
                #self.energyVec[bMsk] = self.lambdasAll[bMsk] * self.vMass[bMsk] * np.sum(np.abs(Rn[bMs]), axis=2).max(axis=1)
                self.energyVec[bMsk] += (inner1d(RdVminusDU * self.nWeights[bMsk][...,None], RdVminusDU)**2).sum(axis=1) / 2

            msk *= np.bitwise_not(bMsk)
            if not msk.sum():
                break

        self.energy = np.sum(self.energyVec)
        self.Rs.append(self.R.copy())
        return k

    def fillGrid(self):
        print('Generating inner grid.')
        m = self.cfgParams.gridRes
        n = m + 1

        e = self.cVerts.max(axis=0) - self.cVerts.min(axis=0)
        ns = np.int32((e/e.min()) * n + 0.5)
        if self.nDim == 2:
            nx,ny = ns
            rx = np.linspace(0, 1, nx)
            ry = np.linspace(0, 1, ny)
            verts = np.transpose([np.tile(rx, ny), np.repeat(ry, nx)])
        else:
            nx,ny,nz = ns
            rx = np.linspace(0, 1, nx)
            ry = np.linspace(0, 1, ny)
            rz = np.linspace(0, 1, nz)
            verts = np.transpose([np.tile(rx, ny*nz), np.repeat(np.tile(ry, nz), nx), np.repeat(rz, nx*ny)])

        self.cDims = (e / ns)
        offset = self.cDims * self.cfgParams.finalLayer
        verts *= self.cVerts.max(axis=0) - self.cVerts.min(axis=0) - offset
        verts += self.cVerts.min(axis=0) + offset/2
        tVerts = self.cVerts[self.ts]

        innerOnly = (self.cVerts, self.tris[self.boundaryTrisMask]) if self.nDim == 3 else None
        bWeights, tIdxs = computeBarycentricWeights(verts, tVerts, self.nDim, innerOnly, self.cfgParams.hullTolerance * self.cDims.mean())

        if self.nDim == 2:
            vIdxs = lambda i: [i, i+1, i+1+nx, i+nx]
            ijs = np.vstack([[i,j] for j in range(ny-1) for i in range(nx-1)])
            cells = np.vstack([vIdxs(i+nx*j) for i,j in ijs])

            mx, my = nx-1, ny-1
            nIdxs = []
            for x in [-1,0,1]:
                for y in [-1,0,1]:
                    nIdxs.append(x + mx*y)
            self.cnIdxs = np.arange(len(cells)).reshape(-1,1) + np.tile(nIdxs, len(cells)).reshape(-1,len(nIdxs))
        else:
            vIdxs = lambda i: [i, i+1, i+1+nx, i+nx, i+nx*ny, i+1+nx*ny, i+1+nx+nx*ny, i+nx+nx*ny]
            ijks = np.vstack([[i,j,k] for k in range(nz-1) for j in range(ny-1) for i in range(nx-1)])
            cells = np.vstack([vIdxs(i+nx*j+nx*ny*k) for i,j,k in ijks])

            mx, my, mz = nx-1, ny-1, nz-1
            nIdxs = []
            for x in [-1,0,1]:
                for y in [-1,0,1]:
                    for z in [-1,0,1]:
                        nIdxs.append(x + mx*y + mx*my*z)
            self.cnIdxs = np.arange(len(cells)).reshape(-1,1) + np.tile(nIdxs, len(cells)).reshape(-1,len(nIdxs))

        cMsk = np.all(tIdxs[cells] > -1, axis=1)

        self.cMsk = cMsk.copy()
        print('nCells:', self.cMsk.sum(), len(cells))

        # filter hull intersects
        if self.nDim == 2:
            if not self.cfgParams.hullTolerance:
                hullEdges = self.cVerts[self.edges[self.boundaryEdgeMask]]
                for cIdx, (cM, cell) in enumerate(zip(cMsk, cells)):
                    if cM:
                        es = faceToEdges(cell)
                        for edge in faceToEdges(cell):
                            hMsk = edgesIntersect2D(hullEdges[:,0], hullEdges[:,1], verts[edge[0]], verts[edge[1]])
                            if hMsk.any():
                                cMsk[cIdx] = False
                                break
        else:
            if embreeFound and not self.cfgParams.hullTolerance:
                from femUtil import TriangleMesh, rtc, rtcs
                embreeDevice = rtc.EmbreeDevice()
                scene = rtcs.EmbreeScene(embreeDevice)
                mesh = TriangleMesh(scene, self.cVerts[self.tris[self.boundaryTrisMask]])
                for cIdx, (cM, cell) in enumerate(zip(cMsk, cells)):
                    if cM:
                        es = hexaToEdges(cell)
                        eDirs, eLens = normVec(verts[es[:,1]] - verts[es[:,0]], True)
                        dsts = scene.run(np.float32(verts)[es[:,0]], np.float32(eDirs), query='DISTANCE')
                        if any(dsts < eLens):
                            cMsk[cIdx] = False

        # filter kernels
        nStart = cMsk.sum()
        validNeighborMsk = np.bitwise_and(self.cnIdxs >= 0, self.cnIdxs < len(cells))
        i = 0
        for i in range(len(cells)):
            cMsks = cMsk[self.cnIdxs * validNeighborMsk] * validNeighborMsk
            orphanMsk = np.bitwise_and(np.sum(cMsks, axis=1) == 1, cMsks[:,(self.nDim**3)//2])
            if np.any(orphanMsk):
                cMsk[orphanMsk] = False
                continue
            
            cOrder = np.argsort(np.sum(cMsks,axis=1))
            for cIdx in cOrder:
                if cMsk[cIdx]:
                    msk = cMsk[self.cnIdxs[cIdx] * validNeighborMsk[cIdx]] * validNeighborMsk[cIdx]
                    dps = np.dot(mKernels[self.nDim], msk)
                    cMsk[cIdx] = np.all(dps != 2)
                    if not cMsk[cIdx]:
                        break
            else:
                break
        print('filtered:', nStart - cMsk.sum())

        print('nCells:', cMsk.sum(), len(cells))
        cells = cells[cMsk]
        usedVertIdxs = np.unique(cells.ravel())

        self.bWeights = bWeights[usedVertIdxs]
        self.gVertTIdxs = tIdxs[usedVertIdxs]
        self.gVerts = verts[usedVertIdxs]
        self.cells = reIndexIndices(cells) # flip lr?
        if self.nDim == 2:
            self.cells = self.cells[:,::-1]

        diffs = self.verts - self.cVerts
        ts = self.ts[self.gVertTIdxs]
        ds = diffs[ts]
        t = innerVxM(self.bWeights, np.transpose(ds,axes=[0,2,1]))
        self.gVertz = self.gVerts + t

        self.gInnerMask = np.ones(len(t), np.bool_)
        
    def computeHulls(self, cubed = False, updateHullIdxs = True):
        if self.nDim == 2:
            triHullEdges = filterForSingleEdges(facesToEdges(self.ts, False))
            tLoops = edgesToPaths(triHullEdges)
            qHullEdges = filterForSingleEdges(facesToEdges(self.cells, False))
            qLoops = edgesToPaths(qHullEdges)

            tVertIdxs = np.unique(flatten(tLoops))
            qVertIdxs = np.unique(flatten(qLoops))

            self.qLoops = qLoops

            if updateHullIdxs:
                if hasattr(self, 'hullElementHashs'):
                    self.innerHullElementHashs = self.hullElementHashs.copy()
                    self.innerHullVertIdxs = self.hullVertIdxs.copy()
                self.hullElementHashs = cantorPiV(qHullEdges)
                self.hullVertIdxs = qVertIdxs

            tVerts = self.cVerts[tVertIdxs] if cubed else self.verts[tVertIdxs]
            qVerts = self.gVerts[qVertIdxs] if cubed else self.gVertz[qVertIdxs]
            tEdges = reIndexIndices(np.vstack([pathToEdges(tLoop) for tLoop in tLoops]))
            qEdges = reIndexIndices(np.vstack([pathToEdges(qLoop) for qLoop in qLoops]))

            return tVerts, tEdges, qVerts, qEdges
        else:
            tVerts = self.cVerts if cubed else self.verts
            oTris = self.tris[self.boundaryTrisMask]
            tVerts = tVerts[np.unique(oTris.ravel())]
            tris = reIndexIndices(oTris)

            quads = hexasToFaces(self.cells)
            unq, inv, cnt = np.unique(cantorPiKV(quads), return_inverse = True, return_counts = True)
            boundaryQuadsMask = cnt[inv] == 1

            if updateHullIdxs:
                if hasattr(self, 'hullElementHashs'):
                    self.innerHullElementHashs = self.hullElementHashs.copy()
                    self.innerHullVertIdxs = self.hullVertIdxs.copy()
                self.hullElementHashs = cantorPiKV(quads[boundaryQuadsMask])
                self.hullVertIdxs = np.unique(quads[boundaryQuadsMask].ravel())

            qVerts = self.gVerts if cubed else self.gVertz
            self.oQuads = quads[boundaryQuadsMask]
            qVertIdxs = np.unique(self.oQuads.ravel())
            qVerts = qVerts[np.unique(self.oQuads.ravel())]
            quads = reIndexIndices(self.oQuads)

            return tVerts, tris, qVerts, quads

    def padHull(self):
        print('Padding hull.')
        if self.nDim == 2:
            tVerts, tEdges, qVerts, qEdges = self.computeHulls(self.cfgParams.useTransform)
            self.pVerts = PadObject.getDeformedVerts(tVerts, tEdges, qVerts, qEdges, 0.1, True)

            newCells = []
            qEs = np.vstack([pathToEdges(qLoop) for qLoop in self.qLoops])
            pEdges = qEdges + len(self.gVertz)
            for qe, pe in zip(qEs[:,::-1], pEdges):
                newCells.append(np.concatenate([qe, pe]))
        else:
            tVerts, tris, qVerts, quads = self.computeHulls(self.cfgParams.useTransform)
            self.pVerts = PadObject.getDeformedVerts(tVerts, tris, qVerts, quads[:,::-1], 0.1, self.cfgParams.useProjection)
            newHullVertIdxs = np.unique(quads.ravel()) + len(self.gVertz)

            newCells = []
            for oq, pq in zip(self.oQuads, quads):
                newCells.append(np.concatenate([oq[::-1], pq[::-1] + len(self.gVertz)]))

        self.cells = np.vstack([self.cells, newCells])
        bWeights, tIdxs = computeBarycentricWeights(self.pVerts, self.cVerts[self.ts], self.nDim)

        if self.cfgParams.hullTolerance:
            outMask = np.any(self.bWeights < 0, axis=1)

            if self.nDim == 2:
                self.gVerts[outMask] = self.cVerts[self.ts[self.gVertTIdxs[outMask]]].mean(axis=1)
                self.gVertz[outMask] = self.verts[self.ts[self.gVertTIdxs[outMask]]].mean(axis=1)
            else:               
                qNormals = igl.per_vertex_normals(self.pVerts, quadsToTris(np.vstack([quads[:,::-1], np.roll(quads[:,::-1], 1, axis=1)])))

                self.gVerts[self.hullVertIdxs]  = self.pVerts - qNormals * self.cDims.mean()/2
                self.bWeights[self.hullVertIdxs] = bWeights
                self.gVertTIdxs[self.hullVertIdxs] = tIdxs

                diffs = self.verts - self.cVerts
                ts = self.ts[self.gVertTIdxs]
                ds = diffs[ts]
                t = innerVxM(self.bWeights, np.transpose(ds,axes=[0,2,1]))
                self.gVertz = self.gVerts + t

        self.bWeights = np.vstack([self.bWeights, bWeights])
        self.gVertTIdxs = np.concatenate([self.gVertTIdxs, tIdxs])
        if self.cfgParams.useTransform:
            self.gVerts = np.vstack([self.gVerts, self.pVerts])
            diffs = self.verts - self.cVerts
            ds = diffs[self.ts[tIdxs]]
            t = innerVxM(bWeights, np.transpose(ds, axes=[0,2,1]))
            self.pVertz = self.pVerts + t
        else: # experimental
            self.gVerts = np.vstack([self.gVerts, qVerts])
            self.pVertz = self.pVerts
        self.gVertz = np.vstack([self.gVertz, self.pVertz])

        vms = self.vmStress[self.ts[self.gVertTIdxs]]
        self.vmStrezz = inner1d(self.bWeights, vms)

        self.gInnerMask = np.concatenate([self.gInnerMask, np.zeros(len(self.pVerts), np.bool_)])

        self.computeHulls()
        if self.cfgParams.hullSmoothing:
            self.smoothenHull()

    def smoothenHull(self):
        es = facesToEdges(self.cells) if self.nDim == 2 else hexasToEdges(self.cells)
        cells = self.cells if self.nDim == 2 else hexOrderBT2Dg(self.cells)
        target = 0.01 if type(self.cfgParams.hullSmoothing) is bool else self.cfgParams.hullSmoothing
        for k in range(30):
            SJs = computeJacobians(self.gVertz[cells], True)
            sjMask = SJs < target

            print('MSJ:', SJs.min(), sjMask.sum(), len(sjMask))
            if not np.any(sjMask):
                break

            vIdxs = cells[sjMask]
            vIdxz = np.unique(np.concatenate([es[np.any(es == vIdx, axis=1)].ravel() for vIdx in vIdxs]))

            newVertPozs = np.zeros((len(vIdxz), self.nDim), np.float32)
            newVertPoss = np.zeros((len(vIdxz), self.nDim), np.float32)
            for i, vIdx in enumerate(vIdxz):
                nIdxs = np.unique(es[np.any(es == vIdx, axis=1)].ravel())

                ws = [0.75, 0.25]
                if k >= 5 and vIdx in vIdxs:
                    optiPt = computeOptiPoint(vIdx, cells, self.gVertz)
                    if vIdx in self.hullVertIdxs:
                        ws = [0.5, 0.5]
                else:
                    optiPt = self.gVertz[nIdxs].mean(axis=0)
                newVertPozs[i] = np.dot(ws, [optiPt, self.gVertz[vIdx]])
                newVertPoss[i] = self.gVerts[nIdxs].mean(axis=0)

            self.gVertz[vIdxz] = newVertPozs
            self.gVerts[vIdxz] = newVertPoss

            tVerts, tElems, qVerts, qElems = self.computeHulls(False, updateHullIdxs=False)
            pVerts = PadObject.getDeformedVerts(tVerts, tElems, qVerts, qElems, 0.1, self.nDim < 3)

            hMsk = np.bool_([hvi in vIdxz for hvi in self.hullVertIdxs])
            self.gVertz[self.hullVertIdxs[hMsk]] = pVerts[hMsk]
        else:
            print('Untangling failed, MSJ:', SJs.min())

    def evalScaledJacobians(self):
        if not hasattr(self, 'cells'):
            print('object has no cells yet')
            return
        cells = self.cells if self.nDim == 2 else hexOrderBT2Dg(self.cells)
        self.SJs = computeJacobians(self.gVertz[cells], True)
        return self.SJs

    def precomputeGridStress(self):
        self.gStress = np.zeros((len(self.gVertz), self.nDim, self.nDim), np.float32)
        self.gStressE = np.zeros((len(self.gVertz), self.nDim), np.float32)

        sMats = (self.sMats[self.ts[self.gVertTIdxs]] * self.bWeights.reshape(-1, self.nDim + 1, 1, 1)).sum(axis=1)

        for gIdx in range(len(self.gVertz)):
            self.gStress[gIdx], self.gStressE[gIdx] = computePrincipalStress(sMats[gIdx])

        if not self.isRestored:
            self.gStress = innerNxM(self.gStress, [self.MinitRot])

        self.computeAlignWeights()

    def computeAlignWeights(self):
        cfg = self.cfgParams
        base = cfg.alignStrength
        nVerts = len(self.gVertz)

        if cfg.alignStressWeighted and hasattr(self, 'vmStrezz'):
            vm = self.vmStrezz.astype(np.float64)
            vm_max = vm.max()
            stressFactor = (vm / vm_max) ** cfg.alignStressPower if vm_max > 0 else np.ones(nVerts)
        else:
            stressFactor = np.ones(nVerts, np.float64)

        if cfg.alignSingularityReduction and hasattr(self, 'gStressE'):
            eps = 1e-12
            e1, e2 = self.gStressE[:, 0], self.gStressE[:, 1]
            sep12 = (e1 - e2) / (np.abs(e1) + eps)
            singularityFactor = np.clip(sep12 / cfg.singularityRatio, 0, 1)
            if self.nDim == 3:
                e3 = self.gStressE[:, 2]
                sep23 = (e2 - e3) / (np.abs(e1) + eps)
                singularityFactor *= np.clip(sep23 / cfg.singularityRatio, 0, 1)
        else:
            singularityFactor = np.ones(nVerts, np.float64)

        self.alignWeight = np.clip(
            base * stressFactor * singularityFactor,
            cfg.alignWeightMin,
            1.0,
        ).astype(np.float32)
        return self.alignWeight

    def _qualityCellsAndEdges(self):
        cells = self.cells if self.nDim == 2 else hexOrderBT2Dg(self.cells)
        gEdges = facesToEdges(self.cells) if self.nDim == 2 else hexasToEdges(self.cells)
        return cells, gEdges

    def _reprojectHullVertices(self, moved_vIdxs=None):
        if self.nDim == 2:
            tVerts, tElems, qVerts, qElems = self.computeHulls(False, updateHullIdxs=False)
        else:
            tVerts, tElems, qVerts, qElems = self.computeHulls(False, updateHullIdxs=False)
        pVerts = PadObject.getDeformedVerts(tVerts, tElems, qVerts, qElems, 0.1, self.nDim < 3)

        if moved_vIdxs is not None:
            moved_set = set(np.asarray(moved_vIdxs).ravel().tolist())
            hMsk = np.bool_([hvi in moved_set for hvi in self.hullVertIdxs])
        else:
            hMsk = np.ones(len(self.hullVertIdxs), np.bool_)

        self.gVertz[self.hullVertIdxs[hMsk]] = pVerts[hMsk]

    def _phase1Untangle(self, target, max_iters=30, align_weights=None, opti_after=2):
        cells, gEdges = self._qualityCellsAndEdges()
        if align_weights is None:
            align_weights = getattr(self, 'alignWeight', None)
        if align_weights is None:
            align_weights = np.zeros(len(self.gVertz), np.float32)

        SJs = computeJacobians(self.gVertz[cells], True)
        for k in range(max_iters):
            prev_min = float(SJs.min())
            if k > 0:
                SJs = computeJacobians(self.gVertz[cells], True)
                if abs(SJs.min() - prev_min) < 1e-4:
                    break
            sjMask = SJs < target
            print('Phase 1 iter %d: MSJ min=%.6f, below target: %d/%d' % (k, SJs.min(), sjMask.sum(), len(SJs)))
            if not np.any(sjMask):
                break

            vIdxz = np.unique(cells[sjMask].ravel())
            for vIdx in vIdxz:
                nEdges = gEdges[np.any(gEdges == vIdx, axis=1)]
                nIdxs = np.unique(nEdges[nEdges != vIdx])
                lap = self.gVertz[nIdxs].mean(axis=0)

                candidates = [lap, 0.75 * lap + 0.25 * self.gVertz[vIdx]]
                if k >= opti_after:
                    candidates.append(computeOptiPoint(vIdx, cells, self.gVertz))
                    if hasattr(self, 'gStress'):
                        edge_scale = norm(self.gVertz[nIdxs] - self.gVertz[vIdx]).mean()
                        if edge_scale > 0:
                            step = 0.05 * edge_scale
                            for d in range(self.nDim):
                                stress_dir = self.gStress[vIdx][d]
                                if norm(stress_dir) > 1e-12:
                                    direction = normVec(stress_dir)
                                    candidates.append(self.gVertz[vIdx] + step * direction)
                                    candidates.append(self.gVertz[vIdx] - step * direction)

                w = float(align_weights[vIdx])
                best_pos = self.gVertz[vIdx]
                best_score = -np.inf
                for cand in candidates:
                    score = scoreQualityCandidate(
                        vIdx,
                        cand,
                        cells,
                        self.gVertz,
                        self.gStress if hasattr(self, 'gStress') else np.zeros((len(self.gVertz), self.nDim, self.nDim)),
                        gEdges,
                        alignWeight=w,
                        regularityWeight=self.cfgParams.regularityWeight,
                    )
                    if score > best_score:
                        best_score = score
                        best_pos = cand

                self.gVertz[vIdx] = best_pos
                self.gVerts[vIdx] = self.gVerts[nIdxs].mean(axis=0)

            self._reprojectHullVertices(vIdxz)
        else:
            print('Phase 1: untangling incomplete, MSJ min=%.6f' % SJs.min())

        return SJs

    def _phase2Refine(self, target, refine_iters=20, margin=0.05):
        cells, gEdges = self._qualityCellsAndEdges()
        align_weights = getattr(self, 'alignWeight', None)
        if align_weights is None:
            align_weights = np.full(len(self.gVertz), self.cfgParams.alignStrength, np.float32)

        for sweep in range(refine_iters):
            SJs = computeJacobians(self.gVertz[cells], True)
            prev_min = float(SJs.min())
            badCells = SJs < (target + margin)
            if not np.any(badCells):
                print('Phase 2 sweep %d: all cells above target, stopping.' % sweep)
                break

            vIdxs = np.unique(cells[badCells].ravel())
            for vIdx in vIdxs:
                nCells = ringNeighborElements(cells, [vIdx])
                old_min = float(computeJacobians(self.gVertz[nCells], True).min())
                new_pos = refineVertexEnergy(
                    vIdx,
                    self.gVertz,
                    cells,
                    self.gStress if hasattr(self, 'gStress') else np.zeros((len(self.gVertz), self.nDim, self.nDim)),
                    gEdges,
                    alignWeight=float(align_weights[vIdx]),
                    regularityWeight=self.cfgParams.regularityWeight,
                )
                tVts = self.gVertz.copy()
                tVts[vIdx] = new_pos
                new_min = float(computeJacobians(tVts[nCells], True).min())
                if new_min >= max(old_min, target * 0.5):
                    self.gVertz[vIdx] = new_pos

            self._reprojectHullVertices(vIdxs)
            new_min = float(computeJacobians(self.gVertz[cells], True).min())
            print('Phase 2 sweep %d: MSJ min=%.6f' % (sweep, new_min))
            if abs(new_min - prev_min) < 1e-4:
                break

    def optimizeElementQuality(self):
        if not hasattr(self, 'gStress'):
            self.precomputeGridStress()
        elif not hasattr(self, 'alignWeight'):
            self.computeAlignWeights()

        target = self.cfgParams.qualityTarget
        print('Optimizing element quality (target MSJ=%.3f, alignStrength=%.2f).' % (target, self.cfgParams.alignStrength))
        self._phase1Untangle(target, max_iters=30, align_weights=self.alignWeight, opti_after=2)
        if self.cfgParams.qualityRefineIters > 0:
            self._phase2Refine(target, refine_iters=self.cfgParams.qualityRefineIters)

    def evalAlignment(self):
        self.precomputeGridStress()

        self.gHeat = np.zeros(len(self.gStress), np.float32)
        self.gNeighbors = []
        gEdges = facesToEdges(self.cells) if self.nDim == 2 else hexasToEdges(self.cells)

        for vIdx in range(len(self.gVertz)):
            nEdges = gEdges[np.any(gEdges == vIdx, axis=1)]
            self.gNeighbors.append(nEdges[nEdges != vIdx])
            nDirs = normVec(self.gVertz[self.gNeighbors[-1]] - self.gVertz[vIdx])

            self.gHeat[vIdx] = np.arccos(np.clip(np.abs(np.dot(self.gStress[vIdx], nDirs.T)), 0, 1).max(axis=0)).mean()

        gHeat = np.rad2deg(self.gHeat)
        for heat in [gHeat, gHeat[self.gInnerMask]]:
            vals = [heat.min(), heat.max(), heat.mean()] + [(heat < d).sum() / len(heat) for d in [1, 5, 10]]
            print('Ea: ' + ('%0.6f, ' * len(vals)) % tuple(vals))

    def exportDiagnostics(self, out_dir='data/vtk/', tag='baseline'):
        if not hasattr(self, 'cells'):
            print('object has no cells yet')
            return None

        if not hasattr(self, 'gHeat'):
            self.evalAlignment()
        elif not hasattr(self, 'gStress'):
            self.precomputeGridStress()
        elif not hasattr(self, 'alignWeight'):
            self.computeAlignWeights()

        if not hasattr(self, 'SJs'):
            self.evalScaledJacobians()

        if not pyvista_available():
            print('pyvista is required for VTK export')
            return None

        os.makedirs(out_dir, exist_ok=True)
        prefix = '%s%s_' % (self.cfgParams.objName, tag)
        gVerts = pad2Dto3D(self.gVertz) if self.nDim == 2 else self.gVertz
        lattice_edges = facesToEdges(self.cells) if self.nDim == 2 else hexasToEdges(self.cells)
        alignment_deg = np.rad2deg(self.gHeat)
        align_weight = getattr(self, 'alignWeight', np.full(len(self.gVertz), self.cfgParams.alignStrength))

        if pyvista_available():
            from vizUtil import edges_to_polydata, save_vtk

            align_mesh = edges_to_polydata(gVerts, lattice_edges)
            align_mesh['alignment_deg'] = alignment_deg.astype(np.float64)
            align_mesh['align_weight'] = align_weight.astype(np.float64)
            save_vtk(align_mesh, os.path.join(out_dir, prefix + 'lattice_alignment.vtk'))

        cells = self.cells if self.nDim == 2 else hexOrderBT2Dg(self.cells)
        save_hex_quality_vtk(
            gVerts,
            cells,
            self.SJs,
            os.path.join(out_dir, prefix + 'lattice_quality.vtk'),
        )

        stress_origins = np.repeat(gVerts, self.nDim, axis=0)
        stress_vecs = np.vstack(self.gStress)
        stress_vecs = pad2Dto3D(stress_vecs) if self.nDim == 2 else stress_vecs
        stress_components = np.tile(np.arange(self.nDim)[::-1], len(gVerts))
        save_vector_field_vtk(
            stress_origins,
            stress_vecs,
            os.path.join(out_dir, prefix + 'stress_field.vtk'),
            component_scalars=stress_components,
        )

        gHeat = alignment_deg
        metrics = {
            'nVerts': int(len(self.gVertz)),
            'nCells': int(len(self.cells)),
            'msj_min': float(self.SJs.min()),
            'msj_mean': float(self.SJs.mean()),
            'alignment_min_deg': float(gHeat.min()),
            'alignment_max_deg': float(gHeat.max()),
            'alignment_mean_deg': float(gHeat.mean()),
            'align_weight_min': float(align_weight.min()),
            'align_weight_mean': float(align_weight.mean()),
            'pct_verts_align_weight_lt_0p1': float((align_weight < 0.1).sum() / len(align_weight)),
            'pct_verts_lt_1deg': float((gHeat < 1).sum() / len(gHeat)),
            'pct_verts_lt_5deg': float((gHeat < 5).sum() / len(gHeat)),
            'pct_verts_lt_10deg': float((gHeat < 10).sum() / len(gHeat)),
        }
        metrics_path = os.path.join(out_dir, prefix + 'metrics.json')
        with open(metrics_path, 'w') as fh:
            json.dump(metrics, fh, indent=2)
        return metrics

    def show(self, cubed = True, withField = True):
        if not viz_available():
            print('PyVista, pyvistaqt, and PySide6 are required for visualization.')
            return

        es = facesToEdges(self.ts) if self.nDim == 2 else tetsToEdges(self.ts)

        verts = self.cVerts if cubed else self.verts
        verts = pad2Dto3D(verts) if self.nDim == 2 else verts
        col = (1, 1, 1) if cubed else (0, 0, 0)

        m = (mat2Dto3D(self.MinitRot) if self.nDim == 2 else self.MinitRot) if cubed else np.eye(3)
        vMin = np.dot(verts, m.T).min(axis=0)
        vMax = np.dot(verts, m.T).max(axis=0)
        vs = (cubeVerts / 2 + 0.5) * (vMax - vMin) + vMin
        vs = np.dot(vs, m)
        register_edge_wireframe(
            'bbox',
            vs,
            facesToEdges(sixCubeFaces),
            radius=self.sf * 0.5,
            color=(0.5, 0.5, 0.5),
        )

        register_edge_wireframe(
            'input_mesh',
            verts,
            es,
            radius=self.sf / 5,
            color=col,
        )

        if withField:
            stress_origins = np.repeat(verts, self.nDim, axis=0)
            pStress = np.vstack(innerNxM(self.pStress, self.R)) if cubed else self.pStress
            sDirs = np.vstack(pStress)
            stress_vecs = pad2Dto3D(sDirs) if self.nDim == 2 else sDirs
            stress_scals = np.tile(np.arange(self.nDim)[::-1], len(verts))
            register_vector_field(
                'principal_stress',
                stress_origins,
                stress_vecs,
                scalars=stress_scals,
                radius=self.sf * 0.5,
            )

        if hasattr(self, 'gVertz'):
            gVerts = pad2Dto3D(self.gVertz) if self.nDim == 2 else self.gVertz
            if not cubed and withField:
                stress_origins = np.repeat(gVerts, self.nDim, axis=0)
                sDirs = np.vstack(self.gStress)
                stress_vecs = pad2Dto3D(sDirs) if self.nDim == 2 else sDirs
                stress_scals = np.tile(np.arange(self.nDim), len(gVerts))
                register_vector_field(
                    'grid_stress',
                    stress_origins,
                    stress_vecs,
                    scalars=stress_scals,
                    radius=self.sf * 0.5,
                )

        if hasattr(self, 'cells'):
            mSJs = computeJacobians(self.gVertz[self.cells], True)
            self.gHeat[:] = 1
            for c, mSJ in zip(self.cells, mSJs):
                self.gHeat[c] = np.minimum(self.gHeat[c], mSJ)

            lattice_edges = facesToEdges(self.cells) if self.nDim == 2 else hexasToEdges(self.cells)
            gVerts = self.gVerts if cubed else self.gVertz
            gVerts = pad2Dto3D(gVerts) if self.nDim == 2 else gVerts
            register_edge_wireframe(
                'lattice',
                gVerts,
                lattice_edges,
                radius=self.sf,
                scalars=self.gHeat,
            )

    def restoreInitShape(self):
        if self.isRestored:
            print('Skip Restore')
            return
        print('Restore ...')

        queue = [self.verts, self.cVerts]
        if hasattr(self, 'pVerts'):
            queue += [self.pVerts, self.pVertz, self.gVerts, self.gVertz]
        elif hasattr(self, 'gVerts'):
            queue += [self.gVerts, self.gVertz]

        for verts in queue:
            verts[:] = np.dot(verts, self.MinitRot)
            verts *= (self.BBinit[1]-self.BBinit[0]).max()/2
            verts += self.BBinit.mean(axis=0)

        if len(self.cVertss) > 1:
            for cVerts in self.cVertss:
                cVerts[:] = np.dot(cVerts, self.MinitRot)
            self.cVertss *= (self.BBinit[1]-self.BBinit[0]).max()/2
            self.cVertss[:] += self.BBinit.mean(axis=0)

        self.pStress = innerNxM(self.pStress, [self.MinitRot.T])
        if hasattr(self, 'gOri'):
            self.gStress = innerNxM(self.gStress, [self.MinitRot.T])
            self.gOri = innerNxM(self.gOri, [self.MinitRot.T])

        self.sf = norm(self.verts.max(axis=0)-self.verts.min(axis=0)) / 1000
        self.isRestored = True

    def saveState(self):
        np.savez_compressed(tmpDir + '%s%s.npz'%(self.cfgParams.objName, 'Cubed'), cVerts = self.cVerts, R = self.R, isRestored = self.isRestored, protocol = 2)
        np.savez_compressed(tmpDir + '%s%s.npz'%(self.cfgParams.objName, 'State'), cVertss = self.cVertss, Rs = self.Rs, ctss = self.ctss, protocol = 2)

    def loadState(self, light = False):
        cubedName = tmpDir + '%s%s.npz'%(self.cfgParams.objName, 'Cubed')
        if os.path.exists(cubedName):
            fileIn = np.load(cubedName, allow_pickle=True, encoding = 'latin1')
            self.cVerts = fileIn['cVerts']
            self.R = fileIn['R']
            self.isRestored = fileIn['isRestored']
                           
        stateName = tmpDir + '%s%s.npz'%(self.cfgParams.objName, 'State')
        if not light and os.path.exists(stateName):
            fileIn = np.load(stateName, allow_pickle=True, encoding = 'latin1')
            self.cVertss = fileIn['cVertss']
            self.Rs = fileIn['Rs']
            self.ctss = fileIn['ctss']

    def exportHexasToObj(self, fileName = None, cubed = False):
        fileName = 'data/%sHexas.obj'%self.cfgParams.objName if fileName is None else fileName
        verts = []
        faces = []
        gVerts = self.gVerts if cubed else self.gVertz
        for i, cell in enumerate(self.cells):
            verts.append(gVerts[np.unique(cell.ravel())])
            faces.append(reIndexIndices(hexaToFaces(cell)) + i*8)
        writeObjFile(fileName, np.vstack(verts), np.vstack(faces))

    def exportHexasToPly(self, fileName = None, cubed = False):
        fileName = 'data/%s%sHexas.ply'%(self.cfgParams.objName, 'Cubed' if cubed else 'Res') if fileName is None else fileName
        verts = []
        cols = []
        faces = []
        gVerts = self.gVerts if cubed else self.gVertz
        
        for cIdx, cell in enumerate(self.cells):
            vIdxs = cell[np.argsort(cell)]
            verts.append(gVerts[vIdxs])
            cols.append(self.gHeat[vIdxs])
            faces.append(reIndexIndices(hexaToFaces(cell)) + cIdx * 8)
        writePlyFile(fileName, np.vstack(verts), np.vstack(faces)[:,::-1], verticesColors = np.transpose([np.concatenate(cols)]*3))

    def exportTetsToPly(self, fileName = None, cubed = False):
        fileName = 'data/%s%sTets.ply'%(self.cfgParams.objName, 'Cubed' if cubed else 'Init') if fileName is None else fileName
        vs = self.cVerts if cubed and hasattr(self, 'cVerts') else self.verts
        verts = []
        cols = []
        tris = []
        tTris = tetraToFaces(np.arange(4))
        cs = self.ctss[-1] if cubed else self.ctss[0]
        for tIdx, tet in enumerate(self.ts):
            verts.append(vs[tet])
            cols.append(cs[tet])
            tris.append(tTris + tIdx * 4)

        writePlyFile(fileName, np.vstack(verts), np.vstack(tris), verticesColors = np.transpose([np.concatenate(cols)]*3))

    def exportHullsToObj(self, fileName = None, cubed = False):
        fileNameTris = 'data/%sHullTris.obj'%self.cfgParams.objName if fileName is None else fileName
        fileNameQuads = 'data/%sHullQuads.obj'%self.cfgParams.objName if fileName is None else fileName

        tVerts, tris, qVerts, quads = self.computeHulls(cubed)
        writeObjFile(fileNameTris, tVerts, tris)
        writeObjFile(fileNameQuads, qVerts, quads)
            
    def exportCellsToMesh(self, fileName = None):
        fileName = 'data/%s%s'%(self.cfgParams.objName, '.ply' if self.nDim == 2 else '.mesh') if fileName is None else fileName

        if self.nDim == 2:
            writePlyFile(fileName, pad2Dto3D(self.gVertz), self.cells)
        else:
            writeMeshFile(fileName, self.gVertz, self.cells)
        if hasattr(self, 'vmStrezz'):
            np.savetxt(fileName.split('.')[0]+'.vms', self.vmStrezz)
        
if __name__ == "__main__":

    # create own config
    # cfgParams = ConfigParams(
    #     objName='femur',
    #     pLambda=2,
    #     lambdaRamp=100,
    #     autoScale=True,
    #     optiAlign=True,
    #     useNormals=True,
    #     stressWeighted=False,
    #     useConstraints=False,
    #     maxIters=1000,
    #     stopDelta=0.0001,
    #     gridRes=14,
    #     finalLayer=False,
    #     useProjection=False,
    #     useTransform=True,
    #     hullTolerance=False,
    #     hullSmoothing=True,
    # )

    # or load an existing one
    #cfgParams = ConfigParams.fromFile('data/bar2D.cfg')
    #cfgParams = ConfigParams.fromFile('data/bunny2D.cfg')
    #cfgParams = ConfigParams.fromFile('data/spot2D.cfg')
    
    #cfgParams = ConfigParams.fromFile('data/cube.cfg')
    cfgParams = ConfigParams.fromFile('data/femur.cfg')
    #cfgParams = ConfigParams.fromFile('data/fertility.cfg')
    #cfgParams = ConfigParams.fromFile('data/kitten.cfg')
    #cfgParams = ConfigParams.fromFile('data/spot.cfg')
    #cfgParams = ConfigParams.fromFile('data/venus.cfg')

    #cfgParams = ConfigParams.fromFile('data/JEB.cfg')    
    #cfgParams = ConfigParams.fromFile('data/buddhaDown.cfg')
    #cfgParams = ConfigParams.fromFile('data/buddhaBack.cfg')
    #cfgParams = ConfigParams.fromFile('data/buddhaBelly.cfg')

    # load the stress file
    cObj = CubeObject(cfgParams)

    # either
    if True: # compute field deformation and save it
        cObj.optimize()
        cObj.saveState()
    else: # or load it from previous run
        cObj.loadState()

    # compute inner grid and hull
    cObj.fillGrid()
    #cObj.exportHullsToObj()
    cObj.padHull()
    cObj.restoreInitShape()

    if pyvista_available():
        cObj.evalAlignment()
        cObj.evalScaledJacobians()
        cObj.exportDiagnostics(tag='baseline')

    if cfgParams.qualityOpt:
        cObj.precomputeGridStress()
        cObj.optimizeElementQuality()
        cObj.evalAlignment()
        cObj.evalScaledJacobians()
        if pyvista_available():
            cObj.exportDiagnostics(tag='qualityOpt')
    
    cObj.evalAlignment()
    SJs = cObj.evalScaledJacobians()
    print('#hv:\t%d, #he:\t%d'%(len(cObj.gVertz), len(cObj.cells)))
    print('SJs:', SJs.min(), SJs.max(), SJs.mean())

    # save results as mesh
    cObj.exportCellsToMesh()

    # show results
    cObj.show(True, False)

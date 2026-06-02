import os
from timeit import default_timer as time

import numpy as np

try:
    import skfem as fem
    from skfem.helpers import sym_grad
    from skfem.models.elasticity import lame_parameters, linear_stress
except ImportError:
    fem = None
    sym_grad = None
    lame_parameters = None
    linear_stress = None

from drbutil import (
    cantorPiKV,
    cantorPiO,
    cantorPiV,
    computeJacobians,
    computePrincipalStress,
    computeTetraVolumes,
    computeTriangleAreas,
    facesToEdges,
    facesToTris,
    flatten,
    hexOrderDg2BT,
    hexaToTetras,
    hexasToEdges,
    hexasToFaces,
    icdf,
    loadObjFile,
    loadPlyFile,
    loadStressFile,
    norm,
    pad2Dto3D,
    simpleDets,
    simpleSign,
    tetrasToFaces,
    tetsToEdges,
    tqdm,
    writeMeshFile,
    writeObjFile,
    writeStressFile,
)
import vizUtil
import femUtil

# FEM constants
youngs_modulus = 1000.0
poisson_ratio = 0.3

pLambda, pMu = lame_parameters(youngs_modulus, poisson_ratio)
C = linear_stress(pLambda, pMu)

class FemObject:

    def __init__(self, inputFile = None, loadResult = False):
        if inputFile is None:
            return

        self.materialized = False

        self.inputFile = inputFile

        self.fixFuns = []
        self.flxFuns = []
        self.frcVecs = []

        self.funData = []

        if '.stress' in inputFile:
            self.fromStressFile(inputFile)
            return
        
        with open(self.inputFile, 'r') as fh:
            for line in fh.readlines():
                line = line.strip().split(' ')
                if '#' in line:
                    continue
                
                if line[0] == 'file':
                    self.meshFile = os.path.dirname(self.inputFile) + '/' + line[1]
                    continue
                if line[0] == 'type':
                    self.mType = line[1]
                    continue
                    
                if line[1] == 'd':
                    d = int(line[2])
                    
                    if '-' in line[2]:
                        fData = (-d, float(line[-1]))
                        f = lambda vs, fIdx, tol = femUtil.eps: vs[:,self.funData[fIdx][0]] <= (self.funData[fIdx][1] + tol)
                    else:
                        fData = (d, float(line[-1]))
                        f = lambda vs, fIdx, tol = femUtil.eps: vs[:,self.funData[fIdx][0]] >= (self.funData[fIdx][1] - tol)
                        
                elif line[1] == 'r':
                    fData = (np.float32(line[2:-1]), float(line[-1]))
                    f = lambda vs, fIdx, tol = femUtil.eps: norm(vs - self.funData[fIdx][0]) < self.funData[fIdx][1] + tol
    
                if line[0] == 'fix':
                    self.fixFuns.append(f)
                    self.funData.append(fData)
                elif line[0] == 'flx':
                    self.flxFuns.append(f)
                    self.funData.append(fData)
                elif line[0] == 'vec':
                    self.frcVecs.append(np.float32(line[1:]))
            self.frcVecs = np.float32(self.frcVecs)

        self.nDim = 2 if self.mType in ['tri', 'quad'] else 3

        if loadResult:
            if self.nDim == 2:
                self.meshFile = self.inputFile.replace('.frc', '.ply')
                self.mType = 'quad'
            if self.nDim == 3:
                self.meshFile = self.inputFile.replace('.frc', '.mesh')
                self.mType = 'hex'
            if not os.path.exists(self.meshFile):
                print('Result does not yet exist.')

            vmsPath = self.meshFile.split('.')[0] + '.vms'
            if os.path.exists(self.meshFile.split('.')[0] + '.vms'):
                self.vmStress = np.loadtxt(vmsPath)           
                
        self.mTypeInit = self.mType
        if self.mType in ['tri', 'quad']:
            if '.obj' in self.meshFile:
                vs, self.ts = loadObjFile(self.meshFile)
            else:
                vs, self.ts = loadPlyFile(self.meshFile)
            self.verts = vs[:,:-1]
            if self.mType == 'tri':
                self.meshInit = fem.MeshTri(self.verts.T, self.ts.T)
                self.eType = fem.ElementTriP1()
            elif self.mType == 'quad':
                self.meshInit = fem.MeshQuad(self.verts.T, self.ts.T)
                self.eType = fem.ElementQuad1()
        elif self.mType == 'tet':
            self.meshInit = fem.MeshTet.load(self.meshFile)
            self.eType = fem.ElementTetP1()
        elif self.mType == 'hex':
            self.meshInit = fem.MeshHex.load(self.meshFile)
            self.eType = fem.ElementHex1()           

        self.setupFEM()

    def fromStressFile(self, filePath):
        self.verts, self.ts, self.vIdxsFlx, self.forceVecs, self.vIdxsFix, self.vmStress, self.pStress, self.pStressE, self.sMats = loadStressFile(filePath)
        self.nDim = self.verts.shape[1]
        
        if self.nDim == 2:
            if self.ts.shape[1] == 3:
                self.mType = 'tri'
                self.meshInit = fem.MeshTri(self.verts.T, self.ts.T)
                self.eType = fem.ElementTriP1()
            else:
                self.mType = 'quad'
                self.meshInit = fem.MeshQuad(self.verts.T, self.ts.T)
                self.eType = fem.ElementQuad1()
        else:
            if self.ts.shape[1] == 4:
                self.mType = 'tet'
                self.meshInit = fem.MeshTet(self.verts.T, self.ts.T)
                self.eType = fem.ElementTetP1()
            else:
                self.mType = 'hex'
                self.meshInit = fem.MeshHex(self.verts.T, self.ts.T)
                self.eType = fem.ElementHex1()

        self.mTypeInit = self.mType
        self.setupFEM()

        fVecs = np.zeros((self.nVerts, self.nDim), np.float32)
        fVecs[self.vIdxsFlx] = self.forceVecs
        self.f = fVecs.ravel()

    def setupFEM(self):
        self.sf = norm(self.meshInit.doflocs.max(axis=1)-self.meshInit.doflocs.min(axis=1)) / 1000
        
        self.nVerts = len(self.meshInit.doflocs.T)
        self.nElems = len(self.meshInit.t.T)
        print("#v % 6d, #e % 6d"%(self.nVerts, self.nElems))

        vs = self.meshInit.doflocs.T
        es = self.meshInit.edges.T if self.nDim == 3 else facesToEdges(self.meshInit.t.T)
        self.mel = norm(vs[es[:,0]] - vs[es[:,1]]).mean()
            
        self.eVector = fem.ElementVector(self.eType)
        self.basis = fem.Basis(self.meshInit, self.eVector, fem.MappingIsoparametric(self.meshInit, self.eType), 0)
        self.K = fem.asm(femUtil.linear_elasticity(pLambda, pMu), self.basis)    

        if self.nDim == 2:
            tris = self.ts if self.mType == 'tri' else facesToTris(self.ts)
            self.volInit = computeTriangleAreas(self.verts[tris], False).sum()
        else:
            verts = self.meshInit.doflocs.T
            if self.mType == 'tet':
                tets = self.meshInit.t.T
            else:
                hexas = self.meshInit.t.T
                tets = np.vstack([hexaToTetras(hexa) for hexa in hexOrderDg2BT(hexas)])
            self.volInit = computeTetraVolumes(verts[tets], False).sum()
        self.vol = self.volInit
            
        self.setupBoundaryMasks()
        self.setupBoundaryWeights()

    def setupBoundaryWeights(self):
        self.bWeights = np.zeros(self.nVerts, np.float32)

        bElements = self.meshInit.facets.T[self.meshInit.boundary_facets()]
        bElements = bElements[np.any(self.boundaryVertMask[bElements], axis=1)]
        if self.nDim == 2:
            bElementWeights = norm(self.verts[bElements[:,0]] - self.verts[bElements[:,1]]) / 2
        elif self.mType == 'tet':            
            bElementWeights = computeTriangleAreas(self.meshInit.doflocs.T[bElements]) / 3           
        elif self.mType == 'hex':
            bElementWeights = computeTriangleAreas(self.meshInit.doflocs.T[tetrasToFaces(bElements)]).reshape(-1,4).sum(axis=1) / 8
            
        for eIdx, bElement in tqdm(enumerate(bElements), total = len(bElements), ascii=True, desc='boundaryWeights'):
            self.bWeights[bElement] += bElementWeights[eIdx]

    def _captureLatticeState(self, alpha, walled, vertex_taus=None):
        if self.nDim == 3:
            self.latticeVerts = self.meshInit.doflocs.T.copy()
            self.latticeEdges = self.meshInit.edges.T.copy()
            self.latticeFaces = self.meshInit.facets.T.copy()
        else:
            faces = self.cs if self.mTypeInit == 'cell' else self.ts
            self.latticeVerts = self.verts.copy()
            self.latticeEdges = facesToEdges(faces)
            self.latticeFaces = np.asarray(faces)
        self.latticeBoundaryVertMask = self.boundaryVertMask.copy()
        if vertex_taus is None:
            self.vertexTaus = np.full(len(self.latticeVerts), femUtil.base_tau(alpha, self.mTypeInit, walled), np.float32)
        else:
            self.vertexTaus = np.asarray(vertex_taus, dtype=np.float32)

    def materialize(self, alpha = 0.5, walled = False):
        self.materialized = [alpha, walled]
        if self.mType in ['tri', 'quad']:
            self._captureLatticeState(alpha, False)
            self.materializeTriQuad(alpha)
        elif self.mType == 'tet':
            self._captureLatticeState(alpha, walled)
            self.materializeTet(alpha, walled)
        elif self.mType == 'hex':
            self._captureLatticeState(alpha, walled)
            self.materializeHex(alpha, walled)

    def materializeOpti(self, alpha = 0.5, walled = False, weights = None):
        self.materialized = [alpha, walled]
        alpha = abs(alpha)

        ws = (self.vmStress/self.vmStress.max()) ** 2 if weights is None else weights

        if self.mType in ['tri', 'quad']:
            vertsOrig = self.verts
            facesOrig = self.ts
            edgesOrig = facesToEdges(facesOrig)
            self._captureLatticeState(alpha, False)

            self.materializeTriQuad(alpha, False, False)

            p = femUtil.ptimizeTaus(self.volInit * alpha, ws, vertsOrig, [edgesOrig, facesOrig], self.ts, self.mTypeInit)
            self.vertexTaus = femUtil.bandedTau(p, ws, self.mTypeInit)
            self.verts = femUtil.materializeFaceVerts(p, ws, vertsOrig, edgesOrig, facesOrig, self.mTypeInit)

        elif self.mType == 'tet':
            vertsOrig = self.meshInit.doflocs.T
            edgesOrig = self.meshInit.edges.T
            trisOrig = self.meshInit.facets.T
            tetsOrig = self.meshInit.t.T
            self._captureLatticeState(alpha, walled)

            self.materializeTet(alpha, walled, False, False)

            p = femUtil.optimizeTaus(self.volInit * alpha, ws, vertsOrig, [edgesOrig, trisOrig, tetsOrig], self.ts, self.mTypeInit, walled)
            self.vertexTaus = femUtil.bandedTau(p, ws, self.mTypeInit, walled)
            self.verts = femUtil.materializeTetVerts(p, ws, vertsOrig, edgesOrig, trisOrig, tetsOrig, self.mTypeInit, walled)

        elif self.mType == 'hex':
            vertsOrig = self.meshInit.doflocs.T
            edgesOrig = self.meshInit.edges.T
            quadsOrig = self.meshInit.facets.T
            hexasOrig = self.meshInit.t.T
            self._captureLatticeState(alpha, walled)

            self.materializeHex(alpha, walled, False, False)

            p = femUtil.optimizeTaus(self.volInit * alpha, ws, vertsOrig, [edgesOrig, quadsOrig, hexasOrig], self.ts, self.mTypeInit, walled)
            self.vertexTaus = femUtil.bandedTau(p, ws, self.mTypeInit, walled)
            self.verts = femUtil.materializeHexVerts(p, ws, vertsOrig, edgesOrig, quadsOrig, hexasOrig, self.mTypeInit, walled)

        self.initMaterializedFEM()

    def initMaterializedFEM(self):
        if self.mTypeInit in ['tri', 'quad', 'cell']:
            self.mType = 'quad'
            self.meshInit = fem.MeshQuad(self.verts.T, self.ts.T)
            self.eType = fem.ElementQuad1()

            self.vol = computeTriangleAreas(self.verts[facesToTris(self.ts)], False).sum()
        else:
            self.mType = 'hex'
            self.meshInit = fem.MeshHex(self.verts.T, self.ts.T)
            self.eType = fem.ElementHex1()

            hexaTets = np.vstack([hexaToTetras(hexa) for hexa in hexOrderDg2BT(self.ts)])
            self.vol = computeTetraVolumes(self.verts[hexaTets], False).sum()

        self.SJs = self.evalScaledJacobians()
        if self.SJs.max() < 0:
            self.ts = self.ts[:,::-1]
            self.SJs *= -1

        self.nVerts = len(self.meshInit.doflocs.T)
        self.nElems = len(self.meshInit.t.T)
        print('nV: %d, nE: %d'%(self.nVerts, self.nElems))

        st = time()
        self.eVector = fem.ElementVector(self.eType)
        self.basis = fem.Basis(self.meshInit, self.eVector, fem.MappingIsoparametric(self.meshInit, self.eType), 0)
        print('basis', time() - st)

        st = time()
        self.K = fem.asm(femUtil.linear_elasticity(pLambda, pMu), self.basis)
        print('K', time() - st)

        st = time()
        self.setupBoundaryWeights()
        print('weights', time() - st)        

    def materializeTriQuad(self, alpha = 0.5, withVerts = True, withFEM = True):
           
        tris = self.ts if self.mType == 'tri' else facesToTris(self.ts)
        self.volInit = computeTriangleAreas(self.verts[tris], False).sum()

        verts = self.meshInit.doflocs.T
        faces = self.cs if self.mTypeInit == 'cell' else self.ts
        edges = facesToEdges(faces)

        if withVerts:
            tau = femUtil.base_tau(alpha, self.mType, False)
            self.verts = femUtil.materializeFaceVerts(None, tau, verts, edges, faces, self.mType)

        boundaryVertMask = flatten([[self.boundaryVertMask[edge].all()] * 2 for edge in edges])
        es = np.repeat(edges, 2, axis=0)
        es[1::2] = edges[:,::-1]
        edgeHashs = cantorPiV(es, False)

        quads = []
        idxOffset = 0
        for fIdx, face in enumerate(faces):
            m = len(face)
            for vIdx in range(m):
                heCL = cantorPiO(face[vIdx], face[(vIdx+1)%m])
                heCR = cantorPiO(face[vIdx], face[(vIdx-1)%m])
                vCLidx = np.where(edgeHashs == heCL)[0][0] + len(verts)
                vCRidx = np.where(edgeHashs == heCR)[0][0] + len(verts)
                vCIidx = idxOffset + vIdx + len(verts) + len(edges)*2
                quads.append([face[vIdx], vCLidx, vCIidx, vCRidx])  # corner

                heLC = cantorPiO(face[(vIdx+1)%m], face[vIdx])
                vLCidx = np.where(edgeHashs == heLC)[0][0] + len(verts)
                vLIidx = idxOffset + (vIdx+1)%m + len(verts) + len(edges)*2
                quads.append([vCLidx, vLCidx, vLIidx, vCIidx])      # edge
            idxOffset += m

            boundaryVertMask += [False] * m

        self.ts = np.vstack(quads)
        self.boundaryVertMask = np.concatenate([self.boundaryVertMask, boundaryVertMask])

        if withFEM:
            self.initMaterializedFEM()

    def materializeTet(self, alpha = 0.5, walled = False, withVerts = True, withFEM = True):

        def tetToEdges(tet):
            return np.int64(np.transpose([tet[[0,0,0,1,2,3]], tet[[1,2,3,2,3,1]]]))

        def tetToFaces(tet):
            return np.int64(tet[[[0,2,3], [0,3,1], [0,1,2], [1,3,2]]])

        verts = self.meshInit.doflocs.T
        edges = self.meshInit.edges.T
        faces = self.meshInit.facets.T
        tets = self.meshInit.t.T

        self.volInit = computeTetraVolumes(verts[tets], False).sum()

        if withVerts:
            tau = femUtil.base_tau(alpha, self.mType, walled)
            self.verts = femUtil.materializeTetVerts(None, tau, verts, edges, faces, tets, self.mType, walled)

        if walled:
            numEdgeVerts = 3
            numFaceVerts = 7
            numCellVerts = 14
        else:
            numEdgeVerts = 2
            numFaceVerts = 3
            numCellVerts = 4

        boundaryVertMask = []
        
        eHashs = cantorPiV(np.int64(edges))
        ePos = {}
        for i, (e, eHash) in enumerate(zip(edges, eHashs)):
            for j, vIdx in enumerate(e):
                ePos[(eHash, vIdx)] = numEdgeVerts*i + j
            if walled:
                ePos[(eHash, None)] = numEdgeVerts*i + 2
            boundaryVertMask += [self.boundaryVertMask[e].all()] * numEdgeVerts
        
        fHashs = cantorPiKV(np.int64(faces))
        fPos = {}
        for i, (fc, fHash) in enumerate(zip(faces, fHashs)):
            for j, vIdx in enumerate(fc):
                fPos[(fHash, (vIdx+1))] = numFaceVerts*i + j
                if walled:
                    fPos[(fHash, -(vIdx+1))] = numFaceVerts*i + j + 3
            if walled:
                fPos[(fHash, None)] = numFaceVerts*i + 6
            boundaryVertMask += [self.boundaryVertMask[fc].all()] * numFaceVerts

        newHexas = []
        for tIdx, vIdxs in tqdm(enumerate(tets), total = tets.shape[0], ascii=True, desc='materializing'):
            tEdges = tetToEdges(vIdxs)
            tEdgesHashs = cantorPiV(tEdges)
            eIdxs = []
            for edge, eHash in zip(tEdges, tEdgesHashs):
                eIdxs += [ePos[(eHash, vIdx)] for vIdx in edge]
                if walled:
                    eIdxs += [ePos[(eHash, None)]]
            eIdxs = np.int32(eIdxs) + len(verts)

            tFaces = tetToFaces(vIdxs)
            tFacesHashs = cantorPiKV(tFaces)

            fIdxs = []
            for face, fHash in zip(tFaces, tFacesHashs):
                fIdxs += [fPos[(fHash, (vIdx+1))] for vIdx in face]
                if walled:
                    fIdxs += [fPos[(fHash, -(vIdx+1))] for vIdx in face]
                    fIdxs += [fPos[(fHash, None)]]
            fIdxs = np.int32(fIdxs) + len(verts) + len(edges) * numEdgeVerts
            
            cIdxs = np.arange(numCellVerts) + tIdx*numCellVerts + len(verts) + len(edges)*numEdgeVerts + len(faces)*numFaceVerts

            # corners
            if walled:
                newHexas += [[vIdxs[0], eIdxs[0], eIdxs[6], eIdxs[3], fIdxs[7], fIdxs[14], fIdxs[0], cIdxs[0]]]
                newHexas += [[eIdxs[1], vIdxs[1], fIdxs[9], fIdxs[15], eIdxs[16], eIdxs[9], cIdxs[1], fIdxs[21]]]
                newHexas += [[eIdxs[4], fIdxs[16], fIdxs[1], vIdxs[2], cIdxs[2], eIdxs[10], eIdxs[12], fIdxs[23]]]
                newHexas += [[fIdxs[2], cIdxs[3], eIdxs[7], eIdxs[13], fIdxs[8], fIdxs[22], vIdxs[3], eIdxs[15]]]
            else:
                newHexas += [[vIdxs[0], eIdxs[0], eIdxs[4], eIdxs[2], fIdxs[3], fIdxs[6], fIdxs[0], cIdxs[0]]]
                newHexas += [[eIdxs[1], vIdxs[1], fIdxs[5], fIdxs[7], eIdxs[11], eIdxs[6], cIdxs[1], fIdxs[9]]]
                newHexas += [[eIdxs[3], fIdxs[8], fIdxs[1], vIdxs[2], cIdxs[2], eIdxs[7], eIdxs[8], fIdxs[11]]]
                newHexas += [[fIdxs[2], cIdxs[3], eIdxs[5], eIdxs[9], fIdxs[4], fIdxs[10], vIdxs[3], eIdxs[10]]]

            # edges
            if walled:
                newHexas += [[eIdxs[0], eIdxs[2], fIdxs[7], fIdxs[14], fIdxs[11], fIdxs[19], cIdxs[0], cIdxs[4]]]
                newHexas += [[eIdxs[2], eIdxs[1], fIdxs[11], fIdxs[19], fIdxs[9], fIdxs[15], cIdxs[4], cIdxs[1]]]
                
                newHexas += [[eIdxs[3], fIdxs[14], fIdxs[0], eIdxs[5], cIdxs[0], fIdxs[18], fIdxs[5], cIdxs[6]]]
                newHexas += [[eIdxs[5], fIdxs[18], fIdxs[5], eIdxs[4], cIdxs[6], fIdxs[16], fIdxs[1], cIdxs[2]]]

                newHexas += [[eIdxs[6], fIdxs[7], eIdxs[8], fIdxs[0], fIdxs[12], cIdxs[0], fIdxs[4], cIdxs[7]]]
                newHexas += [[eIdxs[8], fIdxs[12], eIdxs[7], fIdxs[4], fIdxs[8], cIdxs[7], fIdxs[2], cIdxs[3]]]

                newHexas += [[fIdxs[1], cIdxs[2], fIdxs[3], eIdxs[12], cIdxs[9], fIdxs[23], eIdxs[14], fIdxs[24]]]
                newHexas += [[fIdxs[3], cIdxs[9], fIdxs[2], eIdxs[14], cIdxs[3], fIdxs[24], eIdxs[13], fIdxs[22]]]
                
                newHexas += [[fIdxs[16], fIdxs[17], cIdxs[2], eIdxs[10], cIdxs[5], eIdxs[11], fIdxs[23], fIdxs[25]]]
                newHexas += [[fIdxs[17], fIdxs[15], cIdxs[5], eIdxs[11], cIdxs[1], eIdxs[9], fIdxs[25], fIdxs[21]]]
                
                newHexas += [[fIdxs[9], eIdxs[16], fIdxs[10], cIdxs[1], eIdxs[17], fIdxs[21], cIdxs[8], fIdxs[26]]]
                newHexas += [[fIdxs[10], eIdxs[17], fIdxs[8], cIdxs[8], eIdxs[15], fIdxs[26], cIdxs[3], fIdxs[22]]]
            else:
                newHexas += [[eIdxs[0], eIdxs[1], fIdxs[3], fIdxs[6], fIdxs[5], fIdxs[7], cIdxs[0], cIdxs[1]]]
                newHexas += [[eIdxs[2], fIdxs[6], fIdxs[0], eIdxs[3], cIdxs[0], fIdxs[8], fIdxs[1], cIdxs[2]]]
                newHexas += [[eIdxs[4], fIdxs[3], eIdxs[5], fIdxs[0], fIdxs[4], cIdxs[0], fIdxs[2], cIdxs[3]]]
                newHexas += [[fIdxs[1], cIdxs[2], fIdxs[2], eIdxs[8], cIdxs[3], fIdxs[11], eIdxs[9], fIdxs[10]]]
                newHexas += [[fIdxs[8], fIdxs[7], cIdxs[2], eIdxs[7], cIdxs[1], eIdxs[6], fIdxs[11], fIdxs[9]]]
                newHexas += [[fIdxs[5], eIdxs[11], fIdxs[4], cIdxs[1], eIdxs[10], fIdxs[9], cIdxs[3], fIdxs[10]]]
            
            # faces
            if walled:
                newHexas += [[fIdxs[6], cIdxs[11], fIdxs[5], fIdxs[4], cIdxs[6], cIdxs[7], fIdxs[0], cIdxs[0]]]
                newHexas += [[fIdxs[6], cIdxs[11], fIdxs[4], fIdxs[3], cIdxs[7], cIdxs[9], fIdxs[2], cIdxs[3]]]
                newHexas += [[fIdxs[6], cIdxs[11], fIdxs[3], fIdxs[5], cIdxs[9], cIdxs[6], fIdxs[1], cIdxs[2]]]

                newHexas += [[fIdxs[13], cIdxs[12], fIdxs[12], fIdxs[11], cIdxs[7], cIdxs[4], fIdxs[7], cIdxs[0]]]
                newHexas += [[fIdxs[13], cIdxs[12], fIdxs[11], fIdxs[10], cIdxs[4], cIdxs[8], fIdxs[9], cIdxs[1]]]
                newHexas += [[fIdxs[13], cIdxs[12], fIdxs[10], fIdxs[12], cIdxs[8], cIdxs[7], fIdxs[8], cIdxs[3]]]

                newHexas += [[fIdxs[20], cIdxs[13], fIdxs[19], fIdxs[18], cIdxs[4], cIdxs[6], fIdxs[14], cIdxs[0]]]
                newHexas += [[fIdxs[20], cIdxs[13], fIdxs[18], fIdxs[17], cIdxs[6], cIdxs[5], fIdxs[16], cIdxs[2]]]
                newHexas += [[fIdxs[20], cIdxs[13], fIdxs[17], fIdxs[19], cIdxs[5], cIdxs[4], fIdxs[15], cIdxs[1]]]

                newHexas += [[fIdxs[27], cIdxs[10], fIdxs[26], fIdxs[25], cIdxs[8], cIdxs[5], fIdxs[21], cIdxs[1]]]
                newHexas += [[fIdxs[27], cIdxs[10], fIdxs[25], fIdxs[24], cIdxs[5], cIdxs[9], fIdxs[23], cIdxs[2]]]
                newHexas += [[fIdxs[27], cIdxs[10], fIdxs[24], fIdxs[26], cIdxs[9], cIdxs[8], fIdxs[22], cIdxs[3]]]

            boundaryVertMask += [False] * numCellVerts

        self.ts = np.int32(newHexas)[:,::-1]
        self.boundaryVertMask = np.concatenate([self.boundaryVertMask, boundaryVertMask])

        if withFEM:
            self.initMaterializedFEM()

    def materializeHex(self, alpha = 0.5, walled = False, withVerts = True, withFEM = True):

        def hexaToEdges(hexa):
            return np.int64(np.transpose([hexa[[0,0,0,1,2,1,3,2,3,4,5,6]], hexa[[1,2,3,4,4,5,5,6,6,7,7,7]]]))

        def hexaToFaces(hexa):
            return np.int64(hexa[[[0,2,6,3], [0,3,5,1], [0,1,4,2], [6,7,5,3], [2,4,7,6], [1,5,7,4]]])

        verts = self.meshInit.doflocs.T
        edges = self.meshInit.edges.T
        faces = self.meshInit.facets.T
        hexas = self.meshInit.t.T     

        hexaTets = np.vstack([hexaToTetras(hexa) for hexa in hexOrderDg2BT(hexas)])
        self.volInit = computeTetraVolumes(verts[hexaTets], False).sum()

        if withVerts:
            tau = femUtil.base_tau(alpha, self.mType, walled)
            self.verts = femUtil.materializeHexVerts(None, tau, verts, edges, faces, hexas, self.mType, walled)
        
        boundaryVertMask = []

        eHashs = cantorPiV(np.int64(edges))
        ePos = {}
        for i, (e, eHash) in enumerate(zip(edges, eHashs)):
            for j, vIdx in enumerate(e):
                ePos[(eHash, vIdx)] = 2*i + j
            boundaryVertMask += [self.boundaryVertMask[e].all()] * 2
        
        fHashs = cantorPiKV(np.int64(faces))
        fPos = {}
        for i, (fc, fHash) in enumerate(zip(faces, fHashs)):
            for j, vIdx in enumerate(fc):
                fPos[(fHash, vIdx)] = 4*i + j
            boundaryVertMask += [self.boundaryVertMask[fc].all()] * 4

        newHexas = []
        for hIdx, vIdxs in tqdm(enumerate(hexas), total = hexas.shape[0], ascii=True, desc='materializing'):
            hEdges = hexaToEdges(vIdxs)
            hEdgesHashs = cantorPiV(hEdges)
            eIdxs = []
            for edge, eHash in zip(hEdges, hEdgesHashs):
                eIdxs += [ePos[(eHash, vIdx)] for vIdx in edge]
            eIdxs = np.int32(eIdxs) + len(verts)

            hFaces = hexaToFaces(vIdxs)
            hFacesHashs = cantorPiKV(hFaces)
            fIdxs = []
            for face, fHash in zip(hFaces, hFacesHashs):
                fIdxs += [fPos[(fHash, vIdx)] for vIdx in face]
            fIdxs = np.int32(fIdxs) + len(verts) + len(edges)*2
            
            cIdxs = np.arange(8) + hIdx*8 + len(verts) + len(edges)*2 + len(faces)*4

            # corners
            newHexas += [[vIdxs[0], eIdxs[0], eIdxs[2], eIdxs[4], fIdxs[8], fIdxs[4], fIdxs[0], cIdxs[0]]]
            newHexas += [[eIdxs[1], vIdxs[1], fIdxs[9], fIdxs[7], eIdxs[6], eIdxs[10], cIdxs[1], fIdxs[20]]]
            newHexas += [[eIdxs[3], fIdxs[11], vIdxs[2], fIdxs[1], eIdxs[8], cIdxs[2], eIdxs[14], fIdxs[16]]]
            newHexas += [[eIdxs[5], fIdxs[5], fIdxs[3], vIdxs[3], cIdxs[3], eIdxs[12], eIdxs[16], fIdxs[15]]]

            newHexas += [[fIdxs[10], eIdxs[7], eIdxs[9], cIdxs[4], vIdxs[4], fIdxs[23], fIdxs[17], eIdxs[18]]]
            newHexas += [[fIdxs[6], eIdxs[11], cIdxs[5], eIdxs[13], fIdxs[21], vIdxs[5], fIdxs[14], eIdxs[20]]]
            newHexas += [[fIdxs[2], cIdxs[6], eIdxs[15], eIdxs[17], fIdxs[19], fIdxs[12], vIdxs[6], eIdxs[22]]]
            newHexas += [[cIdxs[7], fIdxs[22], fIdxs[18], fIdxs[13], eIdxs[19], eIdxs[21], eIdxs[23], vIdxs[7]]]

            # edges
            newHexas += [[eIdxs[4], fIdxs[4], fIdxs[0], eIdxs[5], cIdxs[0], fIdxs[5], fIdxs[3], cIdxs[3]]]
            newHexas += [[eIdxs[2], fIdxs[8], eIdxs[3], fIdxs[0], fIdxs[11], cIdxs[0], fIdxs[1], cIdxs[2]]]
            newHexas += [[fIdxs[1], cIdxs[2], eIdxs[14], fIdxs[2], fIdxs[16], cIdxs[6], eIdxs[15], fIdxs[19]]]
            newHexas += [[fIdxs[3], cIdxs[3], fIdxs[2], eIdxs[16], cIdxs[6], fIdxs[15], eIdxs[17], fIdxs[12]]]

            newHexas += [[eIdxs[0], eIdxs[1], fIdxs[8], fIdxs[4], fIdxs[9], fIdxs[7], cIdxs[0], cIdxs[1]]]
            newHexas += [[fIdxs[11], fIdxs[10], eIdxs[8], cIdxs[2], eIdxs[9], cIdxs[4], fIdxs[16], fIdxs[17]]]
            newHexas += [[fIdxs[5], fIdxs[6], cIdxs[3], eIdxs[12], cIdxs[5], eIdxs[13], fIdxs[15], fIdxs[14]]]
            newHexas += [[cIdxs[6], cIdxs[7], fIdxs[19], fIdxs[12], fIdxs[18], fIdxs[13], eIdxs[22], eIdxs[23]]]

            newHexas += [[fIdxs[7], eIdxs[10], cIdxs[1], fIdxs[6], fIdxs[20], eIdxs[11], cIdxs[5], fIdxs[21]]]
            newHexas += [[fIdxs[9], eIdxs[6], fIdxs[10], cIdxs[1], eIdxs[7], fIdxs[20], cIdxs[4], fIdxs[23]]]
            newHexas += [[cIdxs[4], fIdxs[23], fIdxs[17], cIdxs[7], eIdxs[18], fIdxs[22], fIdxs[18], eIdxs[19]]]
            newHexas += [[cIdxs[5], fIdxs[21], cIdxs[7], fIdxs[14], fIdxs[22], eIdxs[20], fIdxs[13], eIdxs[21]]]

            # faces
            if walled:
                newHexas += [[fIdxs[0], cIdxs[0], fIdxs[1], fIdxs[3], cIdxs[2], cIdxs[3], fIdxs[2], cIdxs[6]]]
                newHexas += [[fIdxs[8], fIdxs[9], fIdxs[11], cIdxs[0], fIdxs[10], cIdxs[1], cIdxs[2], cIdxs[4]]]
                newHexas += [[fIdxs[4], fIdxs[7], cIdxs[0], fIdxs[5], cIdxs[1], fIdxs[6], cIdxs[3], cIdxs[5]]]
                newHexas += [[cIdxs[2], cIdxs[4], fIdxs[16], cIdxs[6], fIdxs[17], cIdxs[7], fIdxs[19], fIdxs[18]]]
                newHexas += [[cIdxs[3], cIdxs[5], cIdxs[6], fIdxs[15], cIdxs[7], fIdxs[14], fIdxs[12], fIdxs[13]]]
                newHexas += [[cIdxs[1], fIdxs[20], cIdxs[4], cIdxs[5], fIdxs[23], fIdxs[21], cIdxs[7], fIdxs[22]]]

            # inner block
            #newHexas += [[cIdxs[0], cIdxs[1], cIdxs[2], cIdxs[3], cIdxs[4], cIdxs[5], cIdxs[6], cIdxs[7]]]

            boundaryVertMask += [False] * 8

        self.ts = np.int32(newHexas)
        self.boundaryVertMask = np.concatenate([self.boundaryVertMask, boundaryVertMask])

        if withFEM:
            self.initMaterializedFEM()

    def setupBoundaryMasks(self):
        self.boundaryVertMask = np.zeros(self.nVerts, dtype=np.bool_)
        if self.mType in ['tri', 'quad']:
            es = facesToEdges(self.ts if hasattr(self, 'ts') else self.meshInit.t.T, False)
            unq, inv, cnt = np.unique(cantorPiKV(es), return_inverse = True, return_counts = True)
            self.boundaryEdgeMask = cnt[inv] == 1
            self.boundaryVertMask[np.unique(es[self.boundaryEdgeMask].ravel())] = True
        if self.mType in ['hex', 'tet']:
            ts = self.ts if hasattr(self, 'ts') else self.meshInit.t.T
            fcs = tetrasToFaces(ts) if self.mType == 'tet' else hexasToFaces(ts)
            unq, inv, cnt = np.unique(cantorPiKV(fcs), return_inverse = True, return_counts = True)
            self.boundaryFaceMask = cnt[inv] == 1
            self.boundaryVertMask[self.meshInit.boundary_nodes()] = True

    def computeCompliance(self, complianceOnly = False):

        fVecs = np.zeros((self.nVerts, self.nDim), np.float32)
        if not hasattr(self, 'forceVecs'):
            vs = self.meshInit.doflocs.T
            
            funIdx = 0
            fixMsk = self.boundaryVertMask * 0
            for fixFun in self.fixFuns:
                msk = fixFun(vs, funIdx, self.mel/1000)
                fixMsk = np.bitwise_or(np.bitwise_and(msk, self.boundaryVertMask), fixMsk)
                funIdx += 1
            self.vIdxsFix = np.where(fixMsk)[0].tolist()

            flxMsk = self.boundaryVertMask * 0
            flxIdxs = []
            for fIdx, flxFun in enumerate(self.flxFuns):
                msk = flxFun(vs, funIdx, self.mel/1000)
                bMsk = np.bitwise_and(msk, self.boundaryVertMask)
                flxMsk = np.bitwise_or(bMsk, flxMsk)
                fvIdxs = np.where(bMsk)[0]
                flxIdxs.append(fvIdxs)

                w = self.bWeights[fvIdxs] #* 0 + 1
                fVecs[fvIdxs] = self.frcVecs[fIdx] * w.reshape(-1,1) / w.sum()
                
                funIdx += 1
            numVertsPerForce = np.int32(list(map(len, flxIdxs)))
            self.vIdxsFlx = np.where(flxMsk)[0].tolist()

        else:
            fVecs[self.vIdxsFlx] = self.forceVecs
            
        self.f = fVecs.ravel()
        
        print('#fix: %d, #flx: %d'%(len(self.vIdxsFix), len(self.vIdxsFlx)))

        if False:
            msk = np.ones((self.nVerts, self.nDim), np.bool_)
            msk[self.vIdxsFix] = False
            self.I = np.where(msk.ravel())[0]
            self.cnds = fem.condense(self.K, b = self.f, I = self.I)
        else: # same but a bit faster
            self.D = (np.tile(np.int32(self.vIdxsFix)*self.nDim,[self.nDim,1]).T + np.arange(self.nDim)).ravel()
            self.cnds = fem.condense(self.K, b = self.f, D = self.D)
        
        print('solving...')
        if femUtil.pypardisoFound:
            self.u = fem.solve(*self.cnds, solver = femUtil.solver_pypardiso)
        else:
            self.u = fem.solve(*self.cnds)
        print('done')

        self.compliance = np.dot(self.u, self.K.dot(self.u))/2
        self.dCols = norm(self.u.reshape(-1,self.nDim))

        if complianceOnly:
            return self.compliance

        # deformed mesh and stresses
        self.meshDeformed = self.meshInit.translated(self.u.reshape(-1,self.nDim).T)

        self.dg1 = self.basis.with_element(self.eType)
        self.u1 = self.basis.interpolate(self.u)

        C_sym_grad = C(sym_grad(self.u1))
        self.C = np.transpose(C_sym_grad, axes=[2,3,0,1])

        if femUtil.pypardisoFound:
            s00 = femUtil.dg1Project(self.dg1, C_sym_grad[0,0])
            s01 = femUtil.dg1Project(self.dg1, C_sym_grad[0,1])
            s11 = femUtil.dg1Project(self.dg1, C_sym_grad[1,1])
            if self.mType in ['tet', 'hex']:
                s02 = femUtil.dg1Project(self.dg1, C_sym_grad[0,2])
                s12 = femUtil.dg1Project(self.dg1, C_sym_grad[1,2])
                s22 = femUtil.dg1Project(self.dg1, C_sym_grad[2,2])
        else:
            s00 = self.dg1.project(C_sym_grad[0,0])
            s01 = self.dg1.project(C_sym_grad[0,1])
            s11 = self.dg1.project(C_sym_grad[1,1])
            if self.mType in ['tet', 'hex']:
                s02 = self.dg1.project(C_sym_grad[0,2])
                s12 = self.dg1.project(C_sym_grad[1,2])
                s22 = self.dg1.project(C_sym_grad[2,2])

        self.sMats = np.zeros((self.nVerts,self.nDim,self.nDim), np.float32)
        cts = np.zeros(len(self.sMats))
        for tIdx, t in enumerate(self.meshInit.t.T):
            self.sMats[t] += self.C[tIdx]
            cts[t] += 1

        self.sMats /= cts.reshape(-1,1,1)
        dets = simpleDets(self.sMats)
        self.sMats *= simpleSign(dets.reshape(-1,1,1))

        self.pStress = np.zeros_like(self.sMats)
        self.pStressE = np.zeros((len(self.pStress), self.nDim), np.float32)
        for i, sMat in enumerate(self.sMats):
            self.pStress[i], self.pStressE[i] = computePrincipalStress(sMat)

        if self.mType in ['tet', 'hex']:
            self.vmStress = np.sqrt(((s00-s11)**2 + (s11-s22)**2 + (s22-s00)**2 + 6*(s01**2+s12**2+s02**2))/2)
        else:
            self.vmStress = np.sqrt(s00**2 + s11**2 - s00*s11 + 3*s01**2)

        return self.compliance

    def evalScaledJacobians(self, save = False):
        verts = self.verts if hasattr(self, 'verts') else self.meshInit.doflocs.T
        cells = self.ts if hasattr(self, 'ts') else self.meshInit.t.T
        self.SJs = computeJacobians(verts[cells], True)
        if save:
            mSJs = self.SJs.min(axis=1)
            mSJs.sort()
            np.savetxt(self.getFileName() + '.msjs', np.transpose([np.linspace(0,1,len(mSJs)), mSJs]), fmt='%.6e')
        return self.SJs

    def showPs(self):
        if not vizUtil.viz_available() or self.nDim < 3:
            print('Either PyVista/Qt is not installed or model is 2D.')
            return

        import pyvista as pv

        vizUtil.reset_session()
        vsInit = self.verts if hasattr(self, 'verts') else self.meshInit.doflocs.T
        if self.mType == 'tet':
            tetsInit = self.ts if hasattr(self, 'ts') else self.meshInit.t.T
            scalar = self.vmStress if hasattr(self, 'vmStress') else None
            vizUtil.register_volume_mesh(
                'input_tetInit',
                vsInit,
                tetsInit,
                pv.CellType.TETRA,
                scalars=scalar,
                scalar_name='vMises',
            )
        else:
            hexasInit = self.meshInit.t.T[:, [0, 3, 6, 2, 1, 5, 7, 4]]
            scalar = self.vmStress if hasattr(self, 'vmStress') else None
            vizUtil.register_volume_mesh(
                'input_hexInit',
                vsInit,
                hexasInit,
                pv.CellType.HEXAHEDRON,
                scalars=scalar,
                scalar_name='vMises',
            )

        if hasattr(self, 'meshDeformed'):
            vsTrans = self.meshDeformed.doflocs.T
            cells = tetsInit if self.mType == 'tet' else hexasInit
            cell_type = pv.CellType.TETRA if self.mType == 'tet' else pv.CellType.HEXAHEDRON
            vizUtil.register_volume_mesh(
                'result_deformed',
                vsTrans,
                cells,
                cell_type,
                scalars=norm(self.u.reshape(-1, 3)),
                scalar_name='vMovement',
                opacity=0.5,
            )

        vizUtil.show_viz(title='FEM volume results')
        
    def show(self, showField = True, showVerts = False, showVectors = False, showDeformed = True, showLabels = False):
        if not vizUtil.viz_available():
            print('PyVista, pyvistaqt, and PySide6 are required for visualization.')
            return

        if self.mType in ['tri', 'quad']:
            elementsInit = self.ts if hasattr(self, 'ts') else self.meshInit.t.T
            es = facesToEdges(elementsInit)
        elif self.mType == 'tet':
            elementsInit = self.ts if hasattr(self, 'ts') else self.meshInit.t.T
            es = tetsToEdges(elementsInit)
        elif self.mType == 'hex':
            elementsInit = self.meshInit.t.T[:,[0,3,6,2,1,5,7,4]]
            es = hexasToEdges(elementsInit)

        verts = self.verts if hasattr(self, 'verts') else self.meshInit.doflocs.T
        vsInit = pad2Dto3D(verts) if self.nDim == 2 else verts
        scals = icdf(self.vmStress) ** 0.5 if hasattr(self, 'vmStress') else np.zeros(len(vsInit))

        if self.nDim == 2:
            vizUtil.register_surface_mesh(
                'init_surface',
                vsInit,
                facesToTris(elementsInit),
                scalars=scals,
            )
            vizUtil.register_edge_wireframe(
                'init_edges',
                vsInit,
                es,
                radius=self.sf * 0.1,
                color=(0, 0, 0),
            )
        else:
            vizUtil.register_edge_wireframe(
                'init_edges',
                vsInit,
                es,
                radius=self.sf * 2,
                scalars=scals,
            )

        if showDeformed and hasattr(self, 'meshDeformed'):
            vsTrans = self.meshDeformed.doflocs.T if self.mType in ['tet', 'hex'] else pad2Dto3D(self.meshDeformed.doflocs.T)
            if self.nDim == 2:
                vizUtil.register_surface_mesh(
                    'deformed_surface',
                    vsTrans,
                    facesToTris(elementsInit),
                    scalars=scals,
                )
            else:
                vizUtil.register_edge_wireframe(
                    'deformed_edges',
                    vsTrans,
                    es,
                    radius=self.sf * 2,
                    scalars=scals,
                )

        if showVerts:
            vizUtil.register_point_markers('vertices', vsInit, scalars=scals, radius=self.sf * 0.05)

        if showLabels:
            print('vertex labels are disabled by default (very slow for large models)')

        if showVectors and hasattr(self, 'u'):
            uVecs = pad2Dto3D(self.u.reshape(-1, self.nDim))
            vizUtil.register_vector_field(
                'displacement',
                vsInit,
                uVecs,
                scalars=norm(uVecs),
                length=1.0,
            )

        if showField and hasattr(self, 'pStress'):
            stress_origins = np.repeat(vsInit, self.nDim, axis=0)
            pStress = np.vstack(self.pStress)
            stress_vecs = pStress if self.mType in ['tet', 'hex'] else pad2Dto3D(pStress)
            stress_scals = np.tile(np.arange(self.nDim)[::-1], len(vsInit))
            vizUtil.register_vector_field(
                'principal_stress',
                stress_origins,
                stress_vecs,
                scalars=stress_scals,
                radius=self.sf * 0.5,
            )

    def showForces(self, showLabels = False):
        if not vizUtil.viz_available():
            print('PyVista, pyvistaqt, and PySide6 are required for visualization.')
            return

        if self.mType in ['tri', 'quad']:
            elementsInit = self.meshInit.t.T
            es = facesToEdges(elementsInit)
        elif self.mType == 'tet':
            elementsInit = self.meshInit.t.T
            es = tetsToEdges(elementsInit)
        elif self.mType == 'hex':
            elementsInit = self.meshInit.t.T[:,[0,3,6,2,1,5,7,4]]
            es = hexasToEdges(elementsInit)

        vsInit = pad2Dto3D(self.meshInit.doflocs.T) if self.nDim == 2 else self.meshInit.doflocs.T

        vizUtil.register_edge_wireframe(
            'boundary_edges',
            vsInit,
            es,
            radius=self.sf / 5,
            color=(0, 0, 0),
        )

        if showLabels:
            print('vertex labels are disabled by default (very slow for large models)')

        scals = np.zeros(len(vsInit))
        scals[self.vIdxsFix] = 1
        scals[self.vIdxsFlx] = 2
        print('nFix: %d, nFlex: %d'%(len(self.vIdxsFix), len(self.vIdxsFlx)))
        vizUtil.register_point_markers(
            'boundary_vertices',
            vsInit,
            scalars=scals,
            radius=self.sf * 2,
        )

        if hasattr(self, 'f'):
            fVecs = pad2Dto3D(self.f.reshape(-1, self.nDim)) if self.nDim == 2 else self.f.reshape(-1, self.nDim)
            vizUtil.register_vector_field(
                'applied_forces',
                vsInit[self.vIdxsFlx],
                fVecs[self.vIdxsFlx],
                length=self.sf * 50,
            )

    def exportToStress(self, fileName = None):
        fileName = self.getFileName(fileName).split('_')[0] + '.stress'
        verts = self.verts if hasattr(self, 'verts') else self.meshInit.doflocs.T
        cells = self.ts if hasattr(self, 'ts') else self.meshInit.t.T
        fixedIdxs = self.vIdxsFix
        forceIdxs = self.vIdxsFlx
        forceVecs = self.f.reshape(-1, self.nDim)[self.vIdxsFlx]

        sMats = np.transpose(self.sMats, axes=[1,2,0])
        stress = sMats[[0,1,0],[0,1,1],:].T if self.nDim == 2 else sMats[[0,1,2,1,0,0],[0,1,2,2,2,1],:].T
        
        writeStressFile(fileName, verts, cells, forceIdxs, forceVecs, fixedIdxs, stress)

    def exportToMesh(self, fileName = None):
        fileName = self.getFileName(fileName) + ('.mesh' if self.nDim == 3 else '.obj')
        verts = self.verts if hasattr(self, 'verts') else self.meshInit.doflocs.T
        cells = self.ts if hasattr(self, 'ts') else self.meshInit.t.T

        if self.nDim == 2:
            writeObjFile(fileName, pad2Dto3D(verts), cells)
        elif self.mType == 'hex':
            writeMeshFile(fileName, verts, hexOrderDg2BT(cells[:,::-1]))

    def getFileName(self, fileName = None):
        if fileName is None:
            fileName = 'data/' + os.path.basename(self.inputFile).split('.')[0]
            fileName += '_' + self.mTypeInit
            if self.materialized:
                fileName += '_' + ('wall' if self.materialized[1] else 'beam')
                fileName += ('_%d'%(self.materialized[0]*100)) if self.materialized[0] > 0 else '_tau'
        return fileName

    def exportMaterializationVtk(self, out_dir='data/vtk/', tag=None, export_volume=False):
        if not vizUtil.pyvista_available():
            print('pyvista is required for VTK export')
            return None
        if not self.materialized or not hasattr(self, 'vertexTaus'):
            return None

        os.makedirs(out_dir, exist_ok=True)
        obj_name = os.path.basename(self.inputFile).split('.')[0]
        prefix = '%s_%s_' % (obj_name, tag) if tag else '%s_' % obj_name
        walled = self.materialized[1]
        result = {}

        if export_volume:
            vol_path = os.path.join(out_dir, prefix + 'volume.vtk')
            dg_hex = self.nDim == 3 and self.mTypeInit == 'hex'
            vizUtil.save_volume_vtk(
                self.verts, self.ts, vol_path, n_dim=self.nDim, dg_node_order=dg_hex,
            )
            result['volume_path'] = vol_path

        if not walled:
            end_radii = femUtil.compute_beam_end_radii(
                self.latticeVerts,
                self.latticeEdges,
                self.latticeFaces,
                self.vertexTaus,
                self.mTypeInit,
                averagedTaus=False,
            )
            path = os.path.join(out_dir, prefix + 'beams.vtk')
            vizUtil.save_beam_vtk(self.latticeVerts, self.latticeEdges, end_radii, path, vertex_taus=self.vertexTaus)
            result.update({
                'path': path,
                'radius_min': float(end_radii.min()),
                'radius_mean': float(end_radii.mean()),
                'radius_max': float(end_radii.max()),
            })
            return result

        if self.nDim < 3:
            return result or None

        thickness = femUtil.compute_wall_thickness(
            self.latticeVerts,
            self.latticeEdges,
            self.latticeFaces,
            self.vertexTaus,
            self.mTypeInit,
            boundary_vert_mask=self.latticeBoundaryVertMask,
        )
        path = os.path.join(out_dir, prefix + 'wall_surface.vtk')
        vizUtil.save_wall_surface_vtk(
            self.verts, self.ts, thickness, path,
            dg_node_order=(self.mTypeInit == 'hex'),
        )
        positive = thickness[self.latticeBoundaryVertMask & (thickness > 0)]
        result.update({
            'path': path,
            'thickness_min': float(positive.min()) if len(positive) else 0.0,
            'thickness_mean': float(positive.mean()) if len(positive) else 0.0,
            'thickness_max': float(thickness.max()),
        })
        return result


if __name__ == "__main__":


    #inFile = 'data/bar2D.frc'
    #inFile = 'data/spot2D.frc'
    #inFile = 'data/bunny2D.frc'

    #inFile = 'data/cube.frc'
    inFile = 'data/femur.frc'
    #inFile = 'data/fertility.frc'
    #inFile = 'data/kitten.frc'
    #inFile = 'data/spot.frc'
    #inFile = 'data/venus.frc'

    #inFile = 'data/JEB.frc'
    #inFile = 'data/buddhaDown.frc'
    #inFile = 'data/buddhaBack.frc'
    #inFile = 'data/buddhaBelly.frc'

    
    fObj = FemObject(inFile, False)
    #fObj = FemObject(inFile, True)

    c0 = fObj.computeCompliance()
    print('c0:', c0)
    fObj.exportToStress()
    """
    fObj.materialize(0.5, False)
    #fObj.materializeOpti(0.5, False, weights = icdf(fObj.vmStress)**2)
    c1 = fObj.computeCompliance()
    print('c1:', c1)
    print('c:', c0, c1, c1/c0)
    print('v:', fObj.volInit, fObj.vol, fObj.vol/fObj.volInit)
    """
    #SJs = fObj.evalScaledJacobians()
    #print('msj:', fObj.SJs.min(), fObj.SJs.max(), SJs.mean())

    fObj.showPs()
    fObj.show(False, showDeformed = False)
    #fObj.showForces()


import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as spla

from drbutil import (
    Mr2D,
    cross,
    facesToEdges,
    inner1d,
    intersectEdgesWithRay2D,
    loadObjFile,
    norm,
    normVec,
    pad2Dto3D,
    quadsToTris,
    rollRows,
    simpleDets3x3,
)
from femUtil import embreeFound, eps, igl, iglFound
from vizUtil import register_edge_wireframe, register_vector_field, show_viz, viz_available

class PadObject:
    
    def __init__(self, tVerts, tris, qVerts, quads, pWeight = 0.1):
        self.tVerts, self.tris = tVerts, tris
        self.qVerts, self.quads = qVerts, quads
        self.nDim = tVerts.shape[1]
        self.qVerts = self.qVerts[:,:self.nDim]
        self.pWeight = pWeight

    @classmethod
    def getDeformedVerts(cls, tVerts, tris, qVerts, quads, pWeight = 0.1, projectedOnly = False):
        pObj = cls(tVerts, tris, qVerts, quads, pWeight)

        for i in range(2):
            pObj.computeNormals()
            pObj.computeProjected()
            if projectedOnly or i:
                return pObj.pVerts
            pObj.computeNeighborsAndWeights()
            pObj.computeDeformation(keepSteps=False)
            pObj.qVerts = pObj.dVerts
        
        return pObj.dVerts

    def computeNormals(self):
        if self.nDim == 2:
            qNormals = []
            for qIdx in range(len(self.qVerts)):
                nIdxs = np.unique(self.quads[(self.quads == qIdx).any(axis=1)])
                nIdxs = nIdxs[nIdxs != qIdx]
                qeVecs = self.qVerts[nIdxs] - self.qVerts[[qIdx, qIdx]]
                qeVecs = np.dot(qeVecs * [[1],[-1]], Mr2D(np.pi/2))
                qNormals.append(qeVecs.mean(axis=0))
            self.qNormals = normVec(np.float32(qNormals))
        else:
            if iglFound:
                self.qNormals = igl.per_vertex_normals(self.qVerts, quadsToTris(np.vstack([self.quads, np.roll(self.quads, 1, axis=1)])))
            else:
                self.qNormals = np.zeros_like(self.qVerts)
                for vIdx in range(len(self.qVerts)):
                    qs = self.quads[np.any(self.quads == vIdx, axis=1)]
                    r = np.where(qs == vIdx)[1]
                    ts = rollRows(qs, -r)

                    us = self.qVerts[ts[:,1]] - self.qVerts[ts[:,0]]
                    vs = self.qVerts[ts[:,3]] - self.qVerts[ts[:,0]]
                    cs = cross(us, vs, False)

                    eL = self.qVerts[ts[:,0]] - self.qVerts[ts[:,1]]
                    eR = self.qVerts[ts[:,0]] - self.qVerts[ts[:,3]]
                    rL = self.qVerts[ts[:,3]] - self.qVerts[ts[:,1]]
                    rR = self.qVerts[ts[:,1]] - self.qVerts[ts[:,3]]
                    cL = inner1d(eL, rL) / norm(cross(eL, rL, False))
                    cR = inner1d(eR, rR) / norm(cross(eR, rR, False))
                    ws = (cL+cR)/2
    
                    self.qNormals[vIdx] = np.dot(ws/ws.sum(), normVec(cs))
                self.qNormals = normVec(self.qNormals)

    def computeProjected(self):
        if self.nDim == 2:

            self.pVerts = self.qVerts.copy()
            for i, pIdx in enumerate(np.unique(self.quads.ravel())):
                pInner = intersectEdgesWithRay2D(self.tVerts[self.tris], self.qVerts[pIdx] - self.qNormals[i] * eps, self.qNormals[i])
                pOuter = intersectEdgesWithRay2D(self.tVerts[self.tris], self.qVerts[pIdx] + self.qNormals[i] * eps, -self.qNormals[i])
                if norm(self.qVerts[pIdx] - pInner) < norm(self.qVerts[pIdx] - pOuter):
                    self.pVerts[pIdx] = pInner
                else:
                    self.pVerts[pIdx] = pOuter
        else:
            if embreeFound:
                from femUtil import TriangleMesh, rtc, rtcs

                if not hasattr(self, 'scene'):
                    self.embreeDevice = rtc.EmbreeDevice()
                    self.scene = rtcs.EmbreeScene(self.embreeDevice)
                    TriangleMesh(self.scene, self.tVerts[self.tris])

                qVerts = np.float32(np.tile(self.qVerts, [2, 1]))
                qNormals = np.float32(np.vstack([self.qNormals, -self.qNormals]))
                dsts = self.scene.run(qVerts - qNormals * eps, qNormals, query='DISTANCE').reshape(2, -1)
                dists = np.min(dsts, axis=0) * (1 - np.argmin(dsts, axis=0) * 2)
            else:
                raise RuntimeError('install embreex or pyembree')

            qEdges = facesToEdges(self.quads)
            mel = norm(self.qVerts[qEdges[:,0]] - self.qVerts[qEdges[:,1]]).mean()
            dists = np.clip(dists, -mel, mel)

            self.pVerts = self.qVerts + self.qNormals * dists.reshape(-1,1)

    def computeNeighborsAndWeights(self):
        self.qNeighbors = np.zeros((len(self.qVerts), 6), np.int32)
        self.qWeights = np.zeros_like(self.qNeighbors, np.float32)

        n = len(self.qVerts)
        self.L = sparse.dok_matrix((n,n), dtype=float)
        E = sparse.dok_matrix((n,n), dtype=float)
        for vIdx in range(len(self.qVerts)):
            qs = self.quads[np.any(self.quads == vIdx, axis=1)]
            r = np.where(qs == vIdx)[1]
            ts = rollRows(qs, -r)

            neighborIdxs = np.unique(ts[:,[1,3]].ravel())
            self.qNeighbors[vIdx] = vIdx
            self.qNeighbors[vIdx,:len(neighborIdxs)] = neighborIdxs
            self.qWeights[vIdx,:len(neighborIdxs)] = 1/len(neighborIdxs)
            for nIdx in neighborIdxs:
                self.L[vIdx,nIdx] = 1/len(neighborIdxs)
            self.L[vIdx,vIdx] = -1
            E[vIdx,vIdx] = self.pWeight
        self.L *= -1

        self.solver = spla.factorized((self.L.T @ self.L + E).tocsc())
        self.truHoods = (self.qVerts[self.qNeighbors] - self.qVerts.reshape(-1,1,3)) * self.qWeights[:,:,None]

    def computeDeformation(self, num_iters = 10, keepSteps = True):
        Rs = np.float32([np.eye(3)] * len(self.qVerts))

        self.dVertss = [self.qVerts.copy()]
        for i in range(num_iters):
            if i:
                Rs = self.estimateRotations(self.dVerts)
            R = (np.take(Rs, self.qNeighbors, axis=0) + Rs[:,None]) / 2
            rhs = np.sum((R @ self.truHoods[...,None]).squeeze(), axis=1)
            self.dVerts = self.solver(self.L @ rhs + self.pVerts) * self.pWeight

            mvmt = norm(self.dVertss[-1] - self.dVerts).sum()
            if keepSteps:
                self.dVertss.append(self.dVerts.copy())
            else:
                self.dVertss[-1] = self.dVerts.copy()
                
            if mvmt < eps:
                break
            
        return self.dVerts

    def estimateRotations(self, dVerts):
        rotHoods = (dVerts[self.qNeighbors] - dVerts.reshape(-1,1,3))
        U,s,Vt = np.linalg.svd(rotHoods.transpose((0,2,1)) @ self.truHoods)
        Vt[:,-1,:] *= simpleDets3x3(U @ Vt)[:,None]
        return U @ Vt

    def show(self):
        if not viz_available():
            print('PyVista, pyvistaqt, and PySide6 are required for visualization.')
            return

        if not hasattr(self, 'dVerts'):
            self.dVerts = self.qVerts.copy()

        self.sf = norm(self.tVerts.max(axis=0)-self.tVerts.min(axis=0)) / 1000

        tVerts = self.tVerts
        pVerts = self.pVerts
        qVerts = self.qVerts
        qNormals = self.qNormals
        if self.nDim == 2:
            tVerts, pVerts, qVerts, qNormals = map(pad2Dto3D, [tVerts, pVerts, qVerts, qNormals])

        register_edge_wireframe(
            'hull_tris',
            tVerts,
            facesToEdges(self.tris),
            radius=self.sf * 1.25,
            color=(0, 0, 0),
        )
        register_edge_wireframe(
            'pad_quads',
            qVerts,
            facesToEdges(self.quads),
            radius=self.sf * 2.5,
            color=(0.125, 0.5, 1),
        )
        register_edge_wireframe(
            'projected_quads',
            pVerts,
            facesToEdges(self.quads),
            radius=self.sf * 2.5,
            color=(0, 1, 0),
        )
        register_vector_field(
            'normals',
            qVerts,
            qNormals,
            length=0.25,
            color=(1, 0, 0),
        )
        show_viz(title='Pad projection')


if __name__ == "__main__":

    # first call cObj.exportHullsToObj() on a CubeObject   
    tVerts, tris = loadObjFile('data/femurHullTris.obj')
    qVerts, quads = loadObjFile('data/femurHullQuads.obj')
    pObj = PadObject(tVerts, tris, qVerts, quads)
    pObj.computeNormals()
    pObj.computeProjected()
    pObj.computeNeighborsAndWeights()
    pObj.computeDeformation()

    pObj.show()

    from interactiveViz import show_pad_visual
    show_pad_visual(pObj)


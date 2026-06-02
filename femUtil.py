import builtins
import sys

try:
    from drbutil import (
        computeJacobians,
        computeTetraVolumes,
        computeTriangleAreas,
        cpuCount,
        faceToEdges,
        facesToTris,
        generateHexGridSamples,
        generateQuadGridSamples,
        generateTetGridSamples,
        generateTriGridSamples,
        hexOrderDg2BT,
        hexaToEdges,
        hexaToTetras,
        igl,
        norm,
        normVec,
        normZeroToOne,
        np,
        pad2Dto3D,
        ringNeighborElements,
        simpleDets2x2,
        simpleDets3x3,
        tqdm,
    )
except ImportError:
    drbutilFound = False
else:
    drbutilFound = True
    eps = builtins.eps
    quadVerts = builtins.quadVerts
    cubeVerts = builtins.cubeVerts
    sixCubeFaces = builtins.sixCubeFaces

try:
    import igl
except ImportError:
    iglFound = False
else:
    iglFound = True

try:
    import cupy as cp
except ImportError:
    cupyFound = False
else:
    cupyFound = True

try:
    from embreex import rtcore as rtc
    from embreex import rtcore_scene as rtcs
    from embreex.mesh_construction import TriangleMesh
except ImportError:
    try:
        from pyembree import rtcore as rtc
        from pyembree import rtcore_scene as rtcs
        from pyembree.mesh_construction import TriangleMesh
    except ImportError:
        embreeFound = False
    else:
        embreeFound = True
else:
    embreeFound = True

try:
    import scipy
    from scipy.interpolate import griddata
except ImportError:
    scipyFound = False
else:
    scipyFound = True

try:
    import scipy.sparse as sparse
    import scipy.sparse.linalg as spla
except ImportError:
    sciSparseFound = False
else:
    sciSparseFound = True

try:
    import skfem as fem
    from skfem.models.elasticity import linear_elasticity, lame_parameters, linear_stress
    from skfem.helpers import dot, ddot, sym_grad, jump, mul
    from skfem.assembly import BilinearForm
except ImportError:
    skfemFound = False
else:
    skfemFound = True


# fast sparse factorization and solving
try:
    import pypardiso
except ImportError:
    pypardisoFound = False
else:
    pypardisoFound = True
    print('using pypardiso')
    from pypardiso.scipy_aliases import pypardiso_solver as _pypardiso_solver
    def _pardiso_has_cache(solver):
        stored = solver.factorized_A
        if isinstance(stored, str):
            return bool(stored)
        return hasattr(stored, 'shape') and stored.shape[0] > 0
    def solver_pypardiso(A, b, **kwargs):
        # mkl stores factorized (huge) matrix in undeletable memory
        factorize = len(b) < 1000000
        if not _pypardiso_solver._is_already_factorized(A) and _pardiso_has_cache(_pypardiso_solver):
            _pypardiso_solver.free_memory()
        result = pypardiso.spsolve(A, b, factorize = factorize, **kwargs)
        if not factorize:
            _pypardiso_solver.free_memory()
        return result

    def dg1Project(dg1, Csg):
        M, f = dg1._projection(Csg)
        if dg1.tind is not None:
            return fem.solve(*fem.condense(M, f, I=dg1.get_dofs(elements=dg1.tind)), solver = solver_pypardiso)
        return fem.solve(M, f, solver = solver_pypardiso)


if '-mp' in sys.argv:
    print('mpCPU:', cpuCount)
    def linear_elasticity(Lambda=1., Mu=1.):
        """Weak form of the linear elasticity operator."""

        C = linear_stress(Lambda, Mu)

        @BilinearForm(nthreads=cpuCount)
        def weakform(u, v, w):
            return ddot(C(sym_grad(u)), sym_grad(v))

        return weakform

"""
def sparseCond(M):
    ew1, ev = sparse.linalg.eigsh(M, which='LM')
    ew2, ev = sparse.linalg.eigsh(M, sigma=eps)
    return np.abs(ew1).max() / np.abs(ew2).min()
"""

def lassoShrink(x, k):
    return np.maximum(x - k, 0.0) - np.maximum(-x - k, 0.0)

def sampleStar(cIdx, nCells, vts):
    sPts = []

    for nCell in nCells:
        qes = faceToEdges(nCell) if len(nCell) == 4 else hexaToEdges(nCell)
        nIdxs = np.unique(ringNeighborElements(qes, [cIdx]).ravel())
        if vts.shape[1] == 2:
            sPts.append(generateTriGridSamples(vts[nIdxs], 13, False))
        else:
            sPts.append(generateTetGridSamples(vts[nIdxs], 8, False))
    return np.vstack(sPts)

def computeOptiPoint(cIdx, cells, vts, useBB = False):
    nCells = ringNeighborElements(cells, [cIdx])
    if useBB:
        pts = vts[nCells.ravel()]
        bbMin = pts.min(axis=0)
        bbMax = pts.max(axis=0)
        if pts.shape[1] < 3:
            bbVerts = quadVerts * (bbMax-bbMin)/2 + (bbMax+bbMin)/2
            sPts = generateQuadGridSamples(bbVerts, 8, False)
        else:
            bbVerts = cubeVerts * (bbMax-bbMin)/2 + (bbMax+bbMin)/2
            sPts = generateHexGridSamples(bbVerts, 8, False)
    else:
        sPts = sampleStar(cIdx, nCells, vts)

    tVts = vts.copy()
    mSJs = []
    for sPt in sPts:
        tVts[cIdx] = sPt
        mSJs.append(computeJacobians(tVts[nCells], True).min())

    if useBB:
        from vizUtil import register_point_markers, show_viz, viz_available
        if viz_available():
            scals = normZeroToOne(mSJs) ** 0.5
            register_point_markers('opti_samples', sPts, scalars=scals, radius=0.0025)
            show_viz(title='Optimization samples')

    return sPts[np.argmax(mSJs)]   

def base_tau(alpha, mType, walled=False):
    alpha = abs(alpha)
    if mType in ['tri', 'quad']:
        if mType == 'tri':
            return (1 - np.sqrt(1 - alpha)) / 3
        return (1 - np.sqrt(1 - alpha)) / 2
    if mType == 'tet':
        if walled:
            return (1 - (1 - alpha) ** (1 / 3)) / 4
        taus = {0.25: 0.0943680425, 0.5: 0.1448414, 0.75: 0.195888335}
        if alpha in taus:
            return taus[alpha]
        else: # approximation with magic numbers
            p = np.sqrt(42) / 5 + 2
            q = -np.pi / 2 - 1 - 2 ** (1 / 3) / 2 + np.sqrt(6) / 2 + 3 * np.sqrt(2) / 2
            return np.arcsin(alpha * 2 - 1) / (p * np.pi) + q
    if walled:
        return (1 - (1 - alpha) ** (1 / 3)) / 2
    return np.arcsin(alpha * 2 - 1) / (2 * np.pi) + 1 / 4


def _edge_endpoint_taus(vertex_taus, edge, averagedTaus=True):
    if averagedTaus:
        t = vertex_taus[edge].mean()
        return t, t
    return vertex_taus[edge[0]], vertex_taus[edge[1]]


def _face_element_type(face, mType):
    if len(face) == 3:
        return 'tri'
    if len(face) == 4:
        return 'quad'
    return mType


def _face_weight_row(face, vertex_taus, corner_idx, mType, averagedTaus=True):
    if averagedTaus:
        corner_taus = [vertex_taus[face].mean()] * len(face)
    else:
        corner_taus = vertex_taus[face]
    face_mtype = _face_element_type(face, mType)
    if face_mtype == 'tri':
        t0, t1, t2 = corner_taus
        return [[1 - 2 * t0, t0, t0], [t1, 1 - 2 * t1, t1], [t2, t2, 1 - 2 * t2]][corner_idx]
    if face_mtype == 'quad':
        a = lambda t: t ** 2 - 2 * t + 1
        b = lambda t: t - t ** 2
        c = lambda t: t ** 2
        t0, t1, t2, t3 = corner_taus
        rows = [
            [a(t0), b(t0), c(t0), b(t0)],
            [b(t1), a(t1), b(t1), c(t1)],
            [c(t2), b(t2), a(t2), b(t2)],
            [b(t3), c(t3), b(t3), a(t3)],
        ]
        return rows[corner_idx]
    t = corner_taus[corner_idx]
    fW = [t, 1 - 2 * t, t] + [0] * (len(face) - 3)
    return np.roll(fW, corner_idx)


def _face_corner_point(verts, face, vertex_taus, corner_idx, mType, averagedTaus=True):
    weights = _face_weight_row(face, vertex_taus, corner_idx, mType, averagedTaus)
    return np.dot(weights, verts[face])


def _point_line_distance(point, line_a, line_b):
    ab = line_b - line_a
    ab_len = norm(ab)
    if ab_len <= eps:
        return 0.0
    if ab.shape[-1] == 2:
        return abs(ab[0] * (point[1] - line_a[1]) - ab[1] * (point[0] - line_a[0])) / ab_len
    return norm(np.cross(point - line_a, ab)) / ab_len


def _edge_to_face_map(faces):
    edge_faces = {}
    for fi, face in enumerate(faces):
        m = len(face)
        for k in range(m):
            key = tuple(sorted((face[k], face[(k + 1) % m])))
            edge_faces.setdefault(key, []).append(fi)
    return edge_faces


def compute_beam_end_radii(lattice_verts, edges, faces, vertex_taus, mTypeInit, averagedTaus=True):
    lattice_verts = np.asarray(lattice_verts, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.int64)
    vertex_taus = np.asarray(vertex_taus, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    end_radii = np.zeros((len(edges), 2), dtype=np.float64)
    edge_faces = _edge_to_face_map(faces)

    for ei, edge in enumerate(edges):
        i, j = edge
        va, vb = lattice_verts[i], lattice_verts[j]
        t0, t1 = _edge_endpoint_taus(vertex_taus, edge, averagedTaus)
        edge_key = tuple(sorted(edge))
        face_ids = edge_faces.get(edge_key, [])

        inset0 = (1 - t0) * va + t0 * vb
        dist0 = _point_line_distance(inset0, va, vb)
        for fi in face_ids:
            face = faces[fi]
            corner_idx = np.where(face == i)[0]
            if len(corner_idx):
                pt = _face_corner_point(lattice_verts, face, vertex_taus, corner_idx[0], mTypeInit, averagedTaus)
                dist0 = max(dist0, _point_line_distance(pt, va, vb))
        end_radii[ei, 0] = dist0

        inset1 = t1 * va + (1 - t1) * vb
        dist1 = _point_line_distance(inset1, va, vb)
        for fi in face_ids:
            face = faces[fi]
            corner_idx = np.where(face == j)[0]
            if len(corner_idx):
                pt = _face_corner_point(lattice_verts, face, vertex_taus, corner_idx[0], mTypeInit, averagedTaus)
                dist1 = max(dist1, _point_line_distance(pt, va, vb))
        end_radii[ei, 1] = dist1

    return end_radii


def compute_wall_thickness(
    lattice_verts,
    edges,
    faces,
    vertex_taus,
    mTypeInit,
    boundary_vert_mask=None,
    averagedTaus=True,
):
    lattice_verts = np.asarray(lattice_verts, dtype=np.float64)
    vertex_taus = np.asarray(vertex_taus, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    thickness = np.zeros(len(lattice_verts), dtype=np.float64)

    for face in faces:
        for corner_idx, vidx in enumerate(face):
            if boundary_vert_mask is not None and not boundary_vert_mask[vidx]:
                continue
            inner_pt = _face_corner_point(
                lattice_verts, face, vertex_taus, corner_idx, mTypeInit, averagedTaus
            )
            thickness[vidx] = max(thickness[vidx], norm(lattice_verts[vidx] - inner_pt))

    return thickness


def extract_hex_boundary_faces(cells):
    from drbutil import cantorPiKV, hexaToFaces

    cells = np.asarray(cells, dtype=np.int64)
    all_faces = np.vstack([hexaToFaces(hexa) for hexa in cells])
    face_hashes = cantorPiKV(all_faces)
    _, inv, counts = np.unique(face_hashes, return_inverse=True, return_counts=True)
    return all_faces[counts[inv] == 1]


alphaMin = 0.05
tauMinMax = {'tri': [(1 - np.sqrt(1 - alphaMin)) / 3, 1/3],
             'quad': [(1 - np.sqrt(1 - alphaMin)) / 2, 1/2],
             'tet': [0.01, 1/5],
             'tetw': [0.01, 1/5],
             'hex': [np.arccos(1-2*alphaMin)/(2*np.pi), 1/2],
             'hexw': [(1 - (1-alphaMin)**(1/3))/2, 1/2]}

def bandedTau(p, tau, mType, walled = False):
    tMin, tMax = tauMinMax[mType + 'w' * walled]
    return (tau * (1-abs(p)) + max(p,0)) * (tMax-tMin) + tMin

def materializeFaceVerts(p, tau, verts, edges, faces, mType, averagedTaus = False):
    taus = np.ones(len(verts)) * tau if p is None else bandedTau(p, tau, mType)

    eVerts = []
    for edge in edges:
        t0,t1 = [taus[edge].mean()]*2 if averagedTaus else taus[edge]
        eWs = [[1-t0, t0], [t1, 1-t1]]
        eVerts.append(np.dot(eWs, verts[edge]))

    fVerts = []
    for face in faces:
        if mType == 'tri':
            t0,t1,t2 = [taus[face].mean()]*3 if averagedTaus else taus[face]
            fWs = [[1-2*t0,t0,t0], [t1,1-2*t1,t1], [t2,t2,1-2*t2]]
        elif mType == 'quad':
            a = lambda t: t**2-2*t+1
            b = lambda t: t-t**2
            c = lambda t: t**2
            t0,t1,t2,t3 = [taus[face].mean()]*4 if averagedTaus else taus[face]
            fWs = [[a(t0), b(t0), c(t0), b(t0)],
                   [b(t1), a(t1), b(t1), c(t1)],
                   [c(t2), b(t2), a(t2), b(t2)],
                   [b(t3), c(t3), b(t3), a(t3)]]
        else:
            t = taus[face].mean()
            fW = [t, 1-2*t, t] + [0] * (len(face)-3)
            fWs = [np.roll(fW, s-1) for s in range(len(face))]            
            
        fVerts.append(np.dot(fWs, verts[face]))

    return np.vstack([verts, np.vstack(eVerts), np.vstack(fVerts)])

def materializeTetVerts(p, tau, verts, edges, tris, tets, mType, walled, averagedTaus = True):
    taus = np.ones(len(verts)) * tau if p is None else bandedTau(p, tau, mType, walled)

    eVerts = []
    for edge in edges:
        t0,t1 = [taus[edge].mean()]*2 if averagedTaus else taus[edge]
        eWs = [[1-t0, t0], [t1, 1-t1]]
        if walled:
            eWs += [[(1-t0+t1)/2,(1-t1+t0)/2]]
        eVerts.append(np.dot(eWs, verts[edge]))

    fVerts = []
    for tri in tris:
        t0,t1,t2 = [taus[tri].mean()]*3 if averagedTaus else taus[tri]
        fWs = [[1-2*t0,t0,t0], [t1,1-2*t1,t1], [t2,t2,1-2*t2]]
        if walled:
            fWs += [[(t1+t2)/2,(t2+1-2*t1)/2,(t1+1-2*t2)/2],
                    [(t2+1-2*t0)/2,(t2+t0)/2,(t0+1-2*t2)/2],
                    [(t1+1-2*t0)/2,(t0+1-2*t1)/2,(t0+t1)/2],
                    [(1-2*t0+t1+t2)/3,(t0+1-2*t1+t2)/3,(t0+t1+1-2*t2)/3]]
        fVerts.append(np.dot(fWs, verts[tri]))

    cVerts = []
    for tet in tets:
        t0,t1,t2,t3 = [taus[tet].mean()]*4 if averagedTaus else taus[tet]
        cWs = [[1-3*t0,t0,t0,t0], [t1,1-3*t1,t1,t1], [t2,t2,1-3*t2,t2], [t3,t3,t3,1-3*t3]]
        if walled:
            cWs += [[(1-3*t0+t1)/2,(1-3*t1+t0)/2,(t0+t1)/2,(t0+t1)/2],
                    [(t1+t2)/2,(1-3*t1+t2)/2,(1-3*t2+t1)/2,(t1+t2)/2],
                    [(1-3*t0+t2)/2,(t0+t2)/2,(1-3*t2+t0)/2,(t0+t2)/2],
                    [(1-3*t0+t3)/2,(t0+t3)/2,(t0+t3)/2,(1-3*t3+t0)/2],
                    [(t1+t3)/2,(1-3*t1+t3)/2,(t1+t3)/2,(1-3*t3+t1)/2],
                    [(t2+t3)/2,(t2+t3)/2,(1-3*t2+t3)/2,(1-3*t3+t2)/2],
                    [(t1+t2+t3)/3,(1-3*t1+t2+t3)/3,(t1+1-3*t2+t3)/3,(t1+t2+1-3*t3)/3],
                    [(1-3*t0+t2+t3)/3,(t0+t2+t3)/3,(t0+1-3*t2+t3)/3,(t0+t2+1-3*t3)/3],
                    [(1-3*t0+t1+t3)/3,(t0+1-3*t1+t3)/3,(t0+t1+t3)/3,(t0+t1+1-3*t3)/3],
                    [(1-3*t0+t1+t2)/3,(t0+1-3*t1+t2)/3,(t0+t1+1-3*t2)/3,(t0+t1+t2)/3]]
        cVerts.append(np.dot(cWs, verts[tet]))

    return np.vstack([verts, np.vstack(eVerts), np.vstack(fVerts), np.vstack(cVerts)])

def materializeHexVerts(p, tau, verts, edges, quads, hexas, mType, walled, averagedTaus = True):    
    taus = np.ones(len(verts)) * tau if p is None else bandedTau(p, tau, mType, walled)

    eVerts = []
    for edge in edges:
        t0,t1 = [taus[edge].mean()]*2 if averagedTaus else taus[edge]
        eWs = [[1-t0, t0], [t1, 1-t1]]
        eVerts.append(np.dot(eWs, verts[edge]))

    fVerts = []
    for quad in quads:
        a = lambda t: t**2-2*t+1
        b = lambda t: t-t**2
        c = lambda t: t**2
        t0,t1,t2,t3 = [taus[quad].mean()]*4 if averagedTaus else taus[quad]
        fWs = [[a(t0), b(t0), c(t0), b(t0)],
               [b(t1), a(t1), b(t1), c(t1)],
               [c(t2), b(t2), a(t2), b(t2)],
               [b(t3), c(t3), b(t3), a(t3)]]
        fVerts.append(np.dot(fWs, verts[quad]))

    cVerts = []
    for hexa in hexas:
        t0,t1,t2,t3,t4,t5,t6,t7 = [taus[hexa].mean()]*8 if averagedTaus else taus[hexa]
        a = lambda t: -(t-1)**3
        b = lambda t: (t-1)**2 * t
        c = lambda t: t**2-t**3
        d = lambda t: t**3
        cWs = [[a(t0),b(t0),b(t0),b(t0),c(t0),c(t0),c(t0),d(t0)],
               [b(t1),a(t1),c(t1),c(t1),b(t1),b(t1),d(t1),c(t1)],
               [b(t2),c(t2),a(t2),c(t2),b(t2),d(t2),b(t2),c(t2)],
               [b(t3),c(t3),c(t3),a(t3),d(t3),b(t3),b(t3),c(t3)],
               [c(t4),b(t4),b(t4),d(t4),a(t4),c(t4),c(t4),b(t4)],
               [c(t5),b(t5),d(t5),b(t5),c(t5),a(t5),c(t5),b(t5)],
               [c(t6),d(t6),b(t6),b(t6),c(t6),c(t6),a(t6),b(t6)],
               [d(t7),c(t7),c(t7),c(t7),b(t7),b(t7),b(t7),a(t7)]]
        cVerts.append(np.dot(cWs, verts[hexa]))
    return np.vstack([verts, np.vstack(eVerts), np.vstack(fVerts), np.vstack(cVerts)])    

def optimizeTaus(vTarget, taus, verts, cellsInit, cellsMat, mType, walled = False):
    pInit = 0

    def showProgress(vTarget, vCurr, vDelta, p):
        print('vt: %0.6f, vc: %0.6f, vd: %0.6f, p: %0.6f'%(vTarget, vCurr, vDelta, p))

    if mType in ['tri', 'quad']:
        edges, faces = cellsInit
        quadTris = facesToTris(cellsMat)
        def f(p, *args):
            vTarget, taus, verts = args[0]
            verts = materializeFaceVerts(p, taus, verts, edges, faces, mType)
            area = computeTriangleAreas(verts[quadTris], False).sum()
            err = abs(vTarget - area)**2
            showProgress(vTarget, area, err, p[0])
            return err

    elif mType == 'tet':
        edges, faces, cells = cellsInit
        hexaTets = np.vstack([hexaToTetras(hexa) for hexa in hexOrderDg2BT(cellsMat)])
        def f(p, *args):
            vTarget, taus, verts = args[0]
            verts = materializeTetVerts(p, taus, verts, edges, faces, cells, mType, walled)
            vol = computeTetraVolumes(verts[hexaTets], False).sum()
            err = abs(vTarget - vol)**2
            showProgress(vTarget, vol, err, p[0])
            return err

    elif mType == 'hex':
        edges, faces, cells = cellsInit
        hexaTets = np.vstack([hexaToTetras(hexa) for hexa in hexOrderDg2BT(cellsMat)])
        def f(p, *args):            
            vTarget, taus, verts = args[0]
            verts = materializeHexVerts(p, taus, verts, edges, faces, cells, mType, walled)
            vol = computeTetraVolumes(verts[hexaTets], False).sum()
            err = abs(vTarget - vol)**2
            showProgress(vTarget, vol, err, p[0])
            return err

    # use L-BFGS-B or Nelder-Mead
    print('optimizing tau*')
    p = scipy.optimize.minimize(f, pInit, method="L-BFGS-B", bounds = [(-1,1)], args = [vTarget, taus, verts], options={"maxiter": 100}).x
    
    return p

def computeBarycentricWeights(verts, tVerts, nDim, innerOnly = False, hullTolerance = False):

    if iglFound and not cupyFound:
        tVertsT = [np.float32(tVerts[:,i,:]) for i in range(nDim+1)]
        tVertsT = list(map(pad2Dto3D, tVertsT)) if nDim == 2 else tVertsT
            
    if nDim == 2:
        tVols = computeTriangleAreas(tVerts)
        subTVerts = tVerts[:,[[1,2],[2,0],[0,1],]].reshape(-1, nDim, nDim)
            
    else:
        if iglFound and innerOnly and not hullTolerance:
            hullVerts, hullTris = innerOnly
            windingNumbers = np.abs(igl.fast_winding_number(np.array(hullVerts, np.float64, order='F'), np.asarray(hullTris, np.int64), verts))
            
        tVols = computeTetraVolumes(tVerts, False)
        subTVerts = tVerts[:,[[1,2,3],[0,3,2],[0,1,3],[0,2,1]]].reshape(-1, nDim, nDim)

    if cupyFound: # cupy to much overhead for 2D ? 
        tVols = cp.array(tVols)
        subTVerts = cp.array(subTVerts)
        verts = cp.array(verts)
        tVerts = cp.array(tVerts)

    tIdxs = np.zeros(len(verts), np.int32)-1
    bWeights = np.zeros((len(verts), nDim+1), np.float32)
    for vIdx, vert in tqdm(enumerate(verts), total = len(verts), ascii=True, desc='baryWeights'):
            
        if nDim == 2:
            if not iglFound or cupyFound:
                subTriVols = simpleDets2x2(subTVerts - vert.reshape(1,2)) / 2.0
                bCoords = subTriVols.reshape(-1,3) / tVols.reshape(-1,1)
            else:
                ps = pad2Dto3D(np.float32(np.repeat([vert], len(tVerts), axis=0)))
                bCoords = igl.barycentric_coordinates_tri(ps, tVertsT[0], tVertsT[1], tVertsT[2])
        else:
            if iglFound and innerOnly and not hullTolerance and windingNumbers[vIdx] < 0.5:
                continue

            if not iglFound or cupyFound:
                subTetVols = simpleDets3x3(subTVerts - vert.reshape(1,3)) / 6.0
                bCoords = subTetVols.reshape(-1,4) / tVols.reshape(-1,1)
            else:
                ps = np.float32(np.repeat([vert], len(tVerts), axis=0))
                bCoords = igl.barycentric_coordinates_tet(ps, tVertsT[0], tVertsT[1], tVertsT[2], tVertsT[3])

        if innerOnly or innerOnly is None:
            if hullTolerance:
                bCoordsNorm = cp.linalg.norm(bCoords, axis=1) if cupyFound else norm(bCoords)
                validMask = bCoordsNorm < 2
            else:
                validMask = (bCoords >= 0).all(axis=1)
            
            if cupyFound:
                validMask = validMask.get()
           
            if validMask.any():
                if hullTolerance:
                    tIdx = bCoordsNorm.argmin()
                    bWs = cp.clip(bCoords[tIdx], 0, 1) if cupyFound else np.clip(bCoords[tIdx], 0, 1)
                    pVert = cp.dot(bWs / bWs.sum(), tVerts[tIdx]) if cupyFound else np.dot(bWs / bWs.sum(), tVerts[tIdx])
                    if (cp.linalg.norm(vert - pVert) if cupyFound else norm(vert - pVert)) > hullTolerance:
                        continue
                else:
                    tIdx = np.where(validMask)[0][0]
                tIdxs[vIdx] = tIdx
                bWeights[vIdx] = bCoords[tIdx].get() if cupyFound else bCoords[tIdx]
        else:
            tIdx = (cp.linalg.norm(bCoords, axis=1) if cupyFound else norm(bCoords)).argmin()
            tIdxs[vIdx] = tIdx
            bWeights[vIdx] = bCoords[tIdx].get() if cupyFound else bCoords[tIdx]

    return bWeights, tIdxs


def computeVertexAlignmentError(vIdx, vert, gVertz, gStress, gEdges):
    nEdges = gEdges[np.any(gEdges == vIdx, axis=1)]
    neighborIdxs = nEdges[nEdges != vIdx]
    if len(neighborIdxs) == 0:
        return 0.0
    nDirs = normVec(gVertz[neighborIdxs] - vert)
    dots = np.abs(np.dot(gStress[vIdx], nDirs.T))
    return np.arccos(np.clip(dots, 0, 1).max(axis=0)).mean()


def _laplacian_position(vIdx, gVertz, gEdges):
    nEdges = gEdges[np.any(gEdges == vIdx, axis=1)]
    nIdxs = np.unique(nEdges[nEdges != vIdx])
    return gVertz[nIdxs].mean(axis=0)


def scoreQualityCandidate(vIdx, candidatePos, cells, gVertz, gStress, gEdges, alignWeight=0.5, regularityWeight=0.25):
    tVts = gVertz.copy()
    tVts[vIdx] = candidatePos
    nCells = ringNeighborElements(cells, [vIdx])
    msj_norm = float(np.clip(computeJacobians(tVts[nCells], True).min(), 0, 1))

    align_err = computeVertexAlignmentError(vIdx, candidatePos, tVts, gStress, gEdges)
    align_norm = 1.0 - float(np.clip(align_err / (np.pi / 2), 0, 1))

    nEdges = gEdges[np.any(gEdges == vIdx, axis=1)]
    nIdxs = np.unique(nEdges[nEdges != vIdx])
    lengths = norm(gVertz[nIdxs] - candidatePos)
    reg_norm = 1.0 / (1.0 + lengths.var()) if len(lengths) > 1 else 1.0

    w = alignWeight
    return (1 - w) * msj_norm + w * align_norm + regularityWeight * reg_norm


def refineVertexEnergy(vIdx, gVertz, cells, gStress, gEdges, alignWeight=0.5, regularityWeight=0.25, bounds=None):
    if not scipyFound:
        return gVertz[vIdx]

    nCells = ringNeighborElements(cells, [vIdx])
    x0 = gVertz[vIdx].astype(np.float64)
    x_lap = _laplacian_position(vIdx, gVertz, gEdges)

    w_align = alignWeight
    w_msj = (1 - alignWeight) * (1 - regularityWeight)
    w_reg = (1 - alignWeight) * regularityWeight

    def energy(x):
        tVts = gVertz.copy()
        tVts[vIdx] = x
        msjs = computeJacobians(tVts[nCells], True)
        e_msj = w_msj * np.sum((1 - msjs) ** 2)
        e_reg = w_reg * np.sum((x - x_lap) ** 2)
        e_align = w_align * computeVertexAlignmentError(vIdx, x, tVts, gStress, gEdges) ** 2
        return e_msj + e_reg + e_align

    if bounds is None:
        nIdxs = np.unique(gEdges[np.any(gEdges == vIdx, axis=1)].ravel())
        nIdxs = nIdxs[nIdxs != vIdx]
        pts = gVertz[nIdxs]
        bounds = list(zip(pts.min(axis=0), pts.max(axis=0)))

    res = scipy.optimize.minimize(energy, x0, method='L-BFGS-B', bounds=bounds)
    return res.x.astype(gVertz.dtype)

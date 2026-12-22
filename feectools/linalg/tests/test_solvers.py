
import logging

import cunumpy as xp
import pytest
from feectools.linalg.solvers import inverse
from feectools.linalg.stencil import StencilVectorSpace, StencilMatrix, StencilVector
from feectools.linalg.basic import LinearSolver
from feectools.ddm.cart import DomainDecomposition, CartDecomposition


def define_data_hermitian(n, p, dtype=float):
    domain_decomposition = DomainDecomposition([n - p], [False])
    cart = CartDecomposition(domain_decomposition, [n], [xp.array([0])], [xp.array([n - 1])], [p], [1])
    # ... Vector Spaces
    V = StencilVectorSpace(cart,dtype=dtype)
    e = V.ends[0]
    s = V.starts[0]

    # Build banded matrix with 2p+1 diagonals: must be symmetric and positive definite
    # Here we assign value 2*p on main diagonal and -1 on other diagonals
    if dtype==complex:
        factor=1+1j
    else:
        factor=1
    A = StencilMatrix(V, V)
    A[:, -p:0] = 1-1*factor
    A[:, 0:1] = 2 * p
    A[:, 1:p + 1] = 1-1*factor.conjugate()
    A.remove_spurious_entries()

    # Build exact solution
    xe = StencilVector(V)
    xe[s:e + 1] = factor*xp.random.random(e + 1 - s)
    return(V, A, xe)

def define_data(n, p, matrix_data, dtype=float):
    domain_decomposition = DomainDecomposition([n - p], [False])
    cart = CartDecomposition(domain_decomposition, [n], [xp.array([0])], [xp.array([n - 1])], [p], [1])
    # ... Vector Spaces
    V = StencilVectorSpace(cart, dtype=dtype)
    e = V.ends[0]
    s = V.starts[0]

    # Build banded matrix with 2p+1 diagonals: must be symmetric and positive definite
    # Here we assign value 2*p on main diagonal and -1 on other diagonals

    A = StencilMatrix(V, V)
    A[:, -p:0] = -matrix_data[0]
    A[:, 0:1] = matrix_data[1]
    A[:, 1:p + 1] = matrix_data[2]
    A.remove_spurious_entries()

    # Build exact solution
    xe = StencilVector(V)
    xe[s:e + 1] = xp.random.random(e + 1 - s)
    return(V, A, xe)


#===============================================================================
@pytest.mark.parametrize( 'n', [5, 10, 13] )
@pytest.mark.parametrize('p', [2, 3])
@pytest.mark.parametrize('dtype', [float])
@pytest.mark.parametrize('solver', ['cg', 'pcg', 'pcg_sr', 'bicg', 'bicgstab', 'pbicgstab', 'minres', 'lsmr', 'gmres', 'fcg', 'fgmres'])

def test_solver_tridiagonal(n, p, dtype, solver, verbose=False):

    #---------------------------------------------------------------------------
    # PARAMETERS
    #---------------------------------------------------------------------------

    if solver in ['bicg', 'bicgstab', 'pbicgstab', 'lsmr']:
        if dtype==complex:
            diagonals = [1-10j,6+9j,3+5j]
        else:
            diagonals = [1,6,3]
            
        if solver == 'pbicgstab' and dtype == complex:
            # pbicgstab only works for real matrices
            return
    elif solver in ['gmres', 'fgmres']:
        if dtype==complex:
            diagonals = [-7-2j,-6-2j,-1-10j]
        else:
            diagonals = [-7,-1,-3]

    if solver in ['cg', 'pcg', 'pcg_sr', 'minres', 'fcg']:
        # pcg runs with Jacobi preconditioner
        V, A, xe = define_data_hermitian(n, p, dtype=dtype)
        if solver == 'minres' and dtype == complex:
            # minres only works for real matrices
            return
    else:
        V, A, xe = define_data(n, p, diagonals, dtype=dtype)

    # Tolerance for success: 2-norm of error in solution
    tol = 1e-8

    #---------------------------------------------------------------------------
    # TEST
    #---------------------------------------------------------------------------
    if verbose:
        # Title
        print()
        print( "="*80 )
        print( f"SERIAL TEST: solve linear system A*x = b using {solver}")
        print( "="*80 )
        print()

    #Create the solvers
    if solver in ['pcg', 'pcg_sr', 'pbicgstab', 'fcg', 'fgmres']:
        pc = A.diagonal(inverse=True)
        solv = inverse(A, solver, pc=pc, tol=1e-13, recycle=True)
    else:
        solv = inverse(A, solver, tol=1e-13, recycle=True)
    solvt = solv.transpose()
    solvh = solv.H
    solv2 = inverse(A@A, solver, tol=1e-13, recycle=True) # Test solver of composition of operators

    # Manufacture right-hand-side vector from exact solution
    be  = A @ xe
    be2 = A @ be # Test solver with consecutive solves
    bet = A.T @ xe
    beh = A.H @ xe

    # Solve linear system
    # Assert x0 got updated correctly and is not the same object as the previous solution, but just a copy
    x = solv @ be
    info = solv.get_info()
    solv_x0 = solv._options["x0"]
    assert xp.array_equal(x.toarray(), solv_x0.toarray())
    assert x is not solv_x0

    x2 = solv @ be2
    solv_x0 = solv._options["x0"]
    assert xp.array_equal(x2.toarray(), solv_x0.toarray())
    assert x2 is not solv_x0

    xt = solvt.solve(bet)
    solvt_x0 = solvt._options["x0"]
    assert xp.array_equal(xt.toarray(), solvt_x0.toarray())
    assert xt is not solvt_x0

    xh = solvh.dot(beh)
    solvh_x0 = solvh._options["x0"]
    assert xp.array_equal(xh.toarray(), solvh_x0.toarray())
    assert xh is not solvh_x0

    if solver not in ['pcg', 'pcg_sr']:
        # PCG only works with operators with diagonal
        xc = solv2 @ be2
        solv2_x0 = solv2._options["x0"]
        assert xp.array_equal(xc.toarray(), solv2_x0.toarray())
        assert xc is not solv2_x0


    # Verify correctness of calculation: 2-norm of error
    b = A @ x
    b2 = A @ x2
    bt = A.T @ xt
    bh = A.H @ xh
    if solver not in ['pcg', 'pcg_sr']:
        bc = A @ A @ xc

    err = b - be
    err_norm = xp.linalg.norm( err.toarray() )
    err2 = b2 - be2
    err2_norm = xp.linalg.norm( err2.toarray() )
    errt = bt - bet
    errt_norm = xp.linalg.norm( errt.toarray() )
    errh = bh - beh
    errh_norm = xp.linalg.norm( errh.toarray() )

    if solver not in ['pcg', 'pcg_sr']: 
        errc = bc - be2
        errc_norm = xp.linalg.norm( errc.toarray() )

    #---------------------------------------------------------------------------
    # TERMINAL OUTPUT
    #---------------------------------------------------------------------------
    if verbose:
        print()
        print( 'A  =', A, sep='\n' )
        print( 'b  =', b )
        print( 'x  =', x )
        print( 'xe =', xe )
        print( 'info =', info )
        print()

        print( "-"*40 )
        print( f"2-norm of error in solution = {err_norm:.2e}" )
        if err_norm < tol:
            print( "PASSED" )
        else:
            print( "FAIL" )
        print( "-"*40 )

    #---------------------------------------------------------------------------
    # PYTEST
    #---------------------------------------------------------------------------
    # The lsmr solver does not consistently produce outputs x whose error ||Ax - b|| is less than tol.
    if solver != 'lsmr':
        assert err_norm < tol
        assert err2_norm < tol
        assert errt_norm < tol
        assert errh_norm < tol
        assert solver in ['pcg', 'pcg_sr'] or errc_norm < tol

# ===============================================================================
# SCRIPT FUNCTIONALITY

class _VariablePreconditioner:
    """A preconditioner that changes from one application to the next: a few steps of an inner Krylov solve on A
    (``pcg`` with the Jacobi preconditioner, or ``gmres``), i.e. a nonlinear approximation of the inverse of A."""

    def __init__(self, A, nsteps, solver):
        from feectools.linalg.basic import LinearOperator

        self.calls = 0
        kwargs = {"pc": A.diagonal(inverse=True)} if solver == "pcg" else {}
        inner = inverse(A, solver, tol=1e-14, maxiter=nsteps, **kwargs)
        outer = self

        class _Op(LinearOperator):
            domain = A.domain
            codomain = A.codomain
            dtype = A.dtype

            def dot(self, v, out=None):
                outer.calls += 1
                y = inner.dot(v)
                if out is not None:
                    y.copy(out=out)
                    return out
                return y

            def tosparse(self):
                raise NotImplementedError

            def toarray(self):
                raise NotImplementedError

            def transpose(self, conjugate=False):
                return self

        self.op = _Op()


@pytest.mark.parametrize('solver, kwargs', [('fcg', {}), ('fcg', {'truncation': 3}), ('fgmres', {}),
                                            ('fgmres', {'restart': 5})])
def test_flexible_solvers_variable_preconditioner(solver, kwargs):
    """The flexible solvers converge with a preconditioner that is itself a few steps of an inner Krylov solve (a
    nonlinear, varying approximation of the inverse), in fewer outer iterations than without preconditioner."""
    n, p = 60, 3
    if solver == 'fcg':
        # symmetric positive definite: -1 off the diagonal, 6.2 on it
        V, A, xe = define_data(n, p, [1, 6.2, -1])
        pc = _VariablePreconditioner(A, nsteps=10, solver='pcg')
    else:
        # non-symmetric, diagonally dominant: -1 below, 6.2 on and -0.5 above the diagonal
        V, A, xe = define_data(n, p, [1, 6.2, -0.5])
        pc = _VariablePreconditioner(A, nsteps=10, solver='gmres')
    b = A @ xe
    solv = inverse(A, solver, pc=pc.op, tol=1e-10, maxiter=500, **kwargs)
    x = solv.dot(b)
    info = solv.get_info()
    assert info['success'], info
    assert pc.calls >= info['niter']
    err = (A @ x - b).toarray()
    assert xp.linalg.norm(err) < 1e-9
    # the reported residual is the true residual
    assert abs(xp.linalg.norm(err) - info['res_norm']) <= 1e-6 * info['res_norm'] + 1e-14

    plain = inverse(A, solver, tol=1e-10, maxiter=500, **kwargs)
    plain.dot(b)
    assert plain.get_info()['success']
    assert info['niter'] < plain.get_info()['niter']

    # changing the size option later reallocates the buffers
    solv.set_options(**{'truncation' if solver == 'fcg' else 'restart': 7}, x0=V.zeros())
    solv.dot(b)
    assert solv.get_info()['success']


class _ZeroOnceIdentity:
    """Identity preconditioner, except that its ``zero_call``-th application returns zero (a breakdown of the
    search direction, p . A p = 0)."""

    def __init__(self, V, zero_call):
        from feectools.linalg.basic import LinearOperator

        self.calls = 0
        outer = self

        class _Op(LinearOperator):
            domain = V
            codomain = V
            dtype = V.dtype

            def dot(self, v, out=None):
                outer.calls += 1
                if out is None:
                    out = V.zeros()
                v.copy(out=out)
                if outer.calls == zero_call:
                    out *= 0.0
                return out

            def tosparse(self):
                raise NotImplementedError

            def toarray(self):
                raise NotImplementedError

            def transpose(self, conjugate=False):
                return self

        self.op = _Op()


@pytest.mark.parametrize('truncation', [1, 3])
def test_fcg_restart_after_breakdown(truncation):
    """A breakdown of the search direction (here a zero preconditioned residual) makes FCG restart from the true
    residual instead of stopping without success."""
    V, A, xe = define_data(60, 3, [1, 6.2, -1])
    b = A @ xe
    pc = _ZeroOnceIdentity(V, zero_call=3)
    solv = inverse(A, 'fcg', pc=pc.op, tol=1e-10, maxiter=500, truncation=truncation)
    x = solv.dot(b)
    info = solv.get_info()
    assert info['success'], info
    assert info['nrestart'] == 1, info
    true = xp.linalg.norm((A @ x - b).toarray())
    assert true < 1e-10
    assert abs(true - info['res_norm']) <= 1e-6 * info['res_norm'] + 1e-14


def test_fcg_stops_on_nan_preconditioner():
    """A preconditioner that returns NaN (e.g. a broken-down inner solve) is a breakdown: FCG keeps the iterate,
    finds no reduction of the true residual and stops at once, without success (instead of running to maxiter)."""
    from feectools.linalg.basic import LinearOperator

    V, A, xe = define_data(60, 3, [1, 6.2, -1])
    b = A @ xe

    class _NaN(LinearOperator):
        domain = V
        codomain = V
        dtype = V.dtype

        def dot(self, v, out=None):
            out = V.zeros() if out is None else out
            out._data[...] = xp.nan
            return out

        def tosparse(self):
            raise NotImplementedError

        def toarray(self):
            raise NotImplementedError

        def transpose(self, conjugate=False):
            return self

    solv = inverse(A, 'fcg', pc=_NaN(), tol=1e-10, maxiter=500)
    x = solv.dot(b)
    info = solv.get_info()
    assert not info['success'], info
    assert info['niter'] <= 2, info
    assert xp.isfinite(info['res_norm'])
    assert xp.all(xp.isfinite(x.toarray()))


@pytest.mark.parametrize('solver', ['cg', 'pcg', 'pcg_sr'])
def test_pcg_maxiter_one(solver):
    """maxiter = 1 (only the initial residual) is a valid option."""
    V, A, xe = define_data(20, 2, [1, 6.2, -1])
    b = A @ xe
    kwargs = {} if solver == 'cg' else {'pc': A.diagonal(inverse=True)}
    solv = inverse(A, solver, tol=1e-10, maxiter=1, **kwargs)
    solv.dot(b)
    assert solv.get_info()['niter'] == 1


def test_fcg_reports_true_residual():
    """Ill-conditioned matrix and a tolerance near the attainable accuracy: the recursive residual drifts from the
    true residual, and FCG reports success only if the true residual meets the tolerance (restarting from it if
    needed); the reported residual is the true one."""
    n = 1000
    V, A, _ = define_data(n, 1, [1.0, 2.0, -1.0])
    xe = V.zeros()
    xe[:] = 1.0
    b = A @ xe
    tol = 1e-14 * xp.sqrt(b.inner(b))
    solv = inverse(A, 'fcg', tol=tol, maxiter=5 * n)
    x = solv.dot(b)
    info = solv.get_info()
    true = xp.linalg.norm((A @ x - b).toarray())
    assert abs(true - info['res_norm']) <= 1e-6 * info['res_norm']
    assert info['success'] == (true < tol), (info, true, tol)


@pytest.mark.parametrize('solver', ['cg', 'pcg', 'pcg_sr', 'bicg', 'bicgstab', 'pbicgstab', 'minres', 'lsmr', 'gmres',
                                    'fcg', 'fgmres'])
def test_solver_logging(solver, caplog):
    """Residuals and a summary at DEBUG on the logger feectools.linalg.solvers; a WARNING for a solve that does not
    converge, unless warn=False; nothing at all above DEBUG for a converged solve."""
    V, A, xe = define_data(20, 2, [1, 6.2, -1])  # symmetric positive definite
    b = A @ xe
    kwargs = {'pc': A.diagonal(inverse=True)} if solver in ['pcg', 'pcg_sr', 'pbicgstab', 'fcg', 'fgmres'] else {}
    name = 'feectools.linalg.solvers'

    # converged solve: table and summary at DEBUG, no warning
    with caplog.at_level(logging.DEBUG, logger=name):
        solv = inverse(A, solver, tol=1e-10, maxiter=200, **kwargs)
        solv.dot(b)
    assert solv.get_info()['success']
    records = [r for r in caplog.records if r.name == name]
    assert any('L2-norm of residual' in r.getMessage() for r in records)
    assert any('success = True' in r.getMessage() for r in records)
    assert all(r.levelno == logging.DEBUG for r in records)

    # non-converged solve: WARNING (also at the default level WARNING), none with warn=False
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=name):
        solv = inverse(A, solver, tol=1e-30, maxiter=2, **kwargs)
        solv.dot(b)
    assert not solv.get_info()['success']
    assert [r.levelno for r in caplog.records if r.name == name] == [logging.WARNING]
    assert 'did not converge' in caplog.records[0].getMessage()

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=name):
        solv = inverse(A, solver, tol=1e-30, maxiter=2, warn=False, **kwargs)
        solv.dot(b)
    assert all(r.levelno == logging.DEBUG for r in caplog.records if r.name == name)


def test_solver_verbose_removed():
    """The option verbose was replaced by logging."""
    V, A, _ = define_data_hermitian(10, 2)
    with pytest.raises(TypeError):
        inverse(A, 'cg', verbose=True)


#===============================================================================

if __name__ == "__main__":
    import sys
    pytest.main( sys.argv )


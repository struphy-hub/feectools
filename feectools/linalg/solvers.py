# coding: utf-8
"""
This module provides iterative solvers and preconditioners.

"""
import logging

import cunumpy as xp
import numpy as np
from math import sqrt, inf

from feectools.utilities.utils  import is_real
from feectools.linalg.utilities import _sym_ortho
from feectools.linalg.basic     import (Vector, LinearOperator,
        InverseLinearOperator, IdentityOperator, ScaledLinearOperator)
from feectools.linalg.block import BlockVector, BlockVectorSpace


# Logging: the solvers log on this module logger ("feectools.linalg.solvers"); the application decides through
# its handlers and logger levels what is printed and where (e.g. on MPI rank 0 only).
# - DEBUG: the residual of every iteration (a table) and a summary of every solve (see `_log_result`);
# - WARNING: a solve that did not reach the tolerance (unless the solver option `warn` is False).
# `logger.isEnabledFor(logging.DEBUG)` tells whether a DEBUG record would be handled by this logger (its effective
# level, i.e. its own level or that of the nearest parent with one set, is DEBUG or lower). Each solve checks it once,
# before the iterations, and stores it in `log_iterations`: the table lines are only formatted if it is True. That
# matters because the arguments of `logger.debug(...)` are evaluated before the call: the residual norm of an
# iteration would otherwise be computed and, with device data, copied to the host in every iteration, also when
# the record is then discarded. The logger level is the same on all MPI ranks; the residual norms are already
# global, so logging adds no communication.
logger = logging.getLogger(__name__)

__all__ = (
    'inverse',
    'ConjugateGradient',
    'PConjugateGradient',
    'PConjugateGradientSingleReduction',
    'BiConjugateGradient',
    'BiConjugateGradientStabilized',
    'PBiConjugateGradientStabilized',
    'MinimumResidual',
    'LSMR',
    'GMRES',
    'FlexibleConjugateGradient',
    'FGMRES',
)

#===============================================================================
# Scalars on the device
#
# On the CuPy backend `Vector.inner` returns a 0-d device array. The Krylov
# solvers below (CG, PCG, BiCG, BiCGStab, PBiCGStab) keep their step sizes
# (alpha, beta, omega, ...) on the device: arithmetic with 0-d device arrays
# and `axpy` with a device scalar do not copy to the host. The only copy per
# iteration is the 8-byte residual norm of the convergence test, made explicit
# with `_host`. MINRES, LSMR and the Uzawa solver do their scalar recurrences
# on the host and copy every inner product (as before). On the NumPy backend
# nothing changes: both helpers return their argument as it is.
#===============================================================================
def _host(s):
    """A device scalar (0-d CuPy array) as a NumPy scalar (one copy to the host); anything else unchanged."""
    return xp.to_numpy(s)[()] if xp.is_gpu(s) else s


def _inner_products(*pairs):
    """The inner products ``x.inner(y)`` of the ``(x, y)`` pairs, with one reduction.

    Each inner product of distributed vectors is otherwise one Allreduce (one per block for block
    vectors) and, with device data, one synchronization and copy to the host. Here the local
    contributions (``space.inner_local``) are collected, copied to the host together (one
    synchronization) and reduced with a single Allreduce on the spaces' communicator (if any).
    The results are host scalars, also for device data: the solver's vector updates (axpy) take
    their coefficient by value, so a device scalar would be copied to the host at every update.
    Vectors whose spaces do not provide ``inner_local`` / ``inner_comm`` (or whose blocks do not
    share one communicator) use ``x.inner(y)`` as before.
    """
    try:
        comms = {id(x.space.inner_comm) for x, _ in pairs}
        if isinstance(pairs[0][0].space, BlockVectorSpace):
            comms |= {id(Vi.inner_comm) for x, _ in pairs for Vi in x.space.spaces}
        comm = pairs[0][0].space.inner_comm
        local = [x.space.inner_local(x, y) for x, y in pairs]
    except AttributeError:
        return [_host(x.inner(y)) for x, y in pairs]
    if len(comms) != 1:
        return [_host(x.inner(y)) for x, y in pairs]

    if any(xp.is_gpu(v) for v in local):
        values = xp.to_numpy(xp.stack([xp.asarray(v) for v in local]))  # one copy to the host
    else:
        values = np.array(local)
    if comm is not None and comm.Get_size() > 1:
        from maybempi import MPI
        comm.Allreduce(MPI.IN_PLACE, values, op=MPI.SUM)
    return [values[i] for i in range(len(pairs))]


def _sqrt(s):
    """Square root that keeps a device scalar on the device; `math.sqrt` for host scalars."""
    return xp.sqrt(s) if xp.is_gpu(s) else sqrt(s)


def _log_result(solver):
    """Log the outcome of the last solve of `solver` (its ``_info``) on the module logger.

    A summary (iterations, success, residual norm) at DEBUG level, and a WARNING if the solve did not
    reach the tolerance and the solver option ``warn`` is True. Run on all ranks: the info is the same
    everywhere, which ranks print is decided by the handlers of the application.
    """
    info = solver._info
    success = bool(_host(info['success']))
    if not logger.isEnabledFor(logging.DEBUG) and (success or not solver._options.get('warn', True)):
        return
    name = type(solver).__name__
    niter = int(info['niter'])
    res_norm = float(_host(info['res_norm']))
    logger.debug("%s: niter = %d, success = %s, res_norm = %.3e", name, niter, success, res_norm)
    if not success and solver._options.get('warn', True):
        logger.warning("%s did not converge: res_norm = %.3e after %d iterations (tol = %s, maxiter = %s)",
                       name, res_norm, niter, solver._options.get('tol'), solver._options.get('maxiter'))

#===============================================================================
def inverse(A, solver, **kwargs):
    """
    A function to create objects of all InverseLinearOperator subclasses.

    These are, as of June 06, 2023:
    ConjugateGradient, PConjugateGradient, BiConjugateGradient,
    BiConjugateGradientStabilized, MinimumResidual, LSMR, GMRES.

    The kwargs given must be compatible with the chosen solver subclass.
    
    Parameters
    ----------
    A : feectools.linalg.basic.LinearOperator
        Left-hand-side matrix A of linear system; individual entries A[i,j]
        can't be accessed, but A has 'shape' attribute and provides 'dot(p)'
        function (e.g. a matrix-vector product A*p).

    solver : str
        Preferred iterative solver. Options are: 'cg', 'pcg', 'pcg_sr', 'bicg',
        'bicgstab', 'pbicgstab', 'minres', 'lsmr', 'gmres', 'fcg', 'fgmres'
        (the last two accept a preconditioner that changes between applications).

    Returns
    -------
    obj : feectools.linalg.basic.InverseLinearOperator
        A linear operator acting as the inverse of A, of the chosen subclass
        (for example feectools.linalg.solvers.ConjugateGradient).

    """

    # Map each possible value of the `solver` string with a specific
    # `InverseLinearOperator` subclass in this module:
    solvers_dict = {
        'cg'       : ConjugateGradient,
        'pcg'      : PConjugateGradient,
        'pcg_sr'   : PConjugateGradientSingleReduction,
        'bicg'     : BiConjugateGradient,
        'bicgstab' : BiConjugateGradientStabilized,
        'pbicgstab': PBiConjugateGradientStabilized,
        'minres'   : MinimumResidual,
        'lsmr'     : LSMR,
        'gmres'    : GMRES,
        'fcg'      : FlexibleConjugateGradient,
        'fgmres'   : FGMRES,
        'uzawa'    : UzawaSolver,
        'schur'    : SchurComplementSolver 
    }

    # Check solver input
    if solver not in solvers_dict:
        raise ValueError(f"Required solver '{solver}' not understood.")

    assert isinstance(A, LinearOperator)

    if isinstance(A, IdentityOperator):
        return A
    # elif isinstance(A, ScaledLinearOperator):
    #     return ScaledLinearOperator(domain=A.codomain, codomain=A.domain, c=1/A.scalar, A=inverse(A, solver, **kwargs))
    elif isinstance(A, InverseLinearOperator):
        return A.linop

    # Instantiate object of correct solver class
    cls = solvers_dict[solver]
    obj = cls(A, **kwargs)

    return obj

#===============================================================================
class ConjugateGradient(InverseLinearOperator):
    """
    Conjugate Gradient (CG).

    A LinearOperator subclass. Objects of this class are meant to be created using :func:~`solvers.inverse`.
    The .dot (and also the .solve) function are based on the 
    Conjugate gradient algorithm for solving linear system Ax=b.
    Implementation from [1], page 137.

    Parameters
    ----------
    A : feectools.linalg.basic.LinearOperator
        Left-hand-side matrix A of linear system; individual entries A[i,j]
        can't be accessed, but A has 'shape' attribute and provides 'dot(p)'
        function (i.e. matrix-vector product A*p).

    x0 : feectools.linalg.basic.Vector
        First guess of solution for iterative solver (optional).

    tol : float
        Absolute tolerance for L2-norm of residual r = A*x - b.

    maxiter : int
        Maximum number of iterations.

    warn : bool
        If True (default), a solve that stops without reaching the tolerance logs a WARNING on the
        logger ``feectools.linalg.solvers``. Set it to False for intentionally inexact solves (e.g. an
        inner solve with a small ``maxiter``). The residual of each iteration and a summary of each
        solve are logged at DEBUG level.

    recycle : bool
        Stores a copy of the output in x0 to speed up consecutive calculations of slightly altered linear systems

    References
    ----------
    [1] A. Maister, Numerik linearer Gleichungssysteme, Springer ed. 2015.

    """
    def __init__(self, A, *, x0=None, tol=1e-6, maxiter=1000, warn=True, recycle=False):

        self._options = {"x0":x0, "tol":tol, "maxiter":maxiter, "warn": warn, "recycle":recycle}
        
        super().__init__(A, **self._options)
        
        self._tmps = {key: self.domain.zeros() for key in ("v", "r", "p")}
        self._info = None

    def solve(self, b, out=None):
        """
        Conjugate gradient algorithm for solving linear system Ax=b.
        Only working if A is an hermitian and positive-definite linear operator.
        Implementation from [1], page 137.
        Info can be accessed using get_info(), see :func:~`basic.InverseLinearOperator.get_info`.

        Parameters
        ----------
        b : feectools.linalg.basic.Vector
            Right-hand-side vector of linear system Ax = b. Individual entries b[i] need
            not be accessed, but b has 'shape' attribute and provides 'copy()' and
            'inner(p)' functions (b.inner(p) is the vector inner product b*p); moreover,
            scalar multiplication and sum operations are available.

        out : feectools.linalg.basic.Vector | NoneType
            The output vector, or None (optional).

        Returns
        -------
        x : feectools.linalg.basic.Vector
            Numerical solution of the linear system. To check the convergence of the solver,
            use the method InverseLinearOperator.get_info().

        References
        ----------
        [1] A. Maister, Numerik linearer Gleichungssysteme, Springer ed. 2015.

        """

        A = self._A
        domain = self._domain
        codomain = self._codomain
        options = self._options
        x0 = options["x0"]
        tol = options["tol"]
        maxiter = options["maxiter"]
        # residual table only if DEBUG records are handled (checked once per solve, see the module logger)
        log_iterations = logger.isEnabledFor(logging.DEBUG)
        recycle = options["recycle"]
        
        assert isinstance(b, Vector)
        assert b.space is domain

        # First guess of solution
        if out is not None:
            assert isinstance(out, Vector)
            assert out.space is codomain

        x = x0.copy(out=out)

        # Extract local storage
        v = self._tmps["v"]
        r = self._tmps["r"]
        p = self._tmps["p"]

        # First values
        A.dot(x, out=v)
        b.copy(out=r)
        r -= v
        am = r.inner(r).real
        r.copy(out=p)

        tol_sqr = tol**2

        if log_iterations:
            logger.debug( "CG solver:" )
            logger.debug( "+---------+---------------------+")
            logger.debug( "+ Iter. # | L2-norm of residual |")
            logger.debug( "+---------+---------------------+")
            template = "| {:7d} | {:19.2e} |"
            logger.debug(template.format(1, sqrt(_host(am))))

        # Iterate to convergence (m = 1 is the initial residual, also the count for maxiter = 1)
        m = 1
        for m in range(2, maxiter+1):
            # the only copy to the host per iteration (with device vectors)
            if _host(am) < tol_sqr:
                m -= 1
                break
            A.dot(p, out=v)
            l   = am / v.inner(p)

            x.mul_iadd(l, p)  # this is x += l*p
            r.mul_iadd(-l, v) # this is r -= l*v

            am1 = r.inner(r).real
            p  *= (am1/am)
            p  += r
            am  = am1
            if log_iterations:
                logger.debug(template.format(m, sqrt(_host(am))))

        if log_iterations:
            logger.debug( "+---------+---------------------+")

        # Convergence information
        am = _host(am)
        self._info = {'niter': m, 'success': am < tol_sqr, 'res_norm': sqrt(am) }
        _log_result(self)

        if recycle:
            x.copy(out=self._options["x0"])

        return x

    def dot(self, b, out=None):
        return self.solve(b, out=out)

#===============================================================================
class PConjugateGradient(InverseLinearOperator):
    """
    Preconditioned Conjugate Gradient (PCG).

    A LinearOperator subclass. Objects of this class are meant to be created using :func:~`solvers.inverse`.
    The .dot (and also the .solve) function are based on a preconditioned conjugate gradient method.
    The Preconditioned Conjugate Gradient (PCG) algorithm solves the linear
    system A x = b where A is a symmetric and positive-definite matrix, i.e.
    A = A^T and y A y > 0 for any vector y. The preconditioner P is a matrix
    which approximates the inverse of A. The algorithm assumes that P is also
    symmetric and positive definite.

    Since this is a matrix-free iterative method, both A and P are provided as
    `LinearOperator` objects which must implement the `dot` method.

    Parameters
    ----------
    A : feectools.linalg.basic.LinearOperator
        Left-hand-side matrix A of the linear system. This should be symmetric
        and positive definite.

    pc: feectools.linalg.basic.LinearOperator
        Preconditioner which should approximate the inverse of A (optional).
        Like A, the preconditioner should be symmetric and positive definite.

    x0 : feectools.linalg.basic.Vector
        First guess of solution for iterative solver (optional).

    tol : float
        Absolute tolerance for L2-norm of residual r = A x - b. (Default: 1e-6)

    maxiter: int
        Maximum number of iterations. (Default: 1000)

    warn : bool
        If True (default), a solve that stops without reaching the tolerance logs a WARNING on the
        logger ``feectools.linalg.solvers``. Set it to False for intentionally inexact solves (e.g. an
        inner solve with a small ``maxiter``). The residual of each iteration and a summary of each
        solve are logged at DEBUG level.

    recycle : bool
        If True, a copy of the output is stored in x0 to speed up consecutive
        calculations of slightly altered linear systems. (Default: False)

    """
    def __init__(self, A, *, pc=None, x0=None, tol=1e-6, maxiter=1000, warn=True, recycle=False):

        self._options = {"x0":x0, "pc":pc, "tol":tol, "maxiter":maxiter, "warn": warn, "recycle":recycle}
        
        super().__init__(A, **self._options)
        
        if pc is None:
            self._options['pc'] = IdentityOperator(self.domain)
        else:
            assert isinstance(pc, LinearOperator)
            
        tmps_codomain = {key: self.codomain.zeros() for key in ("p", "s")}
        tmps_domain = {key: self.domain.zeros() for key in ("v", "r")}
        self._tmps = {**tmps_codomain, **tmps_domain}
        self._info = None

    def solve(self, b, out=None):
        """
        Preconditioned Conjugate Gradient (PCG) solves the symetric positive definte
        system Ax = b. It assumes that pc.dot(r) returns the solution to Ps = r,
        where P is positive definite.
        Info can be accessed using get_info(), see :func:~`basic.InverseLinearOperator.get_info`.

        Parameters
        ----------
        b : feectools.linalg.stencil.StencilVector
            Right-hand-side vector of linear system.

        out : feectools.linalg.basic.Vector | NoneType
            The output vector, or None (optional).

        Returns
        -------
        x : feectools.linalg.basic.Vector
            Numerical solution of the linear system. To check the convergence of the solver,
            use the method InverseLinearOperator.get_info().

        """

        A = self._A
        domain = self._domain
        codomain = self._codomain
        options = self._options
        x0 = options["x0"]
        pc = options["pc"]
        tol = options["tol"]
        maxiter = options["maxiter"]
        # residual table only if DEBUG records are handled (checked once per solve, see the module logger)
        log_iterations = logger.isEnabledFor(logging.DEBUG)
        recycle = options["recycle"]

        assert isinstance(b, Vector)
        assert b.space is domain
    
        assert isinstance(pc, LinearOperator)

        # First guess of solution
        if out is not None:
            assert isinstance(out, Vector)
            assert out.space is codomain

        x = x0.copy(out=out)

        # Extract local storage
        v = self._tmps["v"]
        r = self._tmps["r"]
        p = self._tmps["p"]
        s = self._tmps["s"]

        # First values (r.r and s.r with one reduction, as host scalars)
        A.dot(x, out=v)
        b.copy(out=r)
        r       -= v
        pc.dot(r, out=s)
        nrmr_sqr, am = _inner_products((r, r), (s, r))
        nrmr_sqr = nrmr_sqr.real
        s.copy(out=p)

        tol_sqr  = tol**2

        if log_iterations:
            logger.debug( "Pre-conditioned CG solver:" )
            logger.debug( "+---------+---------------------+")
            logger.debug( "+ Iter. # | L2-norm of residual |")
            logger.debug( "+---------+---------------------+")
            template = "| {:7d} | {:19.2e} |"
            logger.debug( template.format(1, sqrt(_host(nrmr_sqr))))

        # Iterate to convergence (k = 1 is the initial residual, also the count for maxiter = 1)
        k = 1
        for k in range(2, maxiter+1):

            # the only copy to the host per iteration (with device vectors)
            if _host(nrmr_sqr) < tol_sqr:
                k -= 1
                break

            v  = A.dot(p, out=v)
            # v.p as a device scalar (no copy to the host: axpy takes it on the device); the host copy of the
            # iteration is the one of r.r and s.r below
            l  = am / v.inner(p)

            x.mul_iadd(l, p) # this is x += l*p
            r.mul_iadd(-l, v) # this is r -= l*v

            # r.r and s.r with one reduction
            pc.dot(r, out=s)
            nrmr_sqr, am1 = _inner_products((r, r), (s, r))
            nrmr_sqr = nrmr_sqr.real

            # we are computing p = (am1 / am) * p + s by using axpy on s and exchanging the arrays
            s.mul_iadd((am1/am), p)
            s, p = p, s

            am  = am1

            if log_iterations:
                logger.debug( template.format(k, sqrt(_host(nrmr_sqr))))

        if log_iterations:
            logger.debug( "+---------+---------------------+")

        # Convergence information
        nrmr_sqr = _host(nrmr_sqr)
        self._info = {'niter': k, 'success': nrmr_sqr < tol_sqr, 'res_norm': sqrt(nrmr_sqr) }
        _log_result(self)

        if recycle:
            x.copy(out=self._options["x0"])

        return x

    def dot(self, b, out=None):
        return self.solve(b, out=out)

#===============================================================================
class PConjugateGradientSingleReduction(PConjugateGradient):
    """
    Preconditioned Conjugate Gradient with one reduction per iteration (Chronopoulos-Gear variant).

    Mathematically the same iterates as :class:`PConjugateGradient`, but all inner products of an
    iteration, ``(r, u)``, ``(w, u)`` and ``(r, r)`` with ``u = P r`` and ``w = A u``, are computed
    together, so with distributed vectors each iteration has one Allreduce (and with device data one
    synchronization) instead of two. ``A p`` is then not computed but updated by the recurrence
    ``s = w + beta * s``, which costs one more vector update and two more work vectors per
    iteration. Use it when the global reductions dominate, e.g. many MPI ranks or GPUs; the
    residual can drift from ``b - A x`` at round-off level, which matters only for tolerances near
    machine precision.

    Same parameters as :class:`PConjugateGradient`; select it with ``inverse(A, 'pcg_sr', ...)``.

    References
    ----------
    A. T. Chronopoulos and C. W. Gear, s-step iterative methods for symmetric linear systems,
    J. Comput. Appl. Math. 25 (1989), 153-168.
    """
    def __init__(self, A, *, pc=None, x0=None, tol=1e-6, maxiter=1000, warn=True, recycle=False):

        super().__init__(A, pc=pc, x0=x0, tol=tol, maxiter=maxiter, warn=warn, recycle=recycle)

        self._tmps["u"] = self.codomain.zeros()
        self._tmps["w"] = self.domain.zeros()

    def solve(self, b, out=None):
        """
        Solve the symmetric positive definite system Ax = b, see :meth:`PConjugateGradient.solve`.
        Info can be accessed using get_info(), see :func:~`basic.InverseLinearOperator.get_info`.

        Parameters
        ----------
        b : feectools.linalg.basic.Vector
            Right-hand-side vector of linear system.

        out : feectools.linalg.basic.Vector | NoneType
            The output vector, or None (optional).

        Returns
        -------
        x : feectools.linalg.basic.Vector
            Numerical solution of the linear system.
        """

        A = self._A
        options = self._options
        pc = options["pc"]
        tol = options["tol"]
        maxiter = options["maxiter"]
        # residual table only if DEBUG records are handled (checked once per solve, see the module logger)
        log_iterations = logger.isEnabledFor(logging.DEBUG)

        assert isinstance(b, Vector)
        assert b.space is self._domain
        assert isinstance(pc, LinearOperator)
        if out is not None:
            assert isinstance(out, Vector)
            assert out.space is self._codomain

        x = options["x0"].copy(out=out)

        # p: search direction, s = A p, u = P r, w = A u
        r = self._tmps["r"]
        p = self._tmps["p"]
        s = self._tmps["s"]
        u = self._tmps["u"]
        w = self._tmps["w"]
        v = self._tmps["v"]

        A.dot(x, out=v)
        b.copy(out=r)
        r -= v
        pc.dot(r, out=u)
        A.dot(u, out=w)
        nrmr_sqr, gamma, delta = _inner_products((r, r), (u, r), (w, u))
        nrmr_sqr = nrmr_sqr.real

        tol_sqr = tol**2

        if log_iterations:
            logger.debug( "Pre-conditioned CG solver (single reduction):" )
            logger.debug( "+---------+---------------------+")
            logger.debug( "+ Iter. # | L2-norm of residual |")
            logger.debug( "+---------+---------------------+")
            template = "| {:7d} | {:19.2e} |"
            logger.debug( template.format(1, sqrt(nrmr_sqr)))

        beta = 0.0
        alpha = 0.0
        # k = 1 is the initial residual, also the count for maxiter = 1
        k = 1
        for k in range(2, maxiter+1):

            if nrmr_sqr < tol_sqr:
                k -= 1
                break

            if k == 2:
                alpha = gamma / delta
                u.copy(out=p)
                w.copy(out=s)
            else:
                alpha = gamma / (delta - beta * gamma / alpha)
                # p = u + beta * p and s = w + beta * s, by axpy on u and w and exchanging the arrays
                u.mul_iadd(beta, p)
                u, p = p, u
                w.mul_iadd(beta, s)
                w, s = s, w

            x.mul_iadd(alpha, p)
            r.mul_iadd(-alpha, s)

            pc.dot(r, out=u)
            A.dot(u, out=w)
            gamma_old = gamma
            nrmr_sqr, gamma, delta = _inner_products((r, r), (u, r), (w, u))
            nrmr_sqr = nrmr_sqr.real
            beta = gamma / gamma_old

            if log_iterations:
                logger.debug( template.format(k, sqrt(nrmr_sqr)))

        if log_iterations:
            logger.debug( "+---------+---------------------+")

        # keep the exchanged arrays for the next solve
        self._tmps.update(p=p, s=s, u=u, w=w)

        self._info = {'niter': k, 'success': nrmr_sqr < tol_sqr, 'res_norm': sqrt(nrmr_sqr) }
        _log_result(self)

        if options["recycle"]:
            x.copy(out=options["x0"])

        return x

#===============================================================================
class BiConjugateGradient(InverseLinearOperator):
    """
    Biconjugate Gradient (BiCG).

    A LinearOperator subclass. Objects of this class are meant to be created using :func:~`solvers.inverse`.
    The .dot (and also the .solve) function are based on the 
    Biconjugate gradient (BCG) algorithm for solving linear system Ax=b.
    Implementation from [1], page 175.

    Parameters
    ----------
    A : feectools.linalg.basic.LinearOperator
        Left-hand-side matrix A of linear system; individual entries A[i,j]
        can't be accessed, but A has 'shape' attribute and provides 'dot(p)'
        function (i.e. matrix-vector product A*p).

    x0 : feectools.linalg.basic.Vector
        First guess of solution for iterative solver (optional).

    tol : float
        Absolute tolerance for 2-norm of residual r = A*x - b.

    maxiter: int
        Maximum number of iterations.

    warn : bool
        If True (default), a solve that stops without reaching the tolerance logs a WARNING on the
        logger ``feectools.linalg.solvers``. Set it to False for intentionally inexact solves (e.g. an
        inner solve with a small ``maxiter``). The residual of each iteration and a summary of each
        solve are logged at DEBUG level.

    recycle : bool
        Stores a copy of the output in x0 to speed up consecutive calculations of slightly altered linear systems

    References
    ----------
    [1] A. Maister, Numerik linearer Gleichungssysteme, Springer ed. 2015.

    """
    def __init__(self, A, *, x0=None, tol=1e-6, maxiter=1000, warn=True, recycle=False):

        self._options = {"x0":x0, "tol":tol, "maxiter":maxiter, "warn": warn, "recycle":recycle}
        
        super().__init__(A, **self._options)
        
        self._Ah = A.H
        self._tmps = {key: self.domain.zeros() for key in ("v", "r", "p", "vs", "rs", "ps")}
        self._info = None

    def solve(self, b, out=None):
        """
        Biconjugate gradient (BCG) algorithm for solving linear system Ax=b.
        Implementation from [1], page 175.
        Info can be accessed using get_info(), see :func:~`basic.InverseLinearOperator.get_info`.
        ToDo: Add optional preconditioner

        Parameters
        ----------
        b : feectools.linalg.basic.Vector
            Right-hand-side vector of linear system. Individual entries b[i] need
            not be accessed, but b has 'shape' attribute and provides 'copy()' and
            'inner(p)' functions (b.inner(p) is the vector inner product b*p); moreover,
            scalar multiplication and sum operations are available.

        out : feectools.linalg.basic.Vector | NoneType
            The output vector, or None (optional).

        Returns
        -------
        x : feectools.linalg.basic.Vector
            Numerical solution of linear system. To check the convergence of the solver,
            use the method InverseLinearOperator.get_info().

        References
        ----------
        [1] A. Maister, Numerik linearer Gleichungssysteme, Springer ed. 2015.

        """
        A = self._A
        Ah = self._Ah
        domain = self._domain
        codomain = self._codomain
        options = self._options
        x0 = options["x0"]
        tol = options["tol"]
        maxiter = options["maxiter"]
        # residual table only if DEBUG records are handled (checked once per solve, see the module logger)
        log_iterations = logger.isEnabledFor(logging.DEBUG)
        recycle = options["recycle"]

        assert isinstance(b, Vector)
        assert b.space is domain

        # First guess of solution
        if out is not None:
            assert isinstance(out, Vector)
            assert out.space is codomain

        x = x0.copy(out=out)

        # Extract local storage
        v = self._tmps["v"]
        r = self._tmps["r"]
        p = self._tmps["p"]
        vs = self._tmps["vs"]
        rs = self._tmps["rs"]
        ps = self._tmps["ps"]

        # First values
        A.dot(x, out=v)
        b.copy(out=r)
        r -= v
        r.copy(out=p)
        v *= 0

        r.copy(out=rs)
        p.copy(out=ps)
        v.copy(out=vs)

        res_sqr = r.inner(r).real
        tol_sqr = tol**2

        if log_iterations:
            logger.debug( "BiCG solver:" )
            logger.debug( "+---------+---------------------+")
            logger.debug( "+ Iter. # | L2-norm of residual |")
            logger.debug( "+---------+---------------------+")
            template = "| {:7d} | {:19.2e} |"

        # Iterate to convergence
        for m in range(1, maxiter + 1):

            # the only copy to the host per iteration (with device vectors)
            if _host(res_sqr) < tol_sqr:
                m -= 1
                break

            #-----------------------
            # MATRIX-VECTOR PRODUCTS
            #-----------------------
            A.dot(p, out=v)
            Ah.dot(ps, out=vs)
            #-----------------------

            # c := (rs, r)
            c = rs.inner(r)

            # a := (rs, r) / (ps, v)
            a = c / ps.inner(v)

            #-----------------------
            # SOLUTION UPDATE
            #-----------------------
            # x := x + a*p
            x.mul_iadd(a, p)
            #-----------------------

            # r := r - a*v
            r.mul_iadd(-a, v)

            # rs := rs - conj(a)*vs
            rs.mul_iadd(-a.conjugate(), vs)

            # ||r||_2 := (r, r)
            res_sqr = r.inner(r).real

            # b := (rs, r)_{m+1} / (rs, r)_m
            b = rs.inner(r) / c

            # p := r + b*p
            p *= b
            p += r

            # ps := rs + conj(b)*ps
            ps *= b.conj()
            ps += rs

            if log_iterations:
                logger.debug( template.format(m, sqrt(_host(res_sqr))) )

        if log_iterations:
            logger.debug( "+---------+---------------------+")

        # Convergence information
        res_sqr = _host(res_sqr)
        self._info = {'niter': m, 'success': res_sqr < tol_sqr, 'res_norm': sqrt(res_sqr)}
        _log_result(self)

        if recycle:
            x.copy(out=self._options["x0"])

        return x

    def dot(self, b, out=None):
        return self.solve(b, out=out)

#===============================================================================
class BiConjugateGradientStabilized(InverseLinearOperator):
    """
    Biconjugate Gradient Stabilized (BiCGStab).

    A LinearOperator subclass. Objects of this class are meant to be created using :func:~`solvers.inverse`.
    The .dot (and also the .solve) function are based on the
    Biconjugate gradient Stabilized (BCGSTAB) algorithm for solving linear system Ax=b.
    Implementation from [1], page 175.

    Parameters
    ----------
    A : feectools.linalg.basic.LinearOperator
        Left-hand-side matrix A of linear system; individual entries A[i,j]
        can't be accessed, but A has 'shape' attribute and provides 'dot(p)'
        function (i.e. matrix-vector product A*p).

    x0 : feectools.linalg.basic.Vector
        First guess of solution for iterative solver (optional).

    tol : float
        Absolute tolerance for 2-norm of residual r = A*x - b.

    maxiter: int
        Maximum number of iterations.

    warn : bool
        If True (default), a solve that stops without reaching the tolerance logs a WARNING on the
        logger ``feectools.linalg.solvers``. Set it to False for intentionally inexact solves (e.g. an
        inner solve with a small ``maxiter``). The residual of each iteration and a summary of each
        solve are logged at DEBUG level.

    recycle : bool
        Stores a copy of the output in x0 to speed up consecutive calculations of slightly altered linear systems

    References
    ----------
    [1] A. Maister, Numerik linearer Gleichungssysteme, Springer ed. 2015.

    """
    def __init__(self, A, *, x0=None, tol=1e-6, maxiter=1000, warn=True, recycle=False):

        self._options = {"x0": x0, "tol": tol, "maxiter": maxiter, "warn": warn, "recycle":recycle}
        
        super().__init__(A, **self._options)
        
        self._tmps = {key: self.domain.zeros() for key in ("v", "r", "p", "vr", "r0")}
        self._info = None

    def solve(self, b, out=None):
        """
        Biconjugate gradient stabilized method (BCGSTAB) algorithm for solving linear system Ax=b.
        Implementation from [1], page 175.
        ToDo: Add optional preconditioner

        Parameters
        ----------
        b : feectools.linalg.basic.Vector
            Right-hand-side vector of linear system. Individual entries b[i] need
            not be accessed, but b has 'shape' attribute and provides 'copy()' and
            'inner(p)' functions (b.inner(p) is the vector inner product b*p); moreover,
            scalar multiplication and sum operations are available.
        out : feectools.linalg.basic.Vector | NoneType
            The output vector, or None (optional).

        Returns
        -------
        x : feectools.linalg.basic.Vector
            Numerical solution of linear system. To check the convergence of the solver,
            use the method InverseLinearOperator.get_info().
        
        info : dict
            Dictionary containing convergence information:
              - 'niter'    = (int) number of iterations
              - 'success'  = (boolean) whether convergence criteria have been met
              - 'res_norm' = (float) 2-norm of residual vector r = A*x - b.

        References
        ----------
        [1] H. A. van der Vorst. Bi-CGSTAB: A fast and smoothly converging variant of Bi-CG for the
        solution of nonsymmetric linear systems. SIAM J. Sci. Stat. Comp., 13(2):631–644, 1992.
        """

        A = self._A
        domain = self._domain
        codomain = self._codomain
        options = self._options
        x0 = options["x0"]
        tol = options["tol"]
        maxiter = options["maxiter"]
        # residual table only if DEBUG records are handled (checked once per solve, see the module logger)
        log_iterations = logger.isEnabledFor(logging.DEBUG)
        recycle = options["recycle"]

        assert isinstance(b, Vector)
        assert b.space is domain

        # First guess of solution
        if out is not None:
            assert isinstance(out, Vector)
            assert out.space is codomain

        x = x0.copy(out=out)

        # Extract local storage
        v = self._tmps["v"]
        r = self._tmps["r"]
        p = self._tmps["p"]
        vr = self._tmps["vr"]
        r0 = self._tmps["r0"]

        # First values
        A.dot(x, out=v)
        b.copy(out=r)
        r -= v
        #r = b - A.dot(x)
        r.copy(out=p)
        v *= 0.0
        vr *= 0.0

        r.copy(out=r0)

        res_sqr = r.inner(r).real
        tol_sqr = tol ** 2

        if log_iterations:
            logger.debug("BiCGSTAB solver:")
            logger.debug("+---------+---------------------+")
            logger.debug("+ Iter. # | L2-norm of residual |")
            logger.debug("+---------+---------------------+")
            template = "| {:7d} | {:19.2e} |"

        # Iterate to convergence. The residual is tested once per iteration,
        # after its update (the only copy to the host per iteration with device
        # vectors); before the first iteration it is tested here.
        n_iter = 0 if _host(res_sqr) < tol_sqr else maxiter
        m = 0
        for m in range(1, n_iter + 1):

            # -----------------------
            # MATRIX-VECTOR PRODUCTS
            # -----------------------
            v = A.dot(p, out=v)
            # -----------------------

            # c := (r0, r)
            c = r0.inner(r)

            # a := (r0, r) / (r0, v)
            a = c / (r0.inner(v))

            # r := r - a*v
            r.mul_iadd(-a, v)

            # vr :=  A*r
            vr = A.dot(r, out=vr)

            # w := (r, A*r) / (A*r, A*r)
            w = r.inner(vr) / vr.inner(vr)

            # -----------------------
            # SOLUTION UPDATE
            # -----------------------
            # x := x + a*p +w*r
            x.mul_iadd(a, p)
            x.mul_iadd(w, r)
            # -----------------------

            # r := r - w*A*r
            r.mul_iadd(-w, vr)

            # ||r||_2 := (r, r)
            res_sqr = r.inner(r).real

            if _host(res_sqr) < tol_sqr:
                break

            # b := a / w * (r0, r)_{m+1} / (r0, r)_m
            b = r0.inner(r) * a / (c * w)

            # p := r + b*p- b*w*v
            p *= b
            p += r
            p.mul_iadd(-b * w, v)

            if log_iterations:
                logger.debug(template.format(m, sqrt(_host(res_sqr))))

        if log_iterations:
            logger.debug("+---------+---------------------+")

        # Convergence information
        res_sqr = _host(res_sqr)
        self._info = {'niter': m, 'success': res_sqr < tol_sqr, 'res_norm': sqrt(res_sqr)}
        _log_result(self)

        if recycle:
            x.copy(out=self._options["x0"])

        return x

    def dot(self, b, out=None):
        return self.solve(b, out=out)

#===============================================================================
class PBiConjugateGradientStabilized(InverseLinearOperator):
    """
    Preconditioned Biconjugate Gradient Stabilized (PBiCGStab).

    A LinearOperator subclass. Objects of this class are meant to be created using :func:~`solvers.inverse`.
    The .dot (and also the .solve) function are based on the
    preconditioned Biconjugate gradient Stabilized (PBCGSTAB) algorithm for solving linear system Ax=b.
    Implementation from [1], page 251.

    Parameters
    ----------
    A : feectools.linalg.basic.LinearOperator
        Left-hand-side matrix A of linear system; individual entries A[i,j]
        can't be accessed, but A has 'shape' attribute and provides 'dot(p)'
        function (i.e. matrix-vector product A*p).
    pc: feectools.linalg.basic.LinearOperator
        Preconditioner for A, it should approximate the inverse of A (can be None).
    x0 : feectools.linalg.basic.Vector
        First guess of solution for iterative solver (optional).
    tol : float
        Absolute tolerance for 2-norm of residual r = A*x - b.
    maxiter: int
        Maximum number of iterations.
    warn : bool
        If True (default), a solve that stops without reaching the tolerance logs a WARNING on the
        logger ``feectools.linalg.solvers``. Set it to False for intentionally inexact solves (e.g. an
        inner solve with a small ``maxiter``). The residual of each iteration and a summary of each
        solve are logged at DEBUG level.
    
    References
    ----------
    [1] A. Maister, Numerik linearer Gleichungssysteme, Springer ed. 2015.
    """
    def __init__(self, A, *, pc=None, x0=None, tol=1e-6, maxiter=1000, warn=True, recycle=False):

        self._options = {"pc": pc, "x0": x0, "tol": tol, "maxiter": maxiter, "warn": warn, "recycle": recycle}

        super().__init__(A, **self._options)

        if pc is None:
            self._options['pc'] = IdentityOperator(self.domain)
        else:
            assert isinstance(pc, LinearOperator)

        self._tmps = {key: self.domain.zeros() for key in ("v", "r", "s", "t", 
                                                      "vp", "rp", "sp", "tp",
                                                      "pp", "av", "app", "osp", 
                                                      "rp0")}
        self._info = None

    def solve(self, b, out=None):
        """
        Preconditioned biconjugate gradient stabilized method (PBCGSTAB) algorithm for solving linear system Ax=b.
        Implementation from [1], page 251.

        Parameters
        ----------
        b : feectools.linalg.basic.Vector
            Right-hand-side vector of linear system. Individual entries b[i] need
            not be accessed, but b has 'shape' attribute and provides 'copy()' and
            'inner(p)' functions (b.inner(p) is the vector inner product b*p); moreover,
            scalar multiplication and sum operations are available.
        out : feectools.linalg.basic.Vector | NoneType
            The output vector, or None (optional).
        
        Returns
        -------
        x : feectools.linalg.basic.Vector
            Numerical solution of linear system. To check the convergence of the solver,
            use the method InverseLinearOperator.get_info().
        
        info : dict
            Dictionary containing convergence information:
              - 'niter'    = (int) number of iterations
              - 'success'  = (boolean) whether convergence criteria have been met
              - 'res_norm' = (float) 2-norm of residual vector r = A*x - b.
        
        References
        ----------
        [1] A. Maister, Numerik linearer Gleichungssysteme, Springer ed. 2015.
        
        """

        A = self._A
        domain = self._domain
        codomain = self._codomain
        options = self._options
        pc = options["pc"]
        x0 = options["x0"]
        tol = options["tol"]
        maxiter = options["maxiter"]
        # residual table only if DEBUG records are handled (checked once per solve, see the module logger)
        log_iterations = logger.isEnabledFor(logging.DEBUG)
        recycle = options["recycle"]

        assert isinstance(b, Vector)
        assert b.space is domain

        assert isinstance(pc, LinearOperator)

        # first guess of solution
        if out is not None:
            assert isinstance(out, Vector)
            assert out.space == codomain
            out *= 0
            if x0 is None:
                x = out
            else:
                assert x0.shape == (A.shape[0],)
                out += x0
                x = out
        else:
            if x0 is None:
                x = b.copy()
                x *= 0.0
            else:
                assert x0.shape == (A.shape[0],)
                x = x0.copy()

        # preconditioner (must have a .solve method)
        assert isinstance(pc, LinearOperator)

        # extract temporary vectors
        v = self._tmps['v']
        r = self._tmps['r']
        s = self._tmps['s']
        t = self._tmps['t']

        vp = self._tmps['vp']
        rp = self._tmps['rp']
        pp = self._tmps['pp']
        sp = self._tmps['sp']
        tp = self._tmps['tp']

        av = self._tmps['av']

        app = self._tmps['app']
        osp = self._tmps['osp']

        # first values: r = b - A @ x, rp = pp = PC @ r, rhop = |rp|^2
        A.dot(x, out=v)
        b.copy(out=r)
        r -= v

        pc.dot(r, out=rp)
        rp.copy(out=pp)

        rhop = rp.inner(rp)

        # save initial residual vector rp0
        rp0 = self._tmps['rp0']
        rp.copy(out=rp0)

        # squared residual norm and squared tolerance
        res_sqr = r.inner(r).real
        tol_sqr = tol**2

        if log_iterations:
            logger.debug("Pre-conditioned BICGSTAB solver:")
            logger.debug("+---------+---------------------+")
            logger.debug("+ Iter. # | L2-norm of residual |")
            logger.debug("+---------+---------------------+")
            template = "| {:7d} | {:19.2e} |"

        # iterate to convergence or maximum number of iterations
        niter = 0

        # the only copy to the host per iteration (with device vectors)
        while _host(res_sqr) > tol_sqr and niter < maxiter:

            # v = A @ pp, vp = PC @ v, alphap = rhop/(vp.rp0)
            A.dot(pp, out=v)
            pc.dot(v, out=vp)
            alphap = rhop / vp.inner(rp0)

            # s = r - alphap*v, sp = PC @ s
            r.copy(out=s)
            v.copy(out=av)
            av *= alphap
            s -= av
            pc.dot(s, out=sp)

            # t = A @ sp, tp = PC @ t, omegap = (tp.sp)/(tp.tp)
            A.dot(sp, out=t)
            pc.dot(t, out=tp)
            omegap = tp.inner(sp) / tp.inner(tp)

            # x = x + alphap*pp + omegap*sp
            pp.copy(out=app)
            sp.copy(out=osp)
            app *= alphap
            osp *= omegap
            x += app
            x += osp

            # r = s - omegap*t, rp = sp - omegap*tp
            s.copy(out=r)
            t *= omegap
            r -= t

            sp.copy(out=rp)
            tp *= omegap
            rp -= tp

            # rhop_new = rp.rp0, betap = (alphap*rhop_new)/(omegap*rhop)
            rhop_new = rp.inner(rp0)
            betap = (alphap*rhop_new) / (omegap*rhop)
            rhop = 1*rhop_new

            # pp = rp + betap*(pp - omegap*vp)
            vp *= omegap
            pp -= vp
            pp *= betap
            pp += rp

            # new residual norm
            res_sqr = r.inner(r).real

            niter += 1

            if log_iterations:
                logger.debug(template.format(niter, sqrt(_host(res_sqr))))

        if log_iterations:
            logger.debug("+---------+---------------------+")

        # convergence information
        res_sqr = _host(res_sqr)
        self._info = {'niter': niter, 'success': res_sqr <
                tol_sqr, 'res_norm': sqrt(res_sqr)}
        _log_result(self)

        if recycle:
            x.copy(out=self._options["x0"])

        return x

    def dot(self, b, out=None):
        return self.solve(b, out=out)

#===============================================================================
class MinimumResidual(InverseLinearOperator):
    """
    Minimum Residual (MinRes).

    A LinearOperator subclass. Objects of this class are meant to be created using :func:~`solvers.inverse`.
    The .dot (and also the .solve) function
    Use MINimum RESidual iteration to solve Ax=b

    MINRES minimizes norm(A*x - b) for a real symmetric matrix A.  Unlike
    the Conjugate Gradient method, A can be indefinite or singular.

    Parameters
    ----------
    A : feectools.linalg.basic.LinearOperator
        Left-hand-side matrix A of linear system; individual entries A[i,j]
        can't be accessed, but A has 'shape' attribute and provides 'dot(p)'
        function (i.e. matrix-vector product A*p).

    x0 : feectools.linalg.basic.Vector
        First guess of solution for iterative solver (optional).

    tol : float
        Absolute tolerance for 2-norm of residual r = A*x - b.

    maxiter: int
        Maximum number of iterations.

    warn : bool
        If True (default), a solve that stops without reaching the tolerance logs a WARNING on the
        logger ``feectools.linalg.solvers``. Set it to False for intentionally inexact solves (e.g. an
        inner solve with a small ``maxiter``). The residual of each iteration and a summary of each
        solve are logged at DEBUG level.

    recycle : bool
        Stores a copy of the output in x0 to speed up consecutive calculations of slightly altered linear systems

    Notes
    -----
    This is an adaptation of the MINRES Solver in Scipy, where the method is modified to accept Psydac data structures,
    https://github.com/scipy/scipy/blob/v1.7.1/scipy/sparse/linalg/isolve/minres.py

    References
    ----------
    Solution of sparse indefinite systems of linear equations,
    C. C. Paige and M. A. Saunders (1975),
    SIAM J. Numer. Anal. 12(4), pp. 617-629.
    https://web.stanford.edu/group/SOL/software/minres/

    """
    def __init__(self, A, *, x0=None, tol=1e-6, maxiter=1000, warn=True, recycle=False):

        self._options = {"x0":x0, "tol":tol, "maxiter":maxiter, "warn": warn, "recycle":recycle}

        super().__init__(A, **self._options)
        
        self._tmps = {key: self.domain.zeros() for key in ("res_old", "res_new", "w_new", "w_work", "w_old", "v", "y")}
        self._info = None

    def solve(self, b, out=None):
        """
        Use MINimum RESidual iteration to solve Ax=b
        MINRES minimizes norm(A*x - b) for a real symmetric matrix A.  Unlike
        the Conjugate Gradient method, A can be indefinite or singular.
        Info can be accessed using get_info(), see :func:~`basic.InverseLinearOperator.get_info`.

        Parameters
        ----------
        b : feectools.linalg.basic.Vector
            Right-hand-side vector of linear system. Individual entries b[i] need
            not be accessed, but b has 'shape' attribute and provides 'copy()' and
            'inner(p)' functions (b.inner(p) is the vector inner product b*p); moreover,
            scalar multiplication and sum operations are available.

        out : feectools.linalg.basic.Vector | NoneType
            The output vector, or None (optional).

        Returns
        -------
        x : feectools.linalg.basic.Vector
            Numerical solution of linear system. To check the convergence of the solver,
            use the method InverseLinearOperator.get_info().

        info : dict
            Dictionary containing convergence information:
            - 'niter'    = (int) number of iterations
            - 'success'  = (boolean) whether convergence criteria have been met
            - 'res_norm' = (float) 2-norm of residual vector r = A*x - b.

        Notes
        -----
        This is an adaptation of the MINRES Solver in Scipy, where the method is modified to accept Psydac data structures,
        https://github.com/scipy/scipy/blob/v1.7.1/scipy/sparse/linalg/isolve/minres.py
        References
        ----------
        Solution of sparse indefinite systems of linear equations,
        C. C. Paige and M. A. Saunders (1975),
        SIAM J. Numer. Anal. 12(4), pp. 617-629.
        https://web.stanford.edu/group/SOL/software/minres/
        """

        A = self._A
        domain = self._domain
        codomain = self._codomain
        options = self._options
        x0 = options["x0"]
        tol = options["tol"]
        maxiter = options["maxiter"]
        # residual table only if DEBUG records are handled (checked once per solve, see the module logger)
        log_iterations = logger.isEnabledFor(logging.DEBUG)
        recycle = options["recycle"]

        assert isinstance(b, Vector)
        assert b.space is domain

        # First guess of solution
        if out is not None:
            assert isinstance(out, Vector)
            assert out.space is codomain

        x = x0.copy(out=out)

        # Extract local storage
        v = self._tmps["v"]
        y = self._tmps["y"]
        w_new = self._tmps["w_new"]
        w_work = self._tmps["w_work"]
        w_old = self._tmps["w_old"]
        res_old = self._tmps["res_old"]
        res_new = self._tmps["res_new"]

        istop = 0
        itn   = 0
        rnorm = 0

        eps = xp.finfo(b.dtype).eps

        A.dot(x, out=y)
        y -= b
        y *= -1.0
        y.copy(out=res_old)   # res = b - A*x

        beta = sqrt(_host(res_old.inner(res_old)))

        # Initialize other quantities
        oldb    = 0
        dbar    = 0
        epsln   = 0
        phibar  = beta
        rhs1    = beta
        rhs2    = 0
        tnorm2  = 0
        gmax    = 0
        gmin    = xp.finfo(b.dtype).max
        cs      = -1
        sn      = 0
        w_new  *= 0.0
        w_work *= 0.0
        w_old *= 0.0
        res_old.copy(out=res_new)

        if log_iterations:
            logger.debug( "MINRES solver:" )
            logger.debug( "+---------+---------------------+")
            logger.debug( "+ Iter. # | L2-norm of residual |")
            logger.debug( "+---------+---------------------+")
            template = "| {:7d} | {:19.2e} |"

        # check whether solution is already converged:
        if beta < tol:
            istop = 1
            rnorm = beta
            if log_iterations:
                logger.debug( template.format(itn, rnorm ))

        while istop == 0 and itn < maxiter:
            itn += 1

            s = 1.0/beta
            y.copy(out=v)
            v *= s
            A.dot(v, out=y)

            if itn >= 2:
                y.mul_iadd(-(beta/oldb), res_old)

            alfa = _host(v.inner(y))
            y.mul_iadd(-(alfa/beta), res_new)

            # We put res_new in res_old and y in res_new
            res_new, res_old = res_old, res_new
            y.copy(out=res_new)

            oldb = beta
            beta = sqrt(_host(res_new.inner(res_new)))
            tnorm2 += alfa**2 + oldb**2 + beta**2

            # Apply previous rotation Qk-1 to get
            #   [deltak epslnk+1] = [cs  sn][dbark    0   ]
            #   [gbar k dbar k+1]   [sn -cs][alfak betak+1].

            oldeps = epsln
            delta  = cs * dbar + sn * alfa      # delta1 = 0         deltak
            gbar   = sn * dbar - cs * alfa      # gbar 1 = alfa1     gbar k
            epsln  = sn * beta                  # epsln2 = 0         epslnk+1
            dbar   = - cs * beta                # dbar 2 = beta2     dbar k+1
            root   = sqrt(gbar**2 + dbar**2)

            # Compute the next plane rotation Qk

            gamma  = sqrt(gbar**2 + beta**2)  # gammak
            gamma  = max(gamma, eps)
            cs     = gbar / gamma                # ck
            sn     = beta / gamma                # sk
            phi    = cs * phibar                 # phik
            phibar = sn * phibar                 # phibark+1

            # Update  x.
            denom = 1.0/gamma

            # We put w_old in w_work and w_new in w_old
            w_work, w_old = w_old, w_work
            w_new.copy(out=w_old)

            w_new *= delta
            w_new.mul_iadd(oldeps, w_work)
            w_new -= v
            w_new *= -denom
            x.mul_iadd(phi, w_new)

            # Go round again.

            gmax = max(gmax, gamma)
            gmin = min(gmin, gamma)
            z    = rhs1 / gamma
            rhs1 = rhs2 - delta*z
            rhs2 = - epsln*z

            # Estimate various norms and test for convergence.

            Anorm = sqrt(tnorm2)
            ynorm = sqrt(_host(x.inner(x)))

            rnorm  = phibar
            if ynorm == 0 or Anorm == 0:test1 = inf
            #else:test1 = rnorm / (Anorm*ynorm)  # ||r||  / (||A|| ||x||)
            else:test1 = rnorm                   # ||r||

            if Anorm == 0:test2 = inf
            else:test2 = root / Anorm           # ||Ar|| / (||A|| ||r||)

            # Estimate  cond(A).
            # In this version we look at the diagonals of  R  in the
            # factorization of the lower Hessenberg matrix,  Q * H = R,
            # where H is the tridiagonal matrix from Lanczos with one
            # extra row, beta(k+1) e_k^T.

            Acond = gmax/gmin

            if log_iterations:
                logger.debug( template.format(itn, rnorm ))

            # See if any of the stopping criteria are satisfied.
            if istop == 0:
                t1 = 1 + test1      # These tests work if tol < eps
                t2 = 1 + test2
                if t2 <= 1:istop = 2
                if t1 <= 1:istop = 1

                if Acond >= 0.1/eps:istop = 4

                if test2 <= tol:istop = 2
                if test1 <= tol:istop = 1

            if istop != 0:
                break

        if log_iterations:
            logger.debug( "+---------+---------------------+")

        # Convergence information
        self._info = {'niter': itn, 'success': rnorm<tol, 'res_norm': rnorm }
        _log_result(self)

        if recycle:
            x.copy(out=self._options["x0"])

        return x

    def dot(self, b, out=None):
        return self.solve(b, out=out)

#===============================================================================
class LSMR(InverseLinearOperator):
    """
    Least Squares Minimal Residual (LSMR).
    
    A LinearOperator subclass. Objects of this class are meant to be created using :func:~`solvers.inverse`.
    The .dot (and also the .solve) function are based on the 
    Iterative solver for least-squares problems.
    lsmr solves the system of linear equations ``Ax = b``. If the system
    is inconsistent, it solves the least-squares problem ``min ||b - Ax||_2``.
    ``A`` is a rectangular matrix of dimension m-by-n, where all cases are
    allowed: m = n, m > n, or m < n. ``b`` is a vector of length m.
    The matrix A may be dense or sparse (usually sparse).

    Parameters
    ----------
    A : feectools.linalg.basic.LinearOperator
        Left-hand-side matrix A of linear system; individual entries A[i,j]
        can't be accessed, but A has 'shape' attribute and provides 'dot(p)'
        function (i.e. matrix-vector product A*p).

    x0 : feectools.linalg.basic.Vector
        First guess of solution for iterative solver (optional).

    tol : float
        Absolute tolerance for 2-norm of residual r = A*x - b.

    atol : float
        Absolute tolerance for 2-norm of residual r = A*x - b.

    btol : float
        Relative tolerance for 2-norm of residual r = A*x - b.

    maxiter: int
        Maximum number of iterations.

    conlim : float
        lsmr terminates if an estimate of cond(A) exceeds
        conlim.

    warn : bool
        If True (default), a solve that stops without reaching the tolerance logs a WARNING on the
        logger ``feectools.linalg.solvers``. Set it to False for intentionally inexact solves (e.g. an
        inner solve with a small ``maxiter``). The residual of each iteration and a summary of each
        solve are logged at DEBUG level.

    recycle : bool
        Stores a copy of the output in x0 to speed up consecutive calculations of slightly altered linear systems

    Notes
    -----
    This is an adaptation of the LSMR Solver in Scipy, where the method is modified to accept Psydac data structures,
    https://github.com/scipy/scipy/blob/v1.7.1/scipy/sparse/linalg/isolve/lsmr.py

    References
    ----------
    .. [1] D. C.-L. Fong and M. A. Saunders,
           "LSMR: An iterative algorithm for sparse least-squares problems",
           SIAM J. Sci. Comput., vol. 33, pp. 2950-2971, 2011.
           arxiv:`1006.0758`
    .. [2] LSMR Software, https://web.stanford.edu/group/SOL/software/lsmr/
    
    """
    def __init__(self, A, *, x0=None, tol=None, atol=None, btol=None, maxiter=1000, conlim=1e8, warn=True, recycle=False):

        self._options = {"x0":x0, "tol":tol, "atol":atol, "btol":btol,
                         "maxiter":maxiter, "conlim":conlim, "warn": warn, "recycle":recycle}
        
        super().__init__(A, **self._options)

        # check additional options
        if atol is not None:
            assert is_real(atol), "atol must be a real number"
            assert atol >= 0, "atol must not be negative"
        if btol is not None:
            assert is_real(btol), "btol must be a real number"
            assert btol >= 0, "btol must not be negative"
        assert is_real(conlim), "conlim must be a real number" # actually an integer?
        assert conlim > 0, "conlim must be positive" # supposedly
        
        self._info = None
        self._successful = None
        tmps_domain = {key: self.domain.zeros() for key in ("u", "u_work")}
        tmps_codomain = {key: self.codomain.zeros() for key in ("v", "v_work", "h", "hbar")}
        self._tmps = {**tmps_codomain, **tmps_domain}

    def get_success(self):
        return self._successful

    def solve(self, b, out=None):
        """Iterative solver for least-squares problems.
        lsmr solves the system of linear equations ``Ax = b``. If the system
        is inconsistent, it solves the least-squares problem ``min ||b - Ax||_2``.
        ``A`` is a rectangular matrix of dimension m-by-n, where all cases are
        allowed: m = n, m > n, or m < n. ``b`` is a vector of length m.
        The matrix A may be dense or sparse (usually sparse).
        Info can be accessed using get_info(), see :func:~`basic.InverseLinearOperator.get_info`.

        Parameters
        ----------
        b : feectools.linalg.basic.Vector
            Right-hand-side vector of linear system. Individual entries b[i] need
            not be accessed, but b has 'shape' attribute and provides 'copy()' and
            'inner(p)' functions (b.inner(p) is the vector inner product b*p); moreover,
            scalar multiplication and sum operations are available.

        out : feectools.linalg.basic.Vector | NoneType
            The output vector, or None (optional).

        Returns
        -------
        x : feectools.linalg.basic.Vector
            Numerical solution of linear system. To check the convergence of the solver,
            use the method InverseLinearOperator.get_info().

        Notes
        -----
        This is an adaptation of the LSMR Solver in Scipy, where the method is modified to accept Psydac data structures,
        https://github.com/scipy/scipy/blob/v1.7.1/scipy/sparse/linalg/isolve/lsmr.py

        References
        ----------
        .. [1] D. C.-L. Fong and M. A. Saunders,
            "LSMR: An iterative algorithm for sparse least-squares problems",
            SIAM J. Sci. Comput., vol. 33, pp. 2950-2971, 2011.
            arxiv:`1006.0758`
        .. [2] LSMR Software, https://web.stanford.edu/group/SOL/software/lsmr/
        """

        A = self._A
        At = A.H
        domain = self._domain
        codomain = self._codomain
        options = self._options
        x0 = options["x0"]
        tol = options["tol"]
        atol = options["atol"]
        btol = options["btol"]
        maxiter = options["maxiter"]
        conlim = options["conlim"]
        # residual table only if DEBUG records are handled (checked once per solve, see the module logger)
        log_iterations = logger.isEnabledFor(logging.DEBUG)
        recycle = options["recycle"]

        assert isinstance(b, Vector)
        assert b.space is domain

        # First guess of solution
        if out is not None:
            assert isinstance(out, Vector)
            assert out.space is codomain

        x = x0.copy(out=out)

        # Extract local storage
        u = self._tmps["u"]
        v = self._tmps["v"]
        h = self._tmps["h"]
        hbar = self._tmps["hbar"]
        # Not strictly needed by the LSMR, but necessary to avoid temporaries
        u_work = self._tmps["u_work"]
        v_work = self._tmps["v_work"]

        if atol is None:atol = 1e-6
        if btol is None:btol = 1e-6
        if tol is not None: 
            atol = tol
            btol = tol

        b.copy(out=u)
        normb = sqrt(_host(b.inner(b)).real)

        A.dot(x, out=u_work)
        u -= u_work
        beta = sqrt(_host(u.inner(u)).real)

        if beta > 0:
            u *= (1 / beta)
            At.dot(u, out=v)
            alpha = sqrt(_host(v.inner(v)).real)
        else:
            x.copy(out=v)
            alpha = 0

        if alpha > 0:
            v *= (1 / alpha)

        # Initialize variables for 1st iteration.
        itn      = 0
        zetabar  = alpha * beta
        alphabar = alpha
        rho      = 1
        rhobar   = 1
        cbar     = 1
        sbar     = 0

        v.copy(out=h)
        x.copy(out=hbar)
        hbar *= 0.0

        # Initialize variables for estimation of ||r||.

        betadd      = beta
        betad       = 0
        rhodold     = 1
        tautildeold = 0
        thetatilde  = 0
        zeta        = 0
        d           = 0

        # Initialize variables for estimation of ||A|| and cond(A)

        normA2  = alpha * alpha
        maxrbar = 0
        minrbar = 1e+100

        # Items for use in stopping rules, normb set earlier
        istop = 0
        ctol  = 0
        if conlim > 0:ctol = 1 / conlim
        normr = beta

        # Reverse the order here from the original matlab code because

        if log_iterations:
            logger.debug( "LSMR solver:" )
            logger.debug( "+---------+---------------------+")
            logger.debug( "+ Iter. # | L2-norm of residual |")
            logger.debug( "+---------+---------------------+")
            template = "| {:7d} | {:19.2e} |"

        # Main iteration loop.
        for itn in range(1, maxiter + 1):

            # Perform the next step of the bidiagonalization to obtain the
            # next  beta, u, alpha, v.  These satisfy the relations
            #         beta*u  =  a*v   -  alpha*u,
            #        alpha*v  =  A'*u  -  beta*v.

            u *= -alpha
            A.dot(v, out=u_work)
            u += u_work
            beta = sqrt(_host(u.inner(u)).real)

            if beta > 0:
                u     *= (1 / beta)
                v     *= -beta
                At.dot(u, out=v_work)
                v     += v_work
                alpha = sqrt(_host(v.inner(v)).real)
                if alpha > 0:v *= (1 / alpha)

            # At this point, beta = beta_{k+1}, alpha = alpha_{k+1}.

            # Construct rotation Qhat_{k,2k+1}.

            chat, shat, alphahat = _sym_ortho(alphabar, 0.)

            # Use a plane rotation (Q_i) to turn B_i to R_i

            rhoold    = rho
            c, s, rho = _sym_ortho(alphahat, beta)
            thetanew  = s*alpha
            alphabar  = c*alpha

            # Use a plane rotation (Qbar_i) to turn R_i^T to R_i^bar

            rhobarold          = rhobar
            zetaold            = zeta
            thetabar           = sbar * rho
            rhotemp            = cbar * rho
            cbar, sbar, rhobar = _sym_ortho(cbar * rho, thetanew)
            zeta               = cbar * zetabar
            zetabar            = - sbar * zetabar

            # Update h, h_hat, x.

            hbar *= - (thetabar * rho / (rhoold * rhobarold))
            hbar += h

            x.mul_iadd((zeta / (rho * rhobar)), hbar)

            h    *= - (thetanew / rho)
            h    += v

            # Estimate of ||r||.

            # Apply rotation Qhat_{k,2k+1}.
            betaacute = chat * betadd
            betacheck = -shat * betadd

            # Apply rotation Q_{k,k+1}.
            betahat = c * betaacute
            betadd = -s * betaacute

            # Apply rotation Qtilde_{k-1}.
            # betad = betad_{k-1} here.

            thetatildeold                     = thetatilde
            ctildeold, stildeold, rhotildeold = _sym_ortho(rhodold, thetabar)
            thetatilde                        = stildeold * rhobar
            rhodold                           = ctildeold * rhobar
            betad                             = - stildeold * betad + ctildeold * betahat

            # betad   = betad_k here.
            # rhodold = rhod_k  here.

            tautildeold = (zetaold - thetatildeold * tautildeold) / rhotildeold
            taud        = (zeta - thetatilde * tautildeold) / rhodold
            d           = d + betacheck * betacheck
            normr       = sqrt(d + (betad - taud)**2 + betadd * betadd)

            # Estimate ||A||.
            normA2 = normA2 + beta * beta
            normA  = sqrt(normA2)
            normA2 = normA2 + alpha * alpha

            # Estimate cond(A).
            maxrbar = max(maxrbar, rhobarold)
            if itn > 1:minrbar = min(minrbar, rhobarold)
            condA = max(maxrbar, rhotemp) / min(minrbar, rhotemp)

            # Test for convergence.

            # Compute norms for convergence testing.
            normar = abs(zetabar)
            normx  = sqrt(_host(x.inner(x)).real)

            # Now use these norms to estimate certain other quantities,
            # some of which will be small near a solution.

            test1 = normr / normb
            if (normA * normr) != 0:test2 = normar / (normA * normr)
            else:test2 = xp.inf
            test3 = 1 / condA
            t1    = test1 / (1 + normA * normx / normb)
            rtol  = btol + atol * normA * normx / normb

            # The following tests guard against extremely small values of
            # atol, btol or ctol.  (The user may have set any or all of
            # the parameters atol, btol, conlim  to 0.)
            # The effect is equivalent to the normAl tests using
            # atol = eps,  btol = eps,  conlim = 1/eps.

            if itn >= maxiter:istop = 7
            if 1 + test3 <= 1:istop = 6
            if 1 + test2 <= 1:istop = 5
            if 1 + t1 <= 1:istop = 4

            # Allow for tolerances set by the user.

            if test3 <= ctol:istop = 3
            if test2 <= atol:istop = 2
            if test1 <= rtol:istop = 1

            if log_iterations:
                logger.debug( template.format(itn, normr ))

            if istop > 0:
                break


        if log_iterations:
            logger.debug( "+---------+---------------------+")

        # Convergence information
        self._info = {'niter': itn, 'success': istop in [1,2,3], 'res_norm': normr }
        _log_result(self)
        # Seems necessary, as algorithm might terminate even though rnorm > tol.
        self._successful = istop in [1,2,3]

        if recycle:
            x.copy(out=self._options["x0"])

        return x

    def dot(self, b, out=None):
        return self.solve(b, out=out)

#===============================================================================
class GMRES(InverseLinearOperator):
    """
    Generalized Minimal Residual (GMRES).
    
    A LinearOperator subclass. Objects of this class are meant to be created using :func:~`solvers.inverse`.
    The .dot (and also the .solve) function are based on the 
    generalized minimal residual algorithm for solving linear system Ax=b.
    Implementation from Wikipedia

    Parameters
    ----------
    A : feectools.linalg.basic.LinearOperator
        Left-hand-side matrix A of linear system; individual entries A[i,j]
        can't be accessed, but A has 'shape' attribute and provides 'dot(p)'
        function (i.e. matrix-vector product A*p).

    x0 : feectools.linalg.basic.Vector
        First guess of solution for iterative solver (optional).

    tol : float
        Absolute tolerance for L2-norm of residual r = A*x - b.

    maxiter: int
        Maximum number of iterations.

    warn : bool
        If True (default), a solve that stops without reaching the tolerance logs a WARNING on the
        logger ``feectools.linalg.solvers``. Set it to False for intentionally inexact solves (e.g. an
        inner solve with a small ``maxiter``). The residual of each iteration and a summary of each
        solve are logged at DEBUG level.

    recycle : bool
        Stores a copy of the output in x0 to speed up consecutive calculations of slightly altered linear systems

    References
    ----------
    [1] Y. Saad and M.H. Schultz, "GMRES: A generalized minimal residual algorithm for solving nonsymmetric linear systems", SIAM J. Sci. Stat. Comput., 7:856–869, 1986.

    """
    def __init__(self, A, *, x0=None, tol=1e-6, maxiter=100, warn=True, recycle=False):

        self._options = {"x0":x0, "tol":tol, "maxiter":maxiter, "warn": warn, "recycle":recycle}

        super().__init__(A, **self._options)

        self._tmps = {key: self.domain.zeros() for key in ("r", "p")}

        # Initialize upper Hessenberg matrix
        self._H = xp.zeros((self._options["maxiter"] + 1, self._options["maxiter"]), dtype=A.domain.dtype)
        self._Q = []
        self._info = None

    def solve(self, b, out=None):
        """
        Generalized minimal residual algorithm for solving linear system Ax=b.
        Implementation from Wikipedia.
        Info can be accessed using get_info(), see :func:~`basic.InverseLinearOperator.get_info`.

        Parameters
        ----------
        b : feectools.linalg.basic.Vector
            Right-hand-side vector of linear system Ax = b. Individual entries b[i] need
            not be accessed, but b has 'shape' attribute and provides 'copy()' and
            'inner(p)' functions (b.inner(p) is the vector inner product b*p); moreover,
            scalar multiplication and sum operations are available.

        out : feectools.linalg.basic.Vector | NoneType
            The output vector, or None (optional).

        Returns
        -------
        x : feectools.linalg.basic.Vector
            Numerical solution of the linear system. To check the convergence of the solver,
            use the method InverseLinearOperator.get_info().
        
        References
        ----------
        [1] Y. Saad and M.H. Schultz, "GMRES: A generalized minimal residual algorithm for solving nonsymmetric linear systems", SIAM J. Sci. Stat. Comput., 7:856–869, 1986.
        
        """

        A = self._A
        domain = self._domain
        codomain = self._codomain
        options = self._options
        x0 = options["x0"]
        tol = options["tol"]
        maxiter = options["maxiter"]
        # residual table only if DEBUG records are handled (checked once per solve, see the module logger)
        log_iterations = logger.isEnabledFor(logging.DEBUG)
        recycle = options["recycle"]
        
        assert isinstance(b, Vector)
        assert b.space is domain

        # First guess of solution
        if out is not None:
            assert isinstance(out, Vector)
            assert out.space is codomain

        x = x0.copy(out=out)
        
        # Extract local storage
        r = self._tmps["r"]
        p = self._tmps["p"]

        # Internal objects of GMRES
        self._H[:,:] = 0.
        beta = []
        sn = []
        cn = []

        # First values
        A.dot( x , out=r)
        r -= b

        am = sqrt(_host(r.inner(r).real))
        if am < tol:
            self._info = {'niter': 1, 'success': am < tol, 'res_norm': am }
            _log_result(self)
            return x

        beta.append(am)
        r *= - 1 / am
        
        if len(self._Q) == 0:
            self._Q.append(r)
        else:
            r.copy(out=self._Q[0])

        if log_iterations:
            logger.debug( "GMRES solver:" )
            logger.debug( "+---------+---------------------+")
            logger.debug( "+ Iter. # | L2-norm of residual |")
            logger.debug( "+---------+---------------------+")
            template = "| {:7d} | {:19.2e} |"
            logger.debug( template.format( 1, am ) )

        # Iterate to convergence
        for k in range(maxiter):
            if am < tol:
                break

            # run Arnoldi
            self.arnoldi(k, p)

            # make the last diagonal entry in H equal to 0, so that H becomes upper triangular
            self.apply_givens_rotation(k, sn, cn)

            # update the residual vector
            beta.append(- sn[k] * beta[k])
            beta[k] *= cn[k]

            am = abs(beta[k+1])
            if log_iterations:
                logger.debug( template.format( k+2, am ) )

        if log_iterations:
            logger.debug( "+---------+---------------------+")        
        # calculate result
        y = self.solve_triangular(self._H[:k, :k], beta[:k]) # system of upper triangular matrix

        for i in range(k):
            x.mul_iadd(y[i], self._Q[i])

        # Convergence information
        self._info = {'niter': k+1, 'success': am < tol, 'res_norm': am }
        _log_result(self)
        
        if recycle:
            x.copy(out=self._options["x0"])

        return x
    
    def solve_triangular(self, T, d):
        # Backwards substitution. Assumes T is upper triangular
        k = T.shape[0]
        y = xp.zeros((k,), dtype=self._A.domain.dtype)

        for k1 in range(k):
            temp = 0.
            for k2 in range(1, k1 + 1):
                temp += T[k - 1 - k1, k - 1 - k1 + k2] * y[k - 1 - k1 + k2]
            y[k - 1 - k1] = ( d[k - 1 - k1] - temp ) / T[k - 1 - k1, k - 1 - k1]
        
        return y

    def arnoldi(self, k, p):
        h = self._H[:k+2, k]
        self._A.dot( self._Q[k] , out=p) # Krylov vector

        for i in range(k + 1): # Modified Gram-Schmidt, keeping Hessenberg matrix
            h[i] = p.inner(self._Q[i])
            p.mul_iadd(-h[i], self._Q[i])
        
        h[k+1] = _sqrt(p.inner(p).real)
        p /= h[k+1] # Normalize vector

        if len(self._Q) > k + 1:
            p.copy(out=self._Q[k+1])
        else:
            self._Q.append(p.copy())

    def apply_givens_rotation(self, k, sn, cn):
        # Apply Givens rotation to last column of H
        h = self._H[:k+2, k]

        for i in range(k):
            # On CuPy, scalar indexing can retain a view into ``h``.  Keep a
            # genuine scalar before modifying that entry in-place.
            h_i_prev = h[i].item() if xp.is_gpu(h) else h[i]

            h[i] *= cn[i]
            h[i] += sn[i] * h[i+1]

            h[i+1] *= cn[i]
            h[i+1] -= sn[i] * h_i_prev
        
        h_k = h[k].item() if xp.is_gpu(h) else h[k]
        h_k1 = h[k+1].item() if xp.is_gpu(h) else h[k+1]
        mod = (h_k**2 + h_k1**2)**0.5
        cn.append(h_k / mod)
        sn.append(h_k1 / mod)

        h[k] *= cn[k]
        h[k] += sn[k] * h[k+1]
        h[k+1] = 0. # becomes triangular

    def dot(self, b, out=None):
        return self.solve(b, out=out)


#===============================================================================
class FlexibleConjugateGradient(InverseLinearOperator):
    """
    Flexible Conjugate Gradient (FCG), with a variable preconditioner.

    A LinearOperator subclass. Objects of this class are meant to be created using :func:~`solvers.inverse`.
    It solves A x = b for a symmetric and positive-definite A, like the preconditioned conjugate gradient method
    (:class:`PConjugateGradient`), but the preconditioner may change from one application to the next, e.g. an
    inner iterative solve with a (relative) tolerance. Each new search direction is A-orthogonalized explicitly
    against the last ``truncation`` directions (FCG(m) of Notay 2000), instead of relying on the short recurrence
    of PCG, which assumes a fixed symmetric preconditioner. For a fixed symmetric positive-definite preconditioner
    the iterates are those of PCG (in exact arithmetic).

    Each iteration costs one application of A and of the preconditioner and ``truncation + 3`` inner products (in
    three reductions); ``2 truncation + 5`` vectors are stored. ``niter`` in the info is the number of iterations
    (applications of A after the initial residual; :class:`PConjugateGradient` reports one more for the same
    iterates). Real data only.

    Restarts from the true residual: the iterations update the residual recursively, which can drift far from the
    true residual b - A x when the preconditioner is inexact (e.g. an inner solve that breaks down). When the
    recursive residual meets the tolerance, or on a breakdown (non-positive p . A p), the true residual is computed
    (one application of A); if it does not meet the tolerance, the iteration restarts from it with the previous
    directions discarded (like the cycles of :class:`FGMRES`). It stops without success if a restart does not at
    least halve the true residual (stagnation) or after ``maxiter`` iterations in total. ``success`` and
    ``res_norm`` in the info always refer to the true residual; ``nrestart`` is the number of restarts.

    Parameters
    ----------
    A : feectools.linalg.basic.LinearOperator
        Left-hand-side matrix A of the linear system (symmetric and positive definite).

    pc : feectools.linalg.basic.LinearOperator
        Preconditioner, approximating the inverse of A (optional); its ``dot`` may differ between calls, but each
        application should be (close to) symmetric positive definite.

    x0 : feectools.linalg.basic.Vector
        First guess of solution for iterative solver (optional).

    tol : float
        Absolute tolerance for L2-norm of residual r = A x - b. (Default: 1e-6)

    maxiter : int
        Maximum number of iterations. (Default: 1000)

    warn : bool
        If True (default), a solve that stops without reaching the tolerance logs a WARNING on the
        logger ``feectools.linalg.solvers``. Set it to False for intentionally inexact solves (e.g. an
        inner solve with a small ``maxiter``). The residual of each iteration and a summary of each
        solve are logged at DEBUG level.

    recycle : bool
        If True, a copy of the output is stored in x0 to speed up consecutive calculations of slightly altered
        linear systems. (Default: False)

    truncation : int
        Number m of previous search directions against which each new direction is A-orthogonalized (m >= 1).
        (Default: 1)

    References
    ----------
    Y. Notay, Flexible conjugate gradients, SIAM J. Sci. Comput. 22(4), 1444-1460 (2000),
    `doi:10.1137/S1064827599362314 <https://doi.org/10.1137/S1064827599362314>`_.
    """
    def __init__(self, A, *, pc=None, x0=None, tol=1e-6, maxiter=1000, warn=True, recycle=False, truncation=1):

        assert isinstance(truncation, int) and truncation >= 1, f"truncation must be an int >= 1, got {truncation}."
        self._options = {"x0": x0, "pc": pc, "tol": tol, "maxiter": maxiter, "warn": warn, "recycle": recycle,
                         "truncation": truncation}

        super().__init__(A, **self._options)

        if pc is None:
            self._options['pc'] = IdentityOperator(self.domain)
        else:
            assert isinstance(pc, LinearOperator)

        assert np.issubdtype(np.dtype(self.domain.dtype), np.floating), "FlexibleConjugateGradient: real data only."
        self._tmps = {key: self.domain.zeros() for key in ("v", "r", "z")}
        self._dirs = []
        self._info = None

    def solve(self, b, out=None):
        """
        Solve A x = b with the flexible conjugate gradient method.
        Info can be accessed using get_info(), see :func:~`basic.InverseLinearOperator.get_info`.

        Parameters
        ----------
        b : feectools.linalg.basic.Vector
            Right-hand-side vector of linear system.

        out : feectools.linalg.basic.Vector | NoneType
            The output vector, or None (optional).

        Returns
        -------
        x : feectools.linalg.basic.Vector
            Numerical solution of the linear system.
        """
        A = self._A
        options = self._options
        pc = options["pc"]
        tol = options["tol"]
        maxiter = options["maxiter"]
        # residual table only if DEBUG records are handled (checked once per solve, see the module logger)
        log_iterations = logger.isEnabledFor(logging.DEBUG)
        m = options["truncation"]

        assert isinstance(b, Vector)
        assert b.space is self._domain
        if out is not None:
            assert isinstance(out, Vector)
            assert out.space is self._codomain

        # search directions p_j and A p_j: a ring of truncation + 1 pairs (allocated here, as the option may change)
        if len(self._dirs) != m + 1:
            self._dirs = [(self.codomain.zeros(), self.domain.zeros()) for _ in range(m + 1)]

        x = options["x0"].copy(out=out)
        v = self._tmps["v"]
        r = self._tmps["r"]
        z = self._tmps["z"]

        tol_sqr = tol**2

        if log_iterations:
            logger.debug("Flexible CG solver:")
            logger.debug("+---------+---------------------+")
            logger.debug("+ Iter. # | L2-norm of residual |")
            logger.debug("+---------+---------------------+")
            template = "| {:7d} | {:19.2e} |"

        k = 0
        nrestart = 0
        nrmr_sqr_start = None
        while True:
            # true residual r = b - A x (at the start, and after the recursive residual has converged or broken down)
            A.dot(x, out=v)
            b.copy(out=r)
            r -= v
            nrmr_sqr = _host(r.inner(r)).real
            if log_iterations:
                logger.debug(template.format(k, sqrt(nrmr_sqr)) + ("" if nrmr_sqr_start is None else " (true residual)"))
            if nrmr_sqr < tol_sqr or nrmr_sqr == 0.0 or k >= maxiter:
                break
            if nrmr_sqr_start is not None:
                if not nrmr_sqr < 0.25 * nrmr_sqr_start:
                    # the last cycle did not halve the true residual: stagnation
                    break
                nrestart += 1
            nrmr_sqr_start = nrmr_sqr

            # previous directions: (p_j, A p_j, p_j . A p_j), most recent last (discarded at a restart)
            stored = []
            while k < maxiter:
                k += 1
                pc.dot(r, out=z)

                # new direction p = z - sum_j (z . A p_j) / (p_j . A p_j) p_j, in the free slot of the ring
                used = {id(pj) for pj, _, _ in stored}
                p, q = next((pj, qj) for pj, qj in self._dirs if id(pj) not in used)
                z.copy(out=p)
                if stored:
                    coeffs = _inner_products(*[(z, qj) for _, qj, _ in stored])
                    for (pj, _, pqj), c in zip(stored, coeffs):
                        p.mul_iadd(-c / pqj, pj)

                A.dot(p, out=q)
                pq, pr = _inner_products((p, q), (p, r))
                pq, pr = pq.real, pr.real
                if not pq > 0.0:
                    # A (or the preconditioner) not positive definite, or not finite: restart from the true residual
                    break
                alpha = pr / pq
                x.mul_iadd(alpha, p)
                r.mul_iadd(-alpha, q)
                nrmr_sqr = _host(r.inner(r)).real

                stored.append((p, q, pq))
                if len(stored) > m:
                    stored.pop(0)

                if log_iterations:
                    logger.debug(template.format(k, sqrt(nrmr_sqr)))

                if nrmr_sqr < tol_sqr:
                    break

        if log_iterations:
            logger.debug("+---------+---------------------+")

        self._info = {'niter': k, 'success': nrmr_sqr < tol_sqr or nrmr_sqr == 0.0, 'res_norm': sqrt(nrmr_sqr),
                      'nrestart': nrestart}
        _log_result(self)

        if options["recycle"]:
            x.copy(out=self._options["x0"])

        return x

    def dot(self, b, out=None):
        return self.solve(b, out=out)

#===============================================================================
class FGMRES(InverseLinearOperator):
    """
    Flexible GMRES (FGMRES) with right preconditioning and restarts, for general (non-symmetric) A and a
    preconditioner that may change from one application to the next.

    A LinearOperator subclass. Objects of this class are meant to be created using :func:~`solvers.inverse`.
    Within a cycle of at most ``restart`` steps, the Arnoldi process builds an orthonormal basis V of the Krylov
    space of A P (modified Gram-Schmidt); the preconditioned vectors z_j = P v_j are stored, and the update
    x += Z y minimizes the residual over their span (Saad 1993). With a fixed preconditioner this is right
    preconditioned GMRES. The residual norm is monitored with Givens rotations (no extra application of A).

    Each step costs one application of A and of the preconditioner and j + 2 inner products in step j, plus one
    application of A per cycle for the true residual; ``2 restart + 2`` vectors are stored. Real data only.

    Parameters
    ----------
    A : feectools.linalg.basic.LinearOperator
        Left-hand-side matrix A of the linear system.

    pc : feectools.linalg.basic.LinearOperator
        Preconditioner, approximating the inverse of A (optional); its ``dot`` may differ between calls.

    x0 : feectools.linalg.basic.Vector
        First guess of solution for iterative solver (optional).

    tol : float
        Absolute tolerance for L2-norm of residual r = A x - b. (Default: 1e-6)

    maxiter : int
        Maximum number of iterations (steps of the Arnoldi process, over all cycles). (Default: 1000)

    warn : bool
        If True (default), a solve that stops without reaching the tolerance logs a WARNING on the
        logger ``feectools.linalg.solvers``. Set it to False for intentionally inexact solves (e.g. an
        inner solve with a small ``maxiter``). The residual of each iteration and a summary of each
        solve are logged at DEBUG level.

    recycle : bool
        If True, a copy of the output is stored in x0 to speed up consecutive calculations of slightly altered
        linear systems. (Default: False)

    restart : int
        Maximum number of steps per cycle (dimension of the Krylov space before a restart). (Default: 30)

    References
    ----------
    Y. Saad, A flexible inner-outer preconditioned GMRES algorithm, SIAM J. Sci. Comput. 14(2), 461-469 (1993),
    `doi:10.1137/0914028 <https://doi.org/10.1137/0914028>`_.
    """
    def __init__(self, A, *, pc=None, x0=None, tol=1e-6, maxiter=1000, warn=True, recycle=False, restart=30):

        assert isinstance(restart, int) and restart >= 1, f"restart must be an int >= 1, got {restart}."
        self._options = {"x0": x0, "pc": pc, "tol": tol, "maxiter": maxiter, "warn": warn, "recycle": recycle,
                         "restart": restart}

        super().__init__(A, **self._options)

        if pc is None:
            self._options['pc'] = IdentityOperator(self.domain)
        else:
            assert isinstance(pc, LinearOperator)

        assert np.issubdtype(np.dtype(self.domain.dtype), np.floating), "FGMRES: real data only."
        self._r = self.domain.zeros()
        self._V = []
        self._Z = []
        self._info = None

    def solve(self, b, out=None):
        """
        Solve A x = b with flexible GMRES.
        Info can be accessed using get_info(), see :func:~`basic.InverseLinearOperator.get_info`.

        Parameters
        ----------
        b : feectools.linalg.basic.Vector
            Right-hand-side vector of linear system.

        out : feectools.linalg.basic.Vector | NoneType
            The output vector, or None (optional).

        Returns
        -------
        x : feectools.linalg.basic.Vector
            Numerical solution of the linear system.
        """
        A = self._A
        options = self._options
        pc = options["pc"]
        tol = options["tol"]
        maxiter = options["maxiter"]
        # residual table only if DEBUG records are handled (checked once per solve, see the module logger)
        log_iterations = logger.isEnabledFor(logging.DEBUG)
        m = options["restart"]

        assert isinstance(b, Vector)
        assert b.space is self._domain
        if out is not None:
            assert isinstance(out, Vector)
            assert out.space is self._codomain

        # Krylov basis and preconditioned vectors (allocated here, as the option may change)
        if len(self._Z) != m:
            self._V = [self.domain.zeros() for _ in range(m + 1)]
            self._Z = [self.codomain.zeros() for _ in range(m)]

        x = options["x0"].copy(out=out)
        r = self._r
        V = self._V
        Z = self._Z

        if log_iterations:
            logger.debug("Flexible GMRES solver:")
            logger.debug("+---------+---------------------+")
            logger.debug("+ Iter. # | L2-norm of residual |")
            logger.debug("+---------+---------------------+")
            template = "| {:7d} | {:19.2e} |"

        k = 0
        res_norm = inf
        while True:
            # r = b - A x
            A.dot(x, out=r)
            r *= -1.0
            r += b
            beta = sqrt(_host(r.inner(r)).real)
            res_norm = beta
            if log_iterations:
                logger.debug(template.format(k, res_norm))
            if beta < tol or k >= maxiter:
                break

            # Arnoldi with modified Gram-Schmidt, Givens rotations on the Hessenberg matrix
            r.copy(out=V[0])
            V[0] *= 1.0 / beta
            H = np.zeros((m + 1, m))
            cs = np.zeros(m)
            sn = np.zeros(m)
            g = np.zeros(m + 1)
            g[0] = beta
            j_end = 0
            for j in range(m):
                k += 1
                pc.dot(V[j], out=Z[j])
                w = A.dot(Z[j], out=V[j + 1])
                for i in range(j + 1):
                    H[i, j] = _host(w.inner(V[i])).real
                    w.mul_iadd(-H[i, j], V[i])
                H[j + 1, j] = sqrt(_host(w.inner(w)).real)
                if H[j + 1, j] > 0.0:
                    w *= 1.0 / H[j + 1, j]
                # apply the previous rotations to column j, then the new one
                for i in range(j):
                    hi, hi1 = H[i, j], H[i + 1, j]
                    H[i, j] = cs[i] * hi + sn[i] * hi1
                    H[i + 1, j] = -sn[i] * hi + cs[i] * hi1
                denom = np.hypot(H[j, j], H[j + 1, j])
                cs[j], sn[j] = (1.0, 0.0) if denom == 0.0 else (H[j, j] / denom, H[j + 1, j] / denom)
                H[j, j] = cs[j] * H[j, j] + sn[j] * H[j + 1, j]
                H[j + 1, j] = 0.0
                g[j + 1] = -sn[j] * g[j]
                g[j] = cs[j] * g[j]
                j_end = j + 1
                res_norm = abs(g[j + 1])
                if log_iterations:
                    logger.debug(template.format(k, res_norm))
                if res_norm < tol or k >= maxiter or denom == 0.0:
                    break

            # x += Z y with H y = g (upper triangular)
            y = np.zeros(j_end)
            for i in range(j_end - 1, -1, -1):
                y[i] = (g[i] - H[i, i + 1:j_end] @ y[i + 1:j_end]) / H[i, i] if H[i, i] != 0.0 else 0.0
            for i in range(j_end):
                x.mul_iadd(y[i], Z[i])

        if log_iterations:
            logger.debug("+---------+---------------------+")

        self._info = {'niter': k, 'success': res_norm < tol, 'res_norm': res_norm}
        _log_result(self)

        if options["recycle"]:
            x.copy(out=self._options["x0"])

        return x

    def dot(self, b, out=None):
        return self.solve(b, out=out)


class UzawaSolver(InverseLinearOperator):
    def __init__(self, A, *, A11, A22, B1, B2,
                x0=None, tol=1e-6, maxiter=1000, warn=True, recycle=False,
                inner_tol=1e-7, inner_maxiter=1000):


        self._options = {
            "x0": x0, "tol": tol, "maxiter": maxiter,
            "warn": warn, "recycle": recycle,
        }
        super().__init__(A, **self._options)

        self._inner_tol = inner_tol if inner_tol is not None else tol
        self._inner_maxiter = inner_maxiter

        self._A11 = A11
        self._A22 = A22
        self._B1  = B1
        self._B2  = B2

        self._A11inv = self._inner_solve(A11, tol=self._inner_tol, maxiter=self._inner_maxiter)
        self._A22inv = self._inner_solve(A22, tol=self._inner_tol, maxiter=self._inner_maxiter)

        self._info = None

    @staticmethod
    def _inner_solve(A, tol=1e-10, maxiter=200):
        """Iterative GMRES inverse — works for non-symmetric positive definite operators."""
        from feectools.linalg.solvers import inverse
        return inverse(A, "gmres", tol=tol, maxiter=maxiter, recycle=True)

    def update_A11(self, A11):
        """Recompute A11 inverse when dt changes."""
        self._A11 = A11
        self._A11inv = self._inner_solve(A11, tol=self._inner_tol, maxiter=self._inner_maxiter)

    def solve(self, b, out=None):

        A11    = self._A11
        A22    = self._A22
        B1     = self._B1
        B2     = self._B2
        A11inv = self._A11inv
        A22inv = self._A22inv

        tol     = self._options["tol"]
        maxiter = self._options["maxiter"]
        # residual table only if DEBUG records are handled (checked once per solve, see the module logger)
        log_iterations = logger.isEnabledFor(logging.DEBUG)
        recycle = self._options["recycle"]

        F    = b[0]
        g    = b[1]
        f_u  = F[0]
        f_ue = F[1]

        # initial guess
        x0 = self._options["x0"]
        if x0 is not None:
            u  = x0[0][0].copy()
            ue = x0[0][1].copy()
            p  = x0[1].copy()
        else:
            u  = A11.domain.zeros()
            ue = A22.domain.zeros()
            p  = B1.codomain.zeros()


        if log_iterations:
            logger.debug("Uzawa solver:")
            logger.debug("+---------+---------------------+")
            logger.debug("+ Iter. # | L2-norm of residual |")
            logger.debug("+---------+---------------------+")
            template = "| {:7d} | {:19.2e} |"

        for iteration in range(1, maxiter + 1):

            # solve A11 * u = f_u - B1^T * p
            rhs_u = f_u - B1.T.dot(p)
            u = A11inv.dot(rhs_u)

            # solve A22 * ue = f_ue - B2^T * p
            rhs_ue = f_ue - B2.T.dot(p)
            ue = A22inv.dot(rhs_ue)

            # constraint residual: R = B1*u + B2*ue - g
            R = B1.dot(u) + B2.dot(ue) - g
            residual_norm = sqrt(_host(R.inner(R)).real)

            if log_iterations:
                logger.debug(template.format(iteration, residual_norm))

            if residual_norm < tol:
                break

            # pressure update: steepest descent step size
            S_R   = B1.dot(A11inv.dot(B1.T.dot(R))) + B2.dot(A22inv.dot(B2.T.dot(R)))
            alpha = _host(R.inner(R)).real / _host(R.inner(S_R)).real
            p    += alpha * R

        if log_iterations:
            logger.debug("+---------+---------------------+")

        self._info = {
            'niter'   : iteration,
            'success' : residual_norm < tol,
            'res_norm': residual_norm,
        }
        _log_result(self)

        if recycle:
            block_u = BlockVector(self.domain.spaces[0], blocks=[u, ue])
            self._options["x0"] = BlockVector(self.domain, blocks=[block_u, p])

        if out is not None:
            out[0][0] = u
            out[0][1] = ue
            out[1]    = p
            return out

        block_u = BlockVector(BlockVectorSpace(A11.domain, A22.domain), blocks=[u, ue])
        return BlockVector(self.domain, blocks=[block_u, p])

    def dot(self, b, out=None):
        return self.solve(b, out=out)


class SchurComplementSolver(InverseLinearOperator):
    def __init__(self, A, *, A11, A22, B1, B2,
                 x0=None, tol=1e-6, maxiter=1000, warn=True, recycle=False,
                 inner_tol=1e-7, inner_maxiter=1000):

        self._options = {
            "x0": x0, "tol": tol, "maxiter": maxiter,
            "warn": warn, "recycle": recycle,
        }
        super().__init__(A, **self._options)

        self._inner_tol     = inner_tol if inner_tol is not None else tol
        self._inner_maxiter = inner_maxiter

        self._A11 = A11
        self._A22 = A22
        self._B1  = B1
        self._B2  = B2

        self._A11inv = self._make_inner_solver(A11, self._inner_tol, self._inner_maxiter)
        self._A22inv = self._make_inner_solver(A22, self._inner_tol, self._inner_maxiter)

        self._Sinv = self._build_schur_solver()

        self._info = None

    def _make_inner_solver(self, A, tol, maxiter):
        from feectools.linalg.solvers import inverse
        return inverse(A, "gmres", tol=tol, maxiter=maxiter, recycle=True)

    def _build_schur_operator(self):
        return (self._B1 @ self._A11inv @ self._B1.T
              + self._B2 @ self._A22inv @ self._B2.T)

    def _build_schur_solver(self):
        from feectools.linalg.solvers import inverse
        S = self._build_schur_operator()
        return inverse(S, "gmres",
                       tol=self._options["tol"],
                       maxiter=self._options["maxiter"],
                       warn=self._options["warn"],
                       recycle=self._options["recycle"])

    def update_A11(self, A11):
        """Recompute A11 inverse and update Schur operator when dt changes."""
        self._A11    = A11
        self._A11inv = self._make_inner_solver(A11, self._inner_tol, self._inner_maxiter)
        # update operator in-place so Sinv keeps its recycled state
        self._Sinv.linop = self._build_schur_operator()

    def solve(self, b, out=None):

        A11inv = self._A11inv
        A22inv = self._A22inv
        B1     = self._B1
        B2     = self._B2
        Sinv   = self._Sinv

        F    = b[0]
        g    = b[1]
        f_u  = F[0]
        f_ue = F[1]

        # Schur complement RHS: B1*u_f + B2*ue_f - g
        rhs_p = B1.dot(A11inv.dot(f_u)) + B2.dot(A22inv.dot(f_ue)) - g

        # solve S * p = rhs_p
        p = Sinv.dot(rhs_p)

        # recover velocities
        u  = A11inv.dot(f_u  - B1.T.dot(p))
        ue = A22inv.dot(f_ue - B2.T.dot(p))

        self._info = Sinv.get_info()

        if self._options["recycle"]:
            block_u = BlockVector(self.domain.spaces[0], blocks=[u, ue])
            self._options["x0"] = BlockVector(self.domain, blocks=[block_u, p])

        if out is not None:
            out[0][0] = u
            out[0][1] = ue
            out[1]    = p
            return out

        block_u = BlockVector(self.domain.spaces[0], blocks=[u, ue])
        return BlockVector(self.domain, blocks=[block_u, p])

    def dot(self, b, out=None):
        return self.solve(b, out=out)
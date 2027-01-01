"""Optimizer functions for viscoelastic filament inference."""
from typing import Any, Callable, Dict, List, Tuple, Optional, Type
from contextlib import contextmanager
import copy
import signal

import numpy as np
from scipy.optimize import minimize, dual_annealing, OptimizeResult, Bounds
from scipy.stats import qmc
from joblib import Parallel, delayed

from inference.transforms import (
    to_log10_scale, from_log10_scale, to_bounded_scale, from_bounded_scale,
    to_log10_bounded_scale, from_log10_bounded_scale, log10_or_inf,
)



# --- Formatting helpers ---

def format_value(val, precision=2):
    """Format a single float value for readability."""
    if isinstance(val, (int, float)):
        if val == 0:
            return "0"
        abs_val = abs(val)
        if abs_val < 1e-3 or abs_val > 1e6:
            return f"{val:.{precision}e}"
        else:
            return f"{val:.{precision}g}"
    return str(val)


def format_array(arr, precision=2):
    """Format numpy array or list for readability."""
    if isinstance(arr, np.ndarray):
        arr = arr.tolist()
    if isinstance(arr, list):
        formatted = [format_value(v, precision) for v in arr]
        return f"[{', '.join(formatted)}]"
    return str(arr)


"""
basinhopping: The -- modified -- basinhopping global optimization algorithm
"""
import numpy as np
import math
import inspect
import scipy.optimize
from scipy._lib._util import check_random_state, _transition_to_rng

__all__ = ['basinhopping']


_params = (inspect.Parameter('res_new', kind=inspect.Parameter.KEYWORD_ONLY),
           inspect.Parameter('res_old', kind=inspect.Parameter.KEYWORD_ONLY))
_new_accept_test_signature = inspect.Signature(parameters=_params)


class Storage:
    """
    Class used to store the lowest energy structure
    """
    def __init__(self, minres):
        self._add(minres)

    def _add(self, minres):
        self.minres = minres
        self.minres.x = np.copy(minres.x)

    def update(self, minres): # Update if (the local minimization is successful, or if the previous minimization was not successful) AND if the functional has decreased. --> Changed to "Update if the functional has decreased. "

        # if minres.success and (minres.fun < self.minres.fun
        #                         or not self.minres.success):
        #     self._add(minres)
        #     return True

        if (minres.fun < self.minres.fun): # User-customized
            self._add(minres)
            return True        
        else:
            return False

    def get_lowest(self):
        return self.minres


class BasinHoppingRunner:
    """This class implements the core of the basinhopping algorithm.

    x0 : ndarray
        The starting coordinates.
    minimizer : callable
        The local minimizer, with signature ``result = minimizer(x)``.
        The return value is an `optimize.OptimizeResult` object.
    step_taking : callable
        This function displaces the coordinates randomly. Signature should
        be ``x_new = step_taking(x)``. Note that `x` may be modified in-place.
    accept_tests : list of callables
        Each test is passed the kwargs `f_new`, `x_new`, `f_old` and
        `x_old`. These tests will be used to judge whether or not to accept
        the step. The acceptable return values are True, False, or ``"force
        accept"``. If any of the tests return False then the step is rejected.
        If ``"force accept"``, then this will override any other tests in
        order to accept the step. This can be used, for example, to forcefully
        escape from a local minimum that ``basinhopping`` is trapped in.
    disp : bool, optional
        Display status messages.

    """
    def __init__(self, x0, minimizer, step_taking, accept_tests, disp=False):
        self.x = np.copy(x0)
        self.minimizer = minimizer
        self.step_taking = step_taking
        self.accept_tests = accept_tests
        self.disp = disp

        self.nstep = 0

        # initialize return object
        self.res = scipy.optimize.OptimizeResult()
        self.res.minimization_failures = 0

        # do initial minimization
        minres = minimizer(self.x)
        if not minres.success:
            self.res.minimization_failures += 1
            if self.disp:
                print("warning: basinhopping: local minimization failure")
        self.x = np.copy(minres.x)
        self.energy = minres.fun
        self.incumbent_minres = minres  # best minimize result found so far
        if self.disp:
            print(f"basinhopping step {self.nstep}: f {self.energy:g}")

        # initialize storage class
        self.storage = Storage(minres)

        if hasattr(minres, "nfev"):
            self.res.nfev = minres.nfev
        if hasattr(minres, "njev"):
            self.res.njev = minres.njev
        if hasattr(minres, "nhev"):
            self.res.nhev = minres.nhev

    def _monte_carlo_step(self):
        """Do one Monte Carlo iteration

        Randomly displace the coordinates, minimize, and decide whether
        or not to accept the new coordinates.
        """
        # Take a random step.  Make a copy of x because the step_taking
        # algorithm might change x in place
        x_after_step = np.copy(self.x)
        x_after_step = self.step_taking(x_after_step)

        # do a local minimization
        minres = self.minimizer(x_after_step)
        x_after_quench = minres.x
        energy_after_quench = minres.fun
        if not minres.success:
            self.res.minimization_failures += 1
            if self.disp:
                print("warning: basinhopping: local minimization failure")
        if hasattr(minres, "nfev"):
            self.res.nfev += minres.nfev
        if hasattr(minres, "njev"):
            self.res.njev += minres.njev
        if hasattr(minres, "nhev"):
            self.res.nhev += minres.nhev

        # accept the move based on self.accept_tests. If any test is False,
        # then reject the step.  If any test returns the special string
        # 'force accept', then accept the step regardless. This can be used
        # to forcefully escape from a local minimum if normal basin hopping
        # steps are not sufficient.
        accept = True
        for test in self.accept_tests:
            if inspect.signature(test) == _new_accept_test_signature:
                testres = test(res_new=minres, res_old=self.incumbent_minres)
            else:
                testres = test(f_new=energy_after_quench, x_new=x_after_quench,
                               f_old=self.energy, x_old=self.x)

            if testres == 'force accept':
                accept = True
                break
            elif testres is None:
                raise ValueError("accept_tests must return True, False, or "
                                 "'force accept'")
            elif not testres:
                accept = False

        # Report the result of the acceptance test to the take step class.
        # This is for adaptive step taking
        if hasattr(self.step_taking, "report"):
            self.step_taking.report(accept, f_new=energy_after_quench,
                                    x_new=x_after_quench, f_old=self.energy,
                                    x_old=self.x)

        return accept, minres

    def one_cycle(self):
        """Do one cycle of the basinhopping algorithm
        """
        self.nstep += 1
        new_global_min = False

        accept, minres = self._monte_carlo_step()

        if accept:
            self.energy = minres.fun
            self.x = np.copy(minres.x)
            self.incumbent_minres = minres  # best minimize result found so far
            new_global_min = self.storage.update(minres)

        # print some information
        if self.disp:
            self.print_report(minres.fun, accept)
            if new_global_min:
                print(
                    f"found new global minimum on step {self.nstep} with "
                    f"function value {self.energy:g}"
                )

        # save some variables as BasinHoppingRunner attributes
        self.xtrial = minres.x
        self.energy_trial = minres.fun
        self.accept = accept

        return new_global_min

    def print_report(self, energy_trial, accept):
        """print a status update"""
        minres = self.storage.get_lowest()
        print(
            f"basinhopping step {self.nstep}: f {self.energy:g} "
            f"trial_f {energy_trial:g} accepted {accept} "
            f"lowest_f {minres.fun:g}"
        )


class AdaptiveStepsize:
    """
    Class to implement adaptive stepsize.

    This class wraps the step taking class and modifies the stepsize to
    ensure the true acceptance rate is as close as possible to the target.

    Parameters
    ----------
    takestep : callable
        The step taking routine.  Must contain modifiable attribute
        takestep.stepsize
    accept_rate : float, optional
        The target step acceptance rate
    interval : int, optional
        Interval for how often to update the stepsize
    factor : float, optional
        The step size is multiplied or divided by this factor upon each
        update.
    verbose : bool, optional
        Print information about each update

    """
    def __init__(self, takestep, accept_rate=0.5, interval=50, factor=0.9,
                 verbose=True):
        self.takestep = takestep
        self.target_accept_rate = accept_rate
        self.interval = interval
        self.factor = factor
        self.verbose = verbose

        self.nstep = 0
        self.nstep_tot = 0
        self.naccept = 0

    def __call__(self, x):
        return self.take_step(x)

    def _adjust_step_size(self):
        old_stepsize = self.takestep.stepsize
        accept_rate = float(self.naccept) / self.nstep
        if accept_rate > self.target_accept_rate:
            # We're accepting too many steps. This generally means we're
            # trapped in a basin. Take bigger steps.
            self.takestep.stepsize /= self.factor
        else:
            # We're not accepting enough steps. Take smaller steps.
            self.takestep.stepsize *= self.factor
        if self.verbose:
            print(f"adaptive stepsize: acceptance rate {accept_rate:f} target "
                  f"{self.target_accept_rate:f} new stepsize "
                  f"{self.takestep.stepsize:g} old stepsize {old_stepsize:g}")

    def take_step(self, x):
        self.nstep += 1
        self.nstep_tot += 1
        if self.nstep % self.interval == 0:
            self._adjust_step_size()
        return self.takestep(x)

    def report(self, accept, **kwargs):
        "called by basinhopping to report the result of the step"
        if accept:
            self.naccept += 1


class RandomDisplacement:
    """Add a random displacement of maximum size `stepsize` to each coordinate.

    Calling this updates `x` in-place.

    Parameters
    ----------
    stepsize : float, optional
        Maximum stepsize in any dimension
    rng : {None, int, `numpy.random.Generator`}, optional
        Random number generator
    """

    def __init__(self, stepsize=0.5, rng=None):
        self.stepsize = stepsize
        self.rng = check_random_state(rng)

    def __call__(self, x):
        x += self.rng.uniform(-self.stepsize, self.stepsize,
                              np.shape(x))
        return x

class MinimizerWrapper:
    """
    wrap a minimizer function as a minimizer class
    """
    def __init__(self, minimizer, func=None, **kwargs):
        self.minimizer = minimizer
        self.func = func
        self.kwargs = kwargs

    def __call__(self, x0):
        if self.func is None:
            return self.minimizer(x0, **self.kwargs)
        else:
            return self.minimizer(self.func, x0, **self.kwargs)


class Metropolis:
    """Metropolis acceptance criterion.

    Parameters
    ----------
    T : float
        The "temperature" parameter for the accept or reject criterion.
    rng : {None, int, `numpy.random.Generator`}, optional
        Random number generator used for acceptance test.

    """

    def __init__(self, T, rng=None):
        # Avoid ZeroDivisionError since "MBH can be regarded as a special case
        # of the BH framework with the Metropolis criterion, where temperature
        # T = 0." (Reject all steps that increase energy.)
        self.beta = 1.0 / T if T != 0 else float('inf')
        self.rng = check_random_state(rng)

    def accept_reject(self, res_new, res_old):
        """
        Assuming the local search underlying res_new was successful:
        If new energy is lower than old, it will always be accepted.
        If new is higher than old, there is a chance it will be accepted,
        less likely for larger differences.
        """
        with np.errstate(invalid='ignore'):
            # The energy values being fed to Metropolis are 1-length arrays, and if
            # they are equal, their difference is 0, which gets multiplied by beta,
            # which is inf, and array([0]) * float('inf') causes
            #
            # RuntimeWarning: invalid value encountered in multiply
            #
            # Ignore this warning so when the algorithm is on a flat plane, it always
            # accepts the step, to try to move off the plane.
            prod = -(res_new.fun - res_old.fun) * self.beta
            w = math.exp(min(0, prod))

        rand = self.rng.uniform()
        
        # return w >= rand and (res_new.success or not res_old.success)
        return w >= rand # User-customized: overlook success state

    def __call__(self, *, res_new, res_old):
        """
        f_new and f_old are mandatory in kwargs
        """
        return bool(self.accept_reject(res_new, res_old))


@_transition_to_rng("seed", position_num=12, replace_doc=True)
def basinhopping(func, x0, niter=100, T=1.0, stepsize=0.5,
                 minimizer_kwargs=None, take_step=None, accept_test=None,
                 callback=None, interval=50, disp=False, niter_success=None,
                 rng=None, *, target_accept_rate=0.5, stepwise_factor=0.9, minimize_wrapper = scipy.optimize.minimize):
    """Find the global minimum of a function using the basin-hopping algorithm.

    Basin-hopping is a two-phase method that combines a global stepping
    algorithm with local minimization at each step. Designed to mimic
    the natural process of energy minimization of clusters of atoms, it works
    well for similar problems with "funnel-like, but rugged" energy landscapes
    [5]_.

    As the step-taking, step acceptance, and minimization methods are all
    customizable, this function can also be used to implement other two-phase
    methods.

    Parameters
    ----------
    func : callable ``f(x, *args)``
        Function to be optimized.  ``args`` can be passed as an optional item
        in the dict `minimizer_kwargs`
    x0 : array_like
        Initial guess.
    niter : integer, optional
        The number of basin-hopping iterations. There will be a total of
        ``niter + 1`` runs of the local minimizer.
    T : float, optional
        The "temperature" parameter for the acceptance or rejection criterion.
        Higher "temperatures" mean that larger jumps in function value will be
        accepted.  For best results `T` should be comparable to the
        separation (in function value) between local minima.
    stepsize : float, optional
        Maximum step size for use in the random displacement.
    minimizer_kwargs : dict, optional
        Extra keyword arguments to be passed to the local minimizer
        `scipy.optimize.minimize` Some important options could be:

        method : str
            The minimization method (e.g. ``"L-BFGS-B"``)
        args : tuple
            Extra arguments passed to the objective function (`func`) and
            its derivatives (Jacobian, Hessian).

    take_step : callable ``take_step(x)``, optional
        Replace the default step-taking routine with this routine. The default
        step-taking routine is a random displacement of the coordinates, but
        other step-taking algorithms may be better for some systems.
        `take_step` can optionally have the attribute ``take_step.stepsize``.
        If this attribute exists, then `basinhopping` will adjust
        ``take_step.stepsize`` in order to try to optimize the global minimum
        search.
    accept_test : callable, ``accept_test(f_new=f_new, x_new=x_new, f_old=fold, x_old=x_old)``, optional
        Define a test which will be used to judge whether to accept the
        step. This will be used in addition to the Metropolis test based on
        "temperature" `T`. The acceptable return values are True,
        False, or ``"force accept"``. If any of the tests return False
        then the step is rejected. If the latter, then this will override any
        other tests in order to accept the step. This can be used, for example,
        to forcefully escape from a local minimum that `basinhopping` is
        trapped in.
    callback : callable, ``callback(x, f, accept)``, optional
        A callback function which will be called for all minima found. ``x``
        and ``f`` are the coordinates and function value of the trial minimum,
        and ``accept`` is whether that minimum was accepted. This can
        be used, for example, to save the lowest N minima found. Also,
        `callback` can be used to specify a user defined stop criterion by
        optionally returning True to stop the `basinhopping` routine.
    interval : integer, optional
        interval for how often to update the `stepsize`
    disp : bool, optional
        Set to True to print status messages
    niter_success : integer, optional
        Stop the run if the global minimum candidate remains the same for this
        number of iterations.
    rng : `numpy.random.Generator`, optional
        Pseudorandom number generator state. When `rng` is None, a new
        `numpy.random.Generator` is created using entropy from the
        operating system. Types other than `numpy.random.Generator` are
        passed to `numpy.random.default_rng` to instantiate a ``Generator``.

        The random numbers generated only affect the default Metropolis
        `accept_test` and the default `take_step`. If you supply your own
        `take_step` and `accept_test`, and these functions use random
        number generation, then those functions are responsible for the state
        of their random number generator.
    target_accept_rate : float, optional
        The target acceptance rate that is used to adjust the `stepsize`.
        If the current acceptance rate is greater than the target,
        then the `stepsize` is increased. Otherwise, it is decreased.
        Range is (0, 1). Default is 0.5.

        .. versionadded:: 1.8.0

    stepwise_factor : float, optional
        The `stepsize` is multiplied or divided by this stepwise factor upon
        each update. Range is (0, 1). Default is 0.9.

        .. versionadded:: 1.8.0

    Returns
    -------
    res : OptimizeResult
        The optimization result represented as a `OptimizeResult` object.
        Important attributes are: ``x`` the solution array, ``fun`` the value
        of the function at the solution, and ``message`` which describes the
        cause of the termination. The ``OptimizeResult`` object returned by the
        selected minimizer at the lowest minimum is also contained within this
        object and can be accessed through the ``lowest_optimization_result``
        attribute. ``lowest_optimization_result`` will only be updated if a
        local minimization was successful.          
        See `OptimizeResult` for a description of other attributes.

    See Also
    --------
    minimize :
        The local minimization function called once for each basinhopping step.
        `minimizer_kwargs` is passed to this routine.

    Notes
    -----
    Basin-hopping is a stochastic algorithm which attempts to find the global
    minimum of a smooth scalar function of one or more variables [1]_ [2]_ [3]_
    [4]_. The algorithm in its current form was described by David Wales and
    Jonathan Doye [2]_ http://www-wales.ch.cam.ac.uk/.

    The algorithm is iterative with each cycle composed of the following
    features

    1) random perturbation of the coordinates

    2) local minimization

    3) accept or reject the new coordinates based on the minimized function
       value

    The acceptance test used here is the Metropolis criterion of standard Monte
    Carlo algorithms, although there are many other possibilities [3]_.

    This global minimization method has been shown to be extremely efficient
    for a wide variety of problems in physics and chemistry. It is
    particularly useful when the function has many minima separated by large
    barriers. See the `Cambridge Cluster Database
    <https://www-wales.ch.cam.ac.uk/CCD.html>`_ for databases of molecular
    systems that have been optimized primarily using basin-hopping. This
    database includes minimization problems exceeding 300 degrees of freedom.

    See the free software program `GMIN <https://www-wales.ch.cam.ac.uk/GMIN>`_
    for a Fortran implementation of basin-hopping. This implementation has many
    variations of the procedure described above, including more
    advanced step taking algorithms and alternate acceptance criterion.

    For stochastic global optimization there is no way to determine if the true
    global minimum has actually been found. Instead, as a consistency check,
    the algorithm can be run from a number of different random starting points
    to ensure the lowest minimum found in each example has converged to the
    global minimum. For this reason, `basinhopping` will by default simply
    run for the number of iterations `niter` and return the lowest minimum
    found. It is left to the user to ensure that this is in fact the global
    minimum.

    Choosing `stepsize`:  This is a crucial parameter in `basinhopping` and
    depends on the problem being solved. The step is chosen uniformly in the
    region from x0-stepsize to x0+stepsize, in each dimension. Ideally, it
    should be comparable to the typical separation (in argument values) between
    local minima of the function being optimized. `basinhopping` will, by
    default, adjust `stepsize` to find an optimal value, but this may take
    many iterations. You will get quicker results if you set a sensible
    initial value for ``stepsize``.

    Choosing `T`: The parameter `T` is the "temperature" used in the
    Metropolis criterion. Basinhopping steps are always accepted if
    ``func(xnew) < func(xold)``. Otherwise, they are accepted with
    probability::

        exp( -(func(xnew) - func(xold)) / T )

    So, for best results, `T` should to be comparable to the typical
    difference (in function values) between local minima. (The height of
    "walls" between local minima is irrelevant.)

    If `T` is 0, the algorithm becomes Monotonic Basin-Hopping, in which all
    steps that increase energy are rejected.

    .. versionadded:: 0.12.0

    References
    ----------
    .. [1] Wales, David J. 2003, Energy Landscapes, Cambridge University Press,
        Cambridge, UK.
    .. [2] Wales, D J, and Doye J P K, Global Optimization by Basin-Hopping and
        the Lowest Energy Structures of Lennard-Jones Clusters Containing up to
        110 Atoms.  Journal of Physical Chemistry A, 1997, 101, 5111.
    .. [3] Li, Z. and Scheraga, H. A., Monte Carlo-minimization approach to the
        multiple-minima problem in protein folding, Proc. Natl. Acad. Sci. USA,
        1987, 84, 6611.
    .. [4] Wales, D. J. and Scheraga, H. A., Global optimization of clusters,
        crystals, and biomolecules, Science, 1999, 285, 1368.
    .. [5] Olson, B., Hashmi, I., Molloy, K., and Shehu1, A., Basin Hopping as
        a General and Versatile Optimization Framework for the Characterization
        of Biological Macromolecules, Advances in Artificial Intelligence,
        Volume 2012 (2012), Article ID 674832, :doi:`10.1155/2012/674832`

    Examples
    --------
    The following example is a 1-D minimization problem, with many
    local minima superimposed on a parabola.

    >>> import numpy as np
    >>> from scipy.optimize import basinhopping
    >>> func = lambda x: np.cos(14.5 * x - 0.3) + (x + 0.2) * x
    >>> x0 = [1.]

    Basinhopping, internally, uses a local minimization algorithm. We will use
    the parameter `minimizer_kwargs` to tell basinhopping which algorithm to
    use and how to set up that minimizer. This parameter will be passed to
    `scipy.optimize.minimize`.

    >>> minimizer_kwargs = {"method": "BFGS"}
    >>> ret = basinhopping(func, x0, minimizer_kwargs=minimizer_kwargs,
    ...                    niter=200)
    >>> # the global minimum is:
    >>> ret.x, ret.fun
    -0.1951, -1.0009

    Next consider a 2-D minimization problem. Also, this time, we
    will use gradient information to significantly speed up the search.

    >>> def func2d(x):
    ...     f = np.cos(14.5 * x[0] - 0.3) + (x[1] + 0.2) * x[1] + (x[0] +
    ...                                                            0.2) * x[0]
    ...     df = np.zeros(2)
    ...     df[0] = -14.5 * np.sin(14.5 * x[0] - 0.3) + 2. * x[0] + 0.2
    ...     df[1] = 2. * x[1] + 0.2
    ...     return f, df

    We'll also use a different local minimization algorithm. Also, we must tell
    the minimizer that our function returns both energy and gradient (Jacobian).

    >>> minimizer_kwargs = {"method":"L-BFGS-B", "jac":True}
    >>> x0 = [1.0, 1.0]
    >>> ret = basinhopping(func2d, x0, minimizer_kwargs=minimizer_kwargs,
    ...                    niter=200)
    >>> print("global minimum: x = [%.4f, %.4f], f(x) = %.4f" % (ret.x[0],
    ...                                                           ret.x[1],
    ...                                                           ret.fun))
    global minimum: x = [-0.1951, -0.1000], f(x) = -1.0109

    Here is an example using a custom step-taking routine. Imagine you want
    the first coordinate to take larger steps than the rest of the coordinates.
    This can be implemented like so:

    >>> class MyTakeStep:
    ...    def __init__(self, stepsize=0.5):
    ...        self.stepsize = stepsize
    ...        self.rng = np.random.default_rng()
    ...    def __call__(self, x):
    ...        s = self.stepsize
    ...        x[0] += self.rng.uniform(-2.*s, 2.*s)
    ...        x[1:] += self.rng.uniform(-s, s, x[1:].shape)
    ...        return x

    Since ``MyTakeStep.stepsize`` exists basinhopping will adjust the magnitude
    of `stepsize` to optimize the search. We'll use the same 2-D function as
    before

    >>> mytakestep = MyTakeStep()
    >>> ret = basinhopping(func2d, x0, minimizer_kwargs=minimizer_kwargs,
    ...                    niter=200, take_step=mytakestep)
    >>> print("global minimum: x = [%.4f, %.4f], f(x) = %.4f" % (ret.x[0],
    ...                                                           ret.x[1],
    ...                                                           ret.fun))
    global minimum: x = [-0.1951, -0.1000], f(x) = -1.0109

    Now, let's do an example using a custom callback function which prints the
    value of every minimum found

    >>> def print_fun(x, f, accepted):
    ...         print("at minimum %.4f accepted %d" % (f, int(accepted)))

    We'll run it for only 10 basinhopping steps this time.

    >>> rng = np.random.default_rng()
    >>> ret = basinhopping(func2d, x0, minimizer_kwargs=minimizer_kwargs,
    ...                    niter=10, callback=print_fun, rng=rng)
    at minimum 0.4159 accepted 1
    at minimum -0.4317 accepted 1
    at minimum -1.0109 accepted 1
    at minimum -0.9073 accepted 1
    at minimum -0.4317 accepted 0
    at minimum -0.1021 accepted 1
    at minimum -0.7425 accepted 1
    at minimum -0.9073 accepted 1
    at minimum -0.4317 accepted 0
    at minimum -0.7425 accepted 1
    at minimum -0.9073 accepted 1

    The minimum at -1.0109 is actually the global minimum, found already on the
    8th iteration.

    """ # numpy/numpydoc#87  # noqa: E501
    if target_accept_rate <= 0. or target_accept_rate >= 1.:
        raise ValueError('target_accept_rate has to be in range (0, 1)')
    if stepwise_factor <= 0. or stepwise_factor >= 1.:
        raise ValueError('stepwise_factor has to be in range (0, 1)')

    x0 = np.array(x0)

    # set up the np.random generator
    rng = check_random_state(rng)

    # set up minimizer
    if minimizer_kwargs is None:
        minimizer_kwargs = dict()
    # wrapped_minimizer = MinimizerWrapper(scipy.optimize.minimize, func, **minimizer_kwargs)
    wrapped_minimizer = MinimizerWrapper(minimize_wrapper, func, **minimizer_kwargs) # User-customized

    # set up step-taking algorithm
    if take_step is not None:
        if not callable(take_step):
            raise TypeError("take_step must be callable")
        # if take_step.stepsize exists then use AdaptiveStepsize to control
        # take_step.stepsize
        if hasattr(take_step, "stepsize"):
            take_step_wrapped = AdaptiveStepsize(
                take_step, interval=interval,
                accept_rate=target_accept_rate,
                factor=stepwise_factor,
                verbose=disp)
        else:
            take_step_wrapped = take_step
    else:
        # use default
        displace = RandomDisplacement(stepsize=stepsize, rng=rng)
        take_step_wrapped = AdaptiveStepsize(displace, interval=interval,
                                             accept_rate=target_accept_rate,
                                             factor=stepwise_factor,
                                             verbose=disp)

    # set up accept tests
    accept_tests = []
    if accept_test is not None:
        if not callable(accept_test):
            raise TypeError("accept_test must be callable")
        accept_tests = [accept_test]

    # use default (Metropolis acceptance criterion)
    metropolis = Metropolis(T, rng=rng)
    accept_tests.append(metropolis)

    if niter_success is None:
        niter_success = niter + 2

    bh = BasinHoppingRunner(x0, wrapped_minimizer, take_step_wrapped,
                            accept_tests, disp=disp)

    # The wrapped minimizer is called once during construction of
    # BasinHoppingRunner, so run the callback
    if callable(callback):
        # val = callback(bh.storage.minres.x, bh.storage.minres.fun, True)
        x0 = np.copy(bh.storage.minres.x) # User-customized
        val = callback(x0, bh.storage.minres.fun, True) # User-customized
        if val is not None:
            if val:
                message = ["callback function requested stop before iteration loop by"
                            "returning True"]
                niter = 0
    # start main iteration loop
    count, i = 0, 0
    message = ["requested number of basinhopping iterations completed"
            " successfully"]
    for i in range(niter):
        new_global_min = bh.one_cycle()

        if callable(callback):

            # should we pass a copy of x?
            # val = callback(bh.xtrial, bh.energy_trial, bh.accept)
            xtrial = np.copy(bh.xtrial) # User-customized
            val = callback(xtrial, bh.energy_trial, bh.accept) # User-customized

            if val is not None:
                if val:
                    message = ["callback function requested stop early by"
                               "returning True"]
                    break

        count += 1
        if new_global_min:
            count = 0
        elif count > niter_success:
            message = ["success condition satisfied"]
            break

    # prepare return object
    res = bh.res
    res.lowest_optimization_result = bh.storage.get_lowest()
    res.x = np.copy(res.lowest_optimization_result.x)
    res.fun = res.lowest_optimization_result.fun
    res.message = message
    res.nit = i + 1
    res.success = res.lowest_optimization_result.success
    return res
### Optimization schemes

def _trajectory_snapshot(
    X_local,
    F_local,
    X_global,
    F_global,
    context_global=None,
    accept_global=None,
):
    """Return a deep-copied trajectory dict compatible with final results."""
    snapshot = {
        "X_local": copy.deepcopy(list(X_local)),
        "F_local": copy.deepcopy(list(F_local)),
        "X_global": copy.deepcopy(list(X_global)),
        "F_global": copy.deepcopy(list(F_global)),
    }
    if context_global is not None:
        snapshot["context_global"] = copy.deepcopy(list(context_global))
    if accept_global is not None:
        snapshot["accept_global"] = copy.deepcopy(list(accept_global))
    return snapshot


def _emit_trajectory(trajectory_callback, *args, **kwargs):
    if not callable(trajectory_callback):
        return
    try:
        trajectory_callback(_trajectory_snapshot(*args, **kwargs))
    except Exception:
        pass


def _scipy_local_optimizer(
    objective,
    x0,
    bounds=None,
    method="L-BFGS-B",
    jac=None,
    options=None,
    trajectory_callback=None,
):
    """Shared wrapper for bound-compatible SciPy local minimizers."""
    X_local = []
    F_local = []
    X_global = []
    F_global = []
    context_global = []

    x_start = np.asarray(x0, dtype=float)
    try:
        f_start = float(objective(x_start))
    except Exception:
        f_start = np.nan
    X_local.append(copy.deepcopy(x_start))
    F_local.append(f_start)
    _emit_trajectory(
        trajectory_callback,
        X_local, F_local, X_global, F_global, context_global,
    )

    def capture(intermediate_result):
        try:
            x_value = np.asarray(intermediate_result.x, dtype=float)
            f_value = float(intermediate_result.fun)
        except AttributeError:
            x_value = np.asarray(intermediate_result, dtype=float)
            try:
                f_value = float(objective(x_value))
            except Exception:
                f_value = np.nan
        X_local.append(copy.deepcopy(x_value))
        F_local.append(f_value)
        _emit_trajectory(
            trajectory_callback,
            X_local, F_local, X_global, F_global, context_global,
        )

    result = minimize(
        fun=objective,
        x0=x_start,
        method=method,
        jac=jac,
        bounds=bounds,
        callback=capture,
        options=dict(options or {}),
    )

    # Ensure at least the final optimum is present even when no iteration
    # callback fired (for example, when the initial point is already optimal).
    final_x = np.asarray(result.x, dtype=float)
    if not X_local or not np.allclose(
        X_local[-1], final_x, rtol=1e-12, atol=1e-15, equal_nan=True
    ):
        X_local.append(copy.deepcopy(final_x))
        F_local.append(float(getattr(result, "fun", np.nan)))

    result.X_local = X_local
    result.F_local = F_local
    result.X_global = X_global
    result.F_global = F_global
    result.context_global = context_global
    _emit_trajectory(
        trajectory_callback,
        X_local, F_local, X_global, F_global, context_global,
    )
    return result


def lbfgsb_optimizer(
    objective,
    x0,
    bounds=None,
    options=None,
    trajectory_callback=None,
):
    """Local L-BFGS-B minimization with bounded finite-difference gradients."""
    defaults = {"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-10}
    defaults.update(options or {})
    return _scipy_local_optimizer(
        objective,
        x0,
        bounds=bounds,
        method="L-BFGS-B",
        jac="3-point",
        options=defaults,
        trajectory_callback=trajectory_callback,
    )


def nelder_mead_optimizer(
    objective,
    x0,
    bounds=None,
    options=None,
    trajectory_callback=None,
):
    """Local derivative-free Nelder-Mead minimization."""
    defaults = {"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-10}
    defaults.update(options or {})
    return _scipy_local_optimizer(
        objective,
        x0,
        bounds=bounds,
        method="Nelder-Mead",
        jac=None,
        options=defaults,
        trajectory_callback=trajectory_callback,
    )


def powell_optimizer(
    objective,
    x0,
    bounds=None,
    options=None,
    trajectory_callback=None,
):
    """Local derivative-free Powell minimization."""
    defaults = {"maxiter": 2000, "xtol": 1e-6, "ftol": 1e-10}
    defaults.update(options or {})
    return _scipy_local_optimizer(
        objective,
        x0,
        bounds=bounds,
        method="Powell",
        jac=None,
        options=defaults,
        trajectory_callback=trajectory_callback,
    )


def slsqp_optimizer(
    objective,
    x0,
    bounds=None,
    options=None,
    trajectory_callback=None,
):
    """Local SLSQP minimization respecting parameter bounds."""
    defaults = {"maxiter": 500, "ftol": 1e-10}
    defaults.update(options or {})
    return _scipy_local_optimizer(
        objective,
        x0,
        bounds=bounds,
        method="SLSQP",
        jac=None,
        options=defaults,
        trajectory_callback=trajectory_callback,
    )


def identity_optimizer(
    objective,
    x0,
    bounds=None,
    local_minimizer_kwargs: Dict[str, Any] = None,
    global_minimizer_kwargs: Dict[str, Any] = None,    
):
    """ Returns the initial guess. 
    This optimizer is used to compute hessian and other quantities directly at the initial guess position.
    """

    return OptimizeResult(
        x=x0,
        success=True,
        fun=0,
        message='optimiser corresponds to identity function.',
        nit=0,
        nfev=0,
    )

class RandomDisplacementBounds:
    """random displacement with bounds:  see: https://stackoverflow.com/a/21967888/2320035
        Modified: dropped acceptance-rejection sampling
    """
    def __init__(self, bounds, stepsize):
        self.bounds = bounds
        self.stepsize = stepsize

    def __call__(self, x):
        """take a random step but ensure the new position is within the bounds """

        sl, sb = self.bounds.residual(x) # Lower and upper residual between x and the bounds
        min_step = np.maximum(-sl, -self.stepsize)
        max_step = np.minimum(sb, self.stepsize)

        random_step = np.random.uniform(low=min_step, high=max_step, size=x.shape)
        xnew = x + random_step

        return xnew

def basinhopping_optimizer(
    objective,
    x0,
    bounds=None,
    local_minimizer_kwargs: Dict[str, Any] = None,
    global_minimizer_kwargs: Dict[str, Any] = None,
    trajectory_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
):
    """
    Basin-hopping with local minimization (L-BFGS-B by default).
    
    Combines global optimization (basin-hopping) with local optimization (L-BFGS-B),
    using bounded random displacement for exploration and optional Jacobian and Hessian computation.
    
    Args (Individual):
        objective: Callable(flat_array) -> scalar loss
        x0: Initial guess (flat array)
        bounds: Bounds object (scipy.optimize.Bounds or custom with .residual() method), shared between global and local optimizers
    
    Args (Local Minimizer):
        local_minimizer_kwargs: Dict with L-BFGS-B configuration by default:
            {
                'method': 'L-BFGS-B', # Local optimization method
                'jac': '3-point',  # Jacobian specification
                'options':{
                    'ftol':1e-10, 
                    'gtol':1e-10, 
                    'eps': 1e-8, 
                    'finite_diff_rel_step':None,
                    }
                ... (other local optimizer options) # 'maxiter': 1000,
            }
    
    Args (Global Minimizer):
        global_minimizer_kwargs: Dict with basin-hopping configuration:
            {
                'niter': 49,  # Basin-hopping iterations
                'stepsize': 5,  # Maximum step size for perturbations
                'T': 1,  # Temperature for Metropolis acceptance
                'tol': 1e-10,  # Early stopping tolerance --> Not in basinhopping function
                'stepwise_factor':1-1e-16, # Stepsize multiplication/division factor
            }
    
    Returns:
        OptimizeResult with:
        - x: Optimal parameters
        - fun: Final loss value
        - success: Convergence success flag
        - nit: Number of basin-hopping iterations
        - X_local, F_local: Local optimization trajectories
        - X_global, F_global, accept_global: Global search trajectory
    """
    
    # --- Set defaults (copy caller dictionaries before mutating them) ---
    local_minimizer_kwargs = copy.deepcopy(local_minimizer_kwargs) if local_minimizer_kwargs else {
        'method': 'L-BFGS-B', # Local optimization method
        'jac': '3-point',  # Jacobian specification
        'options':{
            'ftol':1e-10,  # Functional tolerance for local minimizer
            'gtol':1e-10,  # Gradient tolerance for local minimizer
            'eps': 1e-8,  # ?
            'finite_diff_rel_step':None, # ?
        }
    }

    global_minimizer_kwargs = copy.deepcopy(global_minimizer_kwargs) if global_minimizer_kwargs else {
        'niter': 49,  # Basin-hopping iterations
        'stepsize': 10,  # Maximum step size for perturbations
        'T': 1,  # Temperature for Metropolis acceptance
        'tol': 1e-10,  # Early stopping tolerance
        'stepwise_factor':1 - 1e-16, # Stepsize multiplication factor per update
    }
    
    # --- Extract global minimizer parameters ---
    niter = global_minimizer_kwargs.pop('niter', 49)
    T = global_minimizer_kwargs.pop('T', 1)
    stepsize = global_minimizer_kwargs.pop('stepsize', 10)
    stepwise_factor = global_minimizer_kwargs.pop('stepwise_factor', 1-1e-16)
    tol = global_minimizer_kwargs.pop('tol', 1e-10)
    
    # --- Extract local minimizer parameters ---
    method = local_minimizer_kwargs.pop('method', "L-BFGS-B")
    jac = local_minimizer_kwargs.pop(
        'jac', '3-point' if method == "L-BFGS-B" else None
    )
    options = local_minimizer_kwargs.pop(
        'options', {
            'ftol':1e-10, 
            'gtol':1e-10, 
            'eps': 1e-8, 
            'finite_diff_rel_step':None,
        })
    
    X_local = []
    F_local = []
    X_global = []
    F_global = []
    accept_global = []
    
    # --- Local minimization wrapper ---
    def wrapped_minimize(fun, x0, args=(), method=None, jac=None, hess=None, 
                        hessp=None, bounds=None, constraints=(), tol=None, 
                        callback=None, options=None):
        """Wrapper to capture starting point of each local minimization."""
        
        x = copy.deepcopy(x0)
        f = fun(x)
        X_local.append([x])
        F_local.append([f])
        _emit_trajectory(
            trajectory_callback,
            X_local, F_local, X_global, F_global, None, accept_global,
        )
        
        result_minimize = minimize(
            fun, x0, args=args, method=method, jac=jac, hess=hess, hessp=hessp,
            bounds=bounds, constraints=constraints, tol=tol, callback=callback,
            options=options,
        )

        print(result_minimize)
        return result_minimize
    
    # --- Callback for local minimizer (L-BFGS-B) ---
    def local_callback_function(*, intermediate_result):
        """Capture each iteration of L-BFGS-B."""
        x_loc = copy.deepcopy(intermediate_result.x)
        f_loc = copy.deepcopy(intermediate_result.fun)
        X_local[-1].append(x_loc)
        F_local[-1].append(f_loc)
        _emit_trajectory(
            trajectory_callback,
            X_local, F_local, X_global, F_global, None, accept_global,
        )
    
    # --- Callback for global minimizer (basin-hopping) ---
    def global_callback_function(x, f, accept):
        """Capture each basin-hopping step."""
        X_global.append(copy.deepcopy(x))
        F_global.append(copy.deepcopy(f))
        accept_global.append(accept)
        _emit_trajectory(
            trajectory_callback,
            X_local, F_local, X_global, F_global, None, accept_global,
        )
        
        # Early stopping if tolerance reached
        if f < tol:
            return True
        return False
    
    # --- Local minimizer full configuration ---

    local_minimizer_kwargs.update({
        'method':method,
        'jac':jac,
        'options': options,        
        "bounds": bounds,
        "callback": local_callback_function,
    })
    
    # --- Global minimizer full configuration ---
    bounded_step = RandomDisplacementBounds(bounds = bounds, stepsize=stepsize)

    global_minimizer_kwargs.update({
        'niter': niter,
        'stepsize':stepsize,
        'stepwise_factor':stepwise_factor,
        'T':T,
        'callback': global_callback_function,
        'minimize_wrapper': wrapped_minimize,
        'take_step': bounded_step,
    })
    
    ret = basinhopping(
        func=objective,
        x0=x0,
        minimizer_kwargs=local_minimizer_kwargs,
        **global_minimizer_kwargs,
    )
    
    x_final = ret.x
    
    # --- Attach optimization history ---
    ret.X_local = X_local
    ret.F_local = F_local
    ret.X_global = X_global
    ret.F_global = F_global
    ret.accept_global = accept_global
    _emit_trajectory(
        trajectory_callback,
        X_local, F_local, X_global, F_global, None, accept_global,
    )
    
    return ret

class TimeoutException(Exception):
    pass

@contextmanager
def timeout(seconds):
    """Context manager that raises TimeoutException after specified seconds."""
    def signal_handler(signum, frame):
        raise TimeoutException(f'Optimization exceeded {seconds} seconds')
    
    # Set the signal handler and alarm
    signal.signal(signal.SIGALRM, signal_handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)  # Cancel the alarm

def dual_annealing_wrapper(
        func,
        bounds,
        x0,
        maxiter,
        minimizer_kwargs,
        initial_temp,
        restart_temp_ratio,
        visit,
        accept,
        maxfun,
        seed,
        no_local_search,
        callback,
        timeout_seconds=1200,
    ):
    """
    Wrapper around scipy.optimize.dual_annealing that returns an OptimizeResult
    with success=False and fun=np.inf if the optimization fails or raises an exception.
    
    Parameters
    ----------
    *args, **kwargs
        Passed to dual_annealing.
    
    Returns
    -------
    OptimizeResult
        Result object with success, fun, x, message, and other fields populated.
    """
    
    try:
        with timeout(int(timeout_seconds)):
            return dual_annealing(
                func=func,
                bounds=bounds,
                x0=x0,
                maxiter=maxiter,
                minimizer_kwargs=minimizer_kwargs,
                initial_temp=initial_temp,
                restart_temp_ratio=restart_temp_ratio,
                visit=visit,
                accept=accept,
                maxfun=maxfun,
                seed=seed,
                no_local_search=no_local_search,
                callback=callback,
            )
    except Exception as e:
        print(f"Exception: {e}")
        return OptimizeResult(
            x=np.ones_like(x0)*np.nan,
            success=False,
            fun=np.inf,
            message=f'dual_annealing failed: {str(e)}',
            nit=0,
            nfev=0,            
        )

def dual_annealing_optimizer(
    objective,
    x0,
    bounds=None,
    local_minimizer_kwargs: Dict[str, Any] = None,
    global_minimizer_kwargs: Dict[str, Any] = None,
    use_log10_bounded_transform: bool = True,
    trajectory_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
):
    """
    Dual annealing with optional post-optimization local minimization (L-BFGS-B by default).
    
    Combines global optimization (dual annealing) with optional local optimization (L-BFGS-B),
    capturing optimization trajectories for analysis.

    Optionally applies log10 + tanh transformation to handle parameters across multiple
    orders of magnitude and map bounded/semi-bounded domains to unbounded space.
    
    Args (Individual):
        objective: Callable(flat_array) -> scalar loss
        x0: Initial guess (flat array)
        bounds: Bounds object (scipy.optimize.Bounds or custom with .residual() method)
    
    Args (Local Minimizer):
        local_minimizer_kwargs: Dict with L-BFGS-B configuration (applied post-annealing):
            {
                'method': 'L-BFGS-B',  # Local optimization method
                'jac': '3-point',  # Jacobian specification
                'options':{
                    'ftol': 1e-10, 
                    'gtol': 1e-10, 
                    'eps': 1e-8, 
                    'finite_diff_rel_step': None,
                }
                ... (other local optimizer options)
            }
    
    Args (Global Minimizer):
        global_minimizer_kwargs: Dict with dual annealing configuration:
            {
                'maxiter': 1000,  # Maximum iterations
                'initial_temp': 40,  # Initial temperature
                'restart_temp_ratio': 1e-3,  # Restart temperature ratio
                'visit': 2.62,  # Visit parameter
                'accept': -5.0,  # Accept parameter
                'maxfun':10000000, # Soft limit for the number of objective function calls
                'seed': None,  # Random seed for reproducibility
                'no_local_search':False, # Whether to apply local search or not
                'tol': 1e-10,  # Early stopping tolerance
            }

    Args (Transformation):
        use_log10_tanh_transform: bool (default True)
            If True, apply log10 + tanh transformation to bounded/semi-bounded domains
            and optimize in bounded space. Provides better scaling for multi-magnitude parameters.
    
    Returns:
        OptimizeResult with:
        - x: Optimal parameters
        - fun: Final loss value
        - success: Convergence success flag
        - nit: Number of dual annealing iterations
        - X_global: Global search trajectory
        - F_global: Function values along trajectory
        - X_local: Local optimization trajectory (if enabled)
        - F_local: Function values from local minimization (if enabled)
    """

    # --- Transform bounds and objective if requested ---
    if use_log10_bounded_transform and bounds is not None:

        # Transform initial guess to (-1, 1) space
        y0, _, transform_params_x0 = to_log10_bounded_scale(x0, bounds)
        
        # Create bounds for the transformed space [-1, 1]^n
        n_params = len(y0)
        bounds_transformed = Bounds(
            lb=np.full(n_params, -1.0),
            ub=np.full(n_params, 1.0)
        )
        
        # Wrap objective to transform from (-1, 1) back to original space
        def objective_transformed(y):
            x, _ = from_log10_bounded_scale(y, transform_params_x0)
            return objective(x)

        # Store transformation info for later use
        transform_info = {
            'enabled': True,
            'bounds_original': (bounds.lb, bounds.ub),
            'transform_params_template': transform_params_x0,
        }        

        # Use [-1, 1]^n bounds for optimization
        bounds_opt = bounds_transformed
        x0_opt = y0
        objective_opt = objective_transformed

    else:
        # No transformation
        bounds_opt = bounds
        x0_opt = x0
        objective_opt = objective
        transform_info = {'enabled': False}            

    # --- Trajectory tracking ---
    X_global = []
    F_global = []
    X_local = []
    F_local = []
    context_global = []
    early_stop = {'flag': False}  # Mutable container

    # Convert Bounds object to list of finite tuples for dual_annealing
    if hasattr(bounds, 'lb') and hasattr(bounds, 'ub'):
        lb = np.asarray(bounds_opt.lb)
        ub = np.asarray(bounds_opt.ub)
        # Convert Bounds object to list of tuples
        bounds_list = list(zip(lb, ub))
    else:
        bounds_list = bounds_opt  # Already a list of tuples    
    
    # --- Callback for dual annealing ---
    def global_callback_function(x, f, context):
        """
        Capture minima from dual annealing.
        """
        context_dict = {
            0: 'minimum detected in the annealing process', 
            1: 'detection occurred in the local search process', 
            2: 'detection done in the dual annealing process',
        }

        # Transform back to original space if transformation was applied
        if transform_info['enabled']:
            x_original, _ = from_log10_bounded_scale(x, transform_info['transform_params_template'])
        else:
            x_original = x

        print(f"{context_dict[context]}, x = {format_array(x_original)}, f = {f:.1e}")
        if context == 1:  # Local search detected minimum
            X_local.append(copy.deepcopy(x_original))
            F_local.append(copy.deepcopy(f))
        else: # context == 0 or 2 (annealing or dual annealing process)
            X_global.append(copy.deepcopy(x_original))
            F_global.append(copy.deepcopy(f))
            context_global.append(context)
        _emit_trajectory(
            trajectory_callback,
            X_local, F_local, X_global, F_global, context_global,
        )
        
        # Early stopping if tolerance reached
        if f < tol:
            early_stop['flag'] = True  # Modify the dict
            return True
        return False

    # --- Set defaults for global minimizer (copy caller dict before popping) ---
    global_minimizer_kwargs = copy.deepcopy(global_minimizer_kwargs) if global_minimizer_kwargs else {
        'maxiter': 1000,
        'initial_temp': 40,
        'restart_temp_ratio': 1e-3,
        'visit': 2.62,
        'accept': -5.0,
        'maxfun':10000000,
        'seed': None,
        'no_local_search':False,
        'tol': 1e-10,
    }
    
    # --- Extract global minimizer parameters ---
    maxiter = global_minimizer_kwargs.pop('maxiter', 1000)
    initial_temp = global_minimizer_kwargs.pop('initial_temp', 40)
    restart_temp_ratio = global_minimizer_kwargs.pop('restart_temp_ratio', 1e-3)
    visit = global_minimizer_kwargs.pop('visit', 2.62)
    accept = global_minimizer_kwargs.pop('accept', -5.0)
    maxfun = global_minimizer_kwargs.pop('maxfun', 10000000)
    seed = global_minimizer_kwargs.pop('seed', None)
    no_local_search = global_minimizer_kwargs.pop('no_local_search', False)
    tol = global_minimizer_kwargs.pop('tol', 1e-10)

    # --- Set defaults for local minimizer (copy caller dict before updating) ---
    local_minimizer_kwargs = copy.deepcopy(local_minimizer_kwargs) if local_minimizer_kwargs else {
        'method': 'L-BFGS-B',
        'jac': '3-point',
        'options': {
            'ftol': 1e-10,
            'gtol': 1e-10,
            'eps': 1e-8,
            'finite_diff_rel_step': None,
        },
    }
    local_minimizer_kwargs['bounds'] = bounds_opt
    
    # --- Run dual annealing ---
    ret = dual_annealing_wrapper(
        func=objective_opt,
        bounds=bounds_list,
        x0=x0_opt,
        maxiter=maxiter,
        minimizer_kwargs=local_minimizer_kwargs,
        initial_temp=initial_temp,
        restart_temp_ratio=restart_temp_ratio,
        visit=visit,
        accept=accept,
        maxfun=maxfun,
        seed=seed,
        no_local_search=no_local_search,
        callback=global_callback_function,
        timeout_seconds=1200,
    )

    # --- Transform solution back to original space if needed ---
    if transform_info['enabled']:
        ret.x, _ = from_log10_bounded_scale(ret.x, transform_info['transform_params_template'])

    # --- Attach optimization history ---
    ret.X_global = X_global
    ret.F_global = F_global
    ret.X_local = X_local
    ret.F_local = F_local
    ret.context_global = context_global
    ret.transform_info = transform_info
    _emit_trajectory(
        trajectory_callback,
        X_local, F_local, X_global, F_global, context_global,
    )

    # --- Success if early stop ---
    if early_stop['flag']:
        ret.success = True
    
    return ret

def dual_annealing_optimizer_multistart( # TODO: early stop of the multi-inferences when f<ftol (e.g., 1e-14)
    objective,
    x0,
    bounds=None,
    n_starts: int = 10,
    local_minimizer_kwargs: Dict[str, Any] = None,
    global_minimizer_kwargs: Dict[str, Any] = None,
    use_log10_bounded_transform: bool = True,
    n_jobs: int = -1,
    seed: int = None,
):
    """
    Multi-start dual annealing with parallel execution.
    
    Runs `n_starts` independent dual annealing optimizations with diverse initial guesses
    in parallel, then returns the best result.
    
    Args:
        objective: Callable(flat_array) -> scalar loss
        bounds: Bounds object (scipy.optimize.Bounds with .lb, .ub attributes)
        n_starts: Number of independent dual annealing runs (default 10)
        local_minimizer_kwargs: L-BFGS-B configuration for dual annealing's internal search
        global_minimizer_kwargs: Dual annealing configuration
        use_log10_bounded_transform: If True, apply log10 + tanh transformation
        n_jobs: Number of parallel jobs (-1 = all CPUs, 1 = serial)
        seed: Random seed for reproducible initial guess generation
    
    Returns:
        OptimizeResult with:
        - x: Optimal parameters (best from all runs)
        - fun: Final loss value (best from all runs)
        - success: Convergence success flag
        - nit: Number of iterations (from best run)
        - X_global, F_global, X_local, F_local: Optimization history (best run)
        - results_all_starts: List of OptimizeResult from all n_starts runs
        - best_start_id: Index of the best run
        - all_losses: Loss values from all n_starts runs
    """

    # --- Generate diverse initial guesses ---
    x0_list = _generate_diverse_starts(bounds, n_starts, seed=seed, use_log_scale=use_log10_bounded_transform)

    print(f"[Multi-start] Generating {n_starts} diverse initial guesses...")
    for i, x0_ in enumerate(x0_list):
        print(f"  Start {i:2d}: x = {format_array(x0_)}, f = {format_value(objective(x0_))}")

    # --- Run dual annealing in parallel ---
    print(f"bounds = {bounds}")
    print(f"\n[Multi-start] Running {n_starts} dual annealing instances in parallel (n_jobs={n_jobs})...")
    results_all_starts = Parallel(n_jobs=n_jobs)(
        delayed(dual_annealing_optimizer)(
            objective=objective,
            x0=x0_,
            bounds=bounds,
            local_minimizer_kwargs=local_minimizer_kwargs,
            global_minimizer_kwargs=global_minimizer_kwargs,
            use_log10_bounded_transform=use_log10_bounded_transform,
        )
        for x0_ in x0_list
    )

    # --- Extract losses from all runs ---
    all_losses = [ret.fun for ret in results_all_starts]
    best_idx = np.argmin(all_losses)
    result_best = results_all_starts[best_idx]

    print(f"\n[Multi-start] Completed all {n_starts} runs.")
    print(f"[Multi-start] Loss summary (all runs):")
    for i, loss in enumerate(all_losses):
        marker = " <-- BEST" if i == best_idx else ""
        print(f"  Start {i}: f = {loss:.2e}{marker}")

    # --- Attach metadata ---
    result_best.results_all_starts = results_all_starts
    result_best.best_start_id = best_idx
    result_best.all_losses = all_losses
    result_best.n_starts = n_starts

    print(f"\n[Multi-start] Best result from start {best_idx}: f = {result_best.fun:.2e}")

    return result_best

def _generate_diverse_starts(bounds, n_starts: int, seed=None, use_log_scale: bool = True):
    """
    Generate `n_starts` diverse initial guesses using Latin hypercube sampling.

    Log-scale sampling is applied only to dimensions with strictly positive
    finite bounds.  Dimensions with a zero lower bound use a small positive
    floor (12 decades below the upper bound) so sampling stays finite and
    covers the useful multi-magnitude range without producing ``log10(0)``.
    Other non-positive/negative dimensions fall back to linear sampling.

    Args:
        bounds: scipy.optimize.Bounds with .lb, .ub attributes
        n_starts: Number of samples
        seed: Random seed
        use_log_scale: If True, sample uniformly in log10 space where valid

    Returns:
        List of initial guesses (numpy arrays in original space)
    """

    rng = np.random.default_rng(seed)

    # Extract bounds
    lb = np.asarray(bounds.lb, dtype=float)
    ub = np.asarray(bounds.ub, dtype=float)
    n_params = len(lb)

    # Latin hypercube sampling in [0, 1]^n
    sampler = qmc.LatinHypercube(d=n_params, seed=rng)
    samples_unit = sampler.random(n_starts)  # Shape: (n_starts, n_params)

    values = np.empty_like(samples_unit, dtype=float)
    tiny = np.finfo(float).tiny
    for j in range(n_params):
        a = float(lb[j])
        b = float(ub[j])
        u = samples_unit[:, j]
        if a == b:
            values[:, j] = a
            continue
        if (
            use_log_scale
            and np.isfinite(a)
            and np.isfinite(b)
            and b > 0.0
            and a >= 0.0
        ):
            log_lb = math.log10(a) if a > 0.0 else math.log10(
                max(b * 1e-12, tiny)
            )
            log_ub = math.log10(b)
            values[:, j] = 10.0 ** (log_lb + (log_ub - log_lb) * u)
        else:
            values[:, j] = a + (b - a) * u

    # Guard against floating-point overshoot and keep fixed bounds exact.
    values = np.clip(values, lb, ub)
    return [values[i].copy() for i in range(n_starts)]

def dual_annealing_optimizer_three_pass( # TODO: Keep results from pass 1 if they is better than results in pass 1
    objective,
    x0,
    bounds=None,
    local_minimizer_kwargs: Dict[str, Any] = None,
    global_minimizer_kwargs: Dict[str, Any] = None,
    use_log10_bounded_transform: bool = True,
    n_starts_pass1: int = 10,
    n_starts_pass2: int = 10,
    n_jobs: int = -1,
    seed: int = None,        
    early_stop_ftol: float = 1e-14,
    pass2_reduction_factor: float = 1,  # NEW: log10 order-of-magnitude reduction
    trajectory_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
):
    """
    Three-pass optimization strategy with early stopping and reduced Pass 2 bounds:
    
    Pass 1: Global-local optimization with log-tanh transformation (n_starts=10)
            → Select best result
            → If f < early_stop_ftol, skip Pass 2 and go directly to Pass 3
    
    Pass 2: Global-local optimization WITH log-tanh transformation (n_starts=10)
            → Uses REDUCED BOUNDS (centered logarithmically around Pass 1 result)
            → Log-space sampling within the reduced space
            → Select best result
            → (Skipped if early stop triggered after Pass 1)
    
    Pass 3: Local optimization (L-BFGS-B) starting from Pass 1 or Pass 2 result
            → Final refinement with tight tolerances
            → Always executed for final polish
    
    Args:
        objective: Callable(flat_array) -> scalar loss
        bounds: Bounds object (scipy.optimize.Bounds with .lb, .ub attributes)
        local_minimizer_kwargs: L-BFGS-B config for dual annealing's internal search
        global_minimizer_kwargs: Dual annealing configuration
        n_starts_pass1: Number of trials in Pass 1 (default 10)
        n_starts_pass2: Number of trials in Pass 2 (default 10)
        n_jobs: Number of parallel jobs (-1 = all CPUs)
        seed: Random seed for reproducibility
        early_stop_ftol: Threshold for early stopping after Pass 1
        pass2_reduction_factor: Orders of magnitude to reduce bounds (e.g., 1.5 → ±10^1.5)
    
    Returns:
        OptimizeResult with aggregated trajectory data plus three-pass specific fields:
        - result_pass1, result_pass2, result_pass3: Full results from each pass
        - pass1_losses, pass2_losses: Loss values from all multistart runs
        - bounds_pass2: The reduced bounds used in Pass 2
        - early_stop_triggered: Boolean flag
    """

    print("\n" + "="*70)
    print("THREE-PASS OPTIMIZATION")
    print("="*70)

    print("\n" + "-"*70)
    print("PASS 1: Global-local optimization WITH log-tanh transformation")
    print(f"        n_starts = {n_starts_pass1}")
    print("-"*70)

    result_pass1 = dual_annealing_optimizer_multistart(
        objective=objective,
        x0=x0,
        bounds=bounds,
        n_starts=n_starts_pass1,
        local_minimizer_kwargs=local_minimizer_kwargs,
        global_minimizer_kwargs=global_minimizer_kwargs,
        use_log10_bounded_transform=True,
        n_jobs=n_jobs,
        seed=seed,
    )

    x_best_pass1 = result_pass1.x
    f_best_pass1 = result_pass1.fun
    pass1_losses = result_pass1.all_losses
    all_results_pass1 = result_pass1.results_all_starts

    print(f"\nPass 1 Result:")
    print(f"  Best loss: {f_best_pass1:.2e}")
    print(f"  Best x: {format_array(x_best_pass1)}")
    print(f"  Best start ID: {result_pass1.best_start_id}")
    _emit_trajectory(
        trajectory_callback,
        getattr(result_pass1, 'X_local', []),
        getattr(result_pass1, 'F_local', []),
        getattr(result_pass1, 'X_global', []),
        getattr(result_pass1, 'F_global', []),
        getattr(result_pass1, 'context_global', []),
    )

    early_stop_triggered = False
    result_pass2 = None
    pass2_losses = []
    results_pass2 = []
    best_idx_pass2 = None
    x_best_pass2 = None
    f_best_pass2 = None
    bounds_pass2 = None

    if f_best_pass1 < early_stop_ftol:
        print(f"\n⚠ Early stop triggered after Pass 1: f = {f_best_pass1:.2e} < {early_stop_ftol:.2e}")
        print("  Skipping Pass 2, advancing directly to Pass 3 for final refinement...")
        early_stop_triggered = True
        x_best_for_pass3 = x_best_pass1
    else:
        print("\n" + "-"*70)
        print("PASS 2: Global-local optimization WITH log-tanh transformation")
        print(f"        n_starts = {n_starts_pass2}")
        print(f"        Bounds reduced logarithmically from Pass 1 result")
        print(f"        reduction_factor = {pass2_reduction_factor}")
        print("-"*70)

        # Generate reduced bounds centered around Pass 1 best result
        bounds_pass2 = _generate_pass2_bounds(
            x_best=x_best_pass1,
            bounds=bounds,
            reduction_factor=pass2_reduction_factor,
        )

        print(f"\nPass 2 Bounds (reduced log space):")
        print(f"  Original bounds.lb: {bounds.lb}")
        print(f"  Original bounds.ub: {bounds.ub}")
        print(f"  Pass 1 best x:      {x_best_pass1}")
        print(f"  Reduced bounds.lb:  {bounds_pass2.lb}")
        print(f"  Reduced bounds.ub:  {bounds_pass2.ub}")

        # Run multistart on reduced bounds using the same log-tanh transform.
        result_pass2 = dual_annealing_optimizer_multistart(
            objective=objective,
            x0=x_best_pass1,
            bounds=bounds_pass2,
            n_starts=n_starts_pass2,
            local_minimizer_kwargs=local_minimizer_kwargs,
            global_minimizer_kwargs=global_minimizer_kwargs,
            use_log10_bounded_transform=True,
            n_jobs=n_jobs,
            seed=seed,
        )

        pass2_losses = result_pass2.all_losses
        best_idx_pass2 = result_pass2.best_start_id
        results_pass2 = result_pass2.results_all_starts

        x_best_pass2 = result_pass2.x
        f_best_pass2 = result_pass2.fun

        print(f"\nPass 2 Best Result:")
        print(f"  Best loss: {f_best_pass2:.2e}")
        print(f"  Best x: {format_array(x_best_pass2)}")
        print(f"  Improvement over Pass 1: {(f_best_pass1 - f_best_pass2)/abs(f_best_pass1) * 100:.2f}%")

        x_best_for_pass3 = x_best_pass2

    # Snapshot cumulative trajectory after passes 1 and 2 before refinement.
    base_X_global = []
    base_F_global = []
    base_X_local = []
    base_F_local = []
    base_context_global = []
    for pass_result in (result_pass1, result_pass2):
        if pass_result is None:
            continue
        if hasattr(pass_result, 'X_global') and pass_result.X_global:
            base_X_global.extend(pass_result.X_global)
            base_F_global.extend(pass_result.F_global)
            if hasattr(pass_result, 'context_global'):
                base_context_global.extend(pass_result.context_global)
        if hasattr(pass_result, 'X_local') and pass_result.X_local:
            base_X_local.extend(pass_result.X_local)
            base_F_local.extend(pass_result.F_local)
    _emit_trajectory(
        trajectory_callback,
        base_X_local, base_F_local,
        base_X_global, base_F_global,
        base_context_global,
    )

    def pass3_trajectory_callback(snapshot):
        if not callable(trajectory_callback):
            return
        extra_local = list(snapshot.get('X_local') or [])
        extra_f_local = list(snapshot.get('F_local') or [])
        _emit_trajectory(
            trajectory_callback,
            list(base_X_local) + extra_local,
            list(base_F_local) + extra_f_local,
            base_X_global,
            base_F_global,
            base_context_global,
        )

    print("\n" + "-"*70)
    print("PASS 3: Local optimization (L-BFGS-B) - Final refinement")
    if early_stop_triggered:
        print(f"        Starting from Pass 1 result (Pass 2 skipped due to early stop)")
    else:
        print(f"        Starting from Pass 2 result")
    print("-"*70)

    result_pass3 = _refine_with_lbfgsb_tight(
        objective=objective,
        x0=x_best_for_pass3,
        bounds=bounds,  # Use ORIGINAL bounds for Pass 3
        trajectory_callback=pass3_trajectory_callback,
    )

    x_best_pass3 = result_pass3.x
    f_best_pass3 = result_pass3.fun

    print(f"\nPass 3 Result:")
    print(f"  Final loss: {f_best_pass3:.2e}")
    print(f"  Final x: {format_array(x_best_pass3)}")
    print(f"  Success: {result_pass3.success}")

    # Aggregate trajectories
    X_global_all = []
    F_global_all = []
    X_local_all = []
    F_local_all = []
    context_global_all = []

    if hasattr(result_pass1, 'X_global') and result_pass1.X_global:
        X_global_all.extend(result_pass1.X_global)
        F_global_all.extend(result_pass1.F_global)
        if hasattr(result_pass1, 'context_global'):
            context_global_all.extend(result_pass1.context_global)

    if hasattr(result_pass1, 'X_local') and result_pass1.X_local:
        X_local_all.extend(result_pass1.X_local)
        F_local_all.extend(result_pass1.F_local)

    if result_pass2 is not None:
        if hasattr(result_pass2, 'X_global') and result_pass2.X_global:
            X_global_all.extend(result_pass2.X_global)
            F_global_all.extend(result_pass2.F_global)
            if hasattr(result_pass2, 'context_global'):
                context_global_all.extend(result_pass2.context_global)

        if hasattr(result_pass2, 'X_local') and result_pass2.X_local:
            X_local_all.extend(result_pass2.X_local)
            F_local_all.extend(result_pass2.F_local)

    if hasattr(result_pass3, 'X_local') and result_pass3.X_local:
        X_local_all.extend(result_pass3.X_local)
        F_local_all.extend(result_pass3.F_local)

    print("\n" + "="*70)
    print("SUMMARY - THREE-PASS OPTIMIZATION")
    print("="*70)
    print(f"Pass 1 (log-tanh):   f = {f_best_pass1:.2e}")
    if not early_stop_triggered:
        print(f"Pass 2 (reduced bounds, log-tanh): f = {f_best_pass2:.2e}")
        print(f"Pass 3 (L-BFGS-B):   f = {f_best_pass3:.2e}")
        print(f"\nImprovement:")
        print(f"  Pass 1 → Pass 2: {(f_best_pass1 - f_best_pass2)/abs(f_best_pass1) * 100:.2f}%")
        print(f"  Pass 2 → Pass 3: {(f_best_pass2 - f_best_pass3)/abs(f_best_pass2) * 100:.2f}%")
        print(f"  Pass 1 → Pass 3: {(f_best_pass1 - f_best_pass3)/abs(f_best_pass1) * 100:.2f}%")
    else:
        print(f"Pass 2 (skipped due to early stop)")
        print(f"Pass 3 (L-BFGS-B):   f = {f_best_pass3:.2e}")
        print(f"\nImprovement:")
        print(f"  Pass 1 → Pass 3: {(f_best_pass1 - f_best_pass3)/abs(f_best_pass1) * 100:.2f}%")
    print("="*70 + "\n")

    final_result = OptimizeResult(
        x=x_best_pass3,
        fun=f_best_pass3,
        success=result_pass3.success,
        message=result_pass3.message,
        nit=sum([
            result_pass1.nit if hasattr(result_pass1, 'nit') else 0,
            result_pass2.nit if (result_pass2 is not None and hasattr(result_pass2, 'nit')) else 0,
            result_pass3.nit if hasattr(result_pass3, 'nit') else 0,
        ]),
        X_global=X_global_all,
        F_global=F_global_all,
        X_local=X_local_all,
        F_local=F_local_all,
        context_global=context_global_all,
        transform_info=result_pass2.transform_info if (result_pass2 is not None and hasattr(result_pass2, 'transform_info')) else {'enabled': False},
    )
    _emit_trajectory(
        trajectory_callback,
        X_local_all, F_local_all,
        X_global_all, F_global_all,
        context_global_all,
    )

    # Attach three-pass specific data
    final_result.result_pass1 = result_pass1
    final_result.result_pass2 = result_pass2
    final_result.result_pass3 = result_pass3
    final_result.pass1_losses = pass1_losses
    final_result.pass2_losses = pass2_losses
    final_result.all_results_pass1 = all_results_pass1
    final_result.all_results_pass2 = results_pass2
    final_result.best_start_id_pass2 = best_idx_pass2
    final_result.early_stop_triggered = early_stop_triggered
    final_result.bounds_pass2 = bounds_pass2  # Store the reduced bounds used

    return final_result

def _generate_pass2_bounds(
    x_best: np.ndarray,
    bounds: scipy.optimize.Bounds,
    reduction_factor: float = 1.5,
) -> scipy.optimize.Bounds:
    """
    Create reduced bounds centered (in log space) around x_best.

    The reduction is performed dimension by dimension.  Positive dimensions
    use the original multiplicative log-space window.  Dimensions whose best
    point or lower bound is zero avoid ``log10(0)``: if ``x_best > 0`` only
    the positive side is reduced, otherwise the original dimension bounds are
    kept.  Dimensions that cannot be represented safely in log space fall back
    to their original bounds.

    Args:
        x_best: Best solution from Pass 1
        bounds: Original bounds (scipy.optimize.Bounds)
        reduction_factor: How many orders of magnitude to reduce the search space
                        (e.g., 1.5 means the new space is 10^(-1.5) to 10^(+1.5)
                        times the original bounds)

    Returns:
        New scipy.optimize.Bounds with tighter ranges
    """
    lb = np.asarray(bounds.lb, dtype=float)
    ub = np.asarray(bounds.ub, dtype=float)
    x_best = np.asarray(x_best, dtype=float)

    # Replace non-finite best points before clipping; clamp within bounds.
    x_best = np.where(np.isfinite(x_best), x_best, lb)
    x_best = np.clip(x_best, lb, ub)

    new_lb = lb.copy()
    new_ub = ub.copy()

    for i in range(len(lb)):
        a = float(lb[i])
        b = float(ub[i])
        x = float(x_best[i])

        if not (np.isfinite(a) and np.isfinite(b)) or a >= b:
            continue

        if a > 0.0 and x > 0.0:
            log_x = math.log10(x)
            log_lb = math.log10(a)
            log_ub = math.log10(b)
            candidate_lb = 10.0 ** max(log_x - reduction_factor, log_lb)
            candidate_ub = 10.0 ** min(log_x + reduction_factor, log_ub)
            candidate_lb = max(candidate_lb, a)
            candidate_ub = min(candidate_ub, b)
        elif a == 0.0 and b > 0.0 and x > 0.0:
            # Lower bound is zero, but the best point is positive: reduce the
            # upper side logarithmically while keeping the reduced lower side
            # positive (Pass 3 still searches the full original bounds).
            log_x = math.log10(x)
            candidate_lb = max(10.0 ** (log_x - reduction_factor), 0.0)
            candidate_ub = min(10.0 ** (log_x + reduction_factor), b)
        else:
            # Zero/negative best point or bounds crossing zero: log-space
            # reduction is not meaningful, so keep this dimension unchanged.
            continue

        if (
            np.isfinite(candidate_lb)
            and np.isfinite(candidate_ub)
            and candidate_lb < candidate_ub
        ):
            new_lb[i] = max(a, candidate_lb)
            new_ub[i] = min(b, candidate_ub)

    return Bounds(new_lb, new_ub)

def _refine_with_lbfgsb_tight(
    objective,
    x0,
    bounds,
    trajectory_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
):
    """
    Refine a solution using L-BFGS-B with tight tolerances (Pass 3).
    
    Args:
        objective: Callable in original space
        x0: Starting point (from Pass 2)
        bounds: scipy.optimize.Bounds
    
    Returns:
        OptimizeResult from scipy.optimize.minimize with trajectory info
    """

    # Extract bounds
    if hasattr(bounds, 'lb') and hasattr(bounds, 'ub'):
        bounds_list = list(zip(bounds.lb, bounds.ub))
    else:
        bounds_list = bounds

    print(f"\nStarting L-BFGS-B refinement:")
    print(f"  Initial point: x0 = {format_array(x0)}")
    print(f"  Initial loss: f(x0) = {objective(x0):.2e}")

    # Track trajectory for L-BFGS-B
    X_local = []
    F_local = []

    def callback_lbfgsb(intermediate_result):
        """Callback to track iterations"""
        try:
            xk = np.asarray(intermediate_result.x, dtype=float)
            fk = float(intermediate_result.fun)
        except AttributeError:
            xk = np.asarray(intermediate_result, dtype=float)
            fk = float(objective(xk))
        X_local.append(copy.deepcopy(xk))
        F_local.append(fk)
        _emit_trajectory(
            trajectory_callback,
            X_local, F_local, [], [], [],
        )

    result = minimize(
        fun=objective,
        x0=x0,
        method='L-BFGS-B',
        bounds=bounds_list,
        jac='3-point',
        callback=callback_lbfgsb,
        options={
            'ftol': 1e-10,      # Tight function tolerance
            'gtol': 1e-10,      # Tight gradient tolerance
            'maxiter': 10000,   # High iteration limit
            'eps': 1e-8,        # Finite difference step
        },
    )

    print(f"\nL-BFGS-B refinement completed:")
    print(f"  Final loss: f(x) = {result.fun:.2e}")
    print(f"  Final x: {format_array(result.x)}")
    print(f"  Success: {result.success}")
    print(f"  Iterations: {result.nit}")
    print(f"  Function evaluations: {result.nfev}")

    # Attach trajectory info (include the final optimum even if no callback
    # fired, e.g. when the starting point is already optimal).
    final_x = np.asarray(result.x, dtype=float)
    if not X_local or not np.allclose(
        X_local[-1], final_x, rtol=1e-12, atol=1e-15, equal_nan=True
    ):
        X_local.append(copy.deepcopy(final_x))
        F_local.append(float(getattr(result, 'fun', np.nan)))
    result.X_local = X_local
    result.F_local = F_local
    result.X_global = []  # L-BFGS-B is local only
    result.F_global = []
    result.context_global = []
    result.transform_info = {'enabled': False}
    _emit_trajectory(
        trajectory_callback,
        X_local, F_local, [], [], [],
    )

    return result


### Loss function

def rel_mse(predicted: np.ndarray, ground_truth: np.ndarray) -> float:
    
    if predicted is None:
        return np.inf
    # Flatten arrays
    pred_flat = np.asarray(predicted).flatten()
    truth_flat = np.asarray(ground_truth).flatten()
    
    # Truncate to match lengths
    min_len = min(len(pred_flat), len(truth_flat))
    return np.linalg.norm(pred_flat[:min_len] - truth_flat[:min_len])**2 / np.linalg.norm(truth_flat[:min_len])**2


def rel_mse_loss_fn() -> Callable:
    """
    Define Relative Mean Square Error loss function.
    Returns np.inf if prediction is None (failed simulation).
    """
    def loss_function(predicted: np.ndarray, ground_truth: np.ndarray) -> float:
        if predicted is None:
            return np.inf
        # Flatten arrays
        pred_flat = np.asarray(predicted).flatten()
        truth_flat = np.asarray(ground_truth).flatten()
        
        # Truncate to match lengths
        min_len = min(len(pred_flat), len(truth_flat))
        return np.linalg.norm(pred_flat[:min_len] - truth_flat[:min_len])**2 / np.linalg.norm(truth_flat[:min_len])**2
    
    return loss_function

